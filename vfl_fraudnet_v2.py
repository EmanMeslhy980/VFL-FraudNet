"""
VFL-FraudNet v2 -- corrected experiment pipeline.

Changes vs. the original repository (each answers a reviewer point):
  1. LABELS  : patient label comes from the dataset's own provider-level
               `PotentialFraud` flag (patient = 1 if any of their inpatient claims
               was billed by a flagged provider). No label is built from model inputs.
               Provider identity is never used as a feature.
  2. VFL     : explicit split-learning protocol. The insurer is the active party
               (holds labels, its own bottom model and the top model). Hospital and
               outpatient parties are passive: they send embeddings forward and
               receive embedding-gradients back. No parameter averaging in VFL.
  3. HFL     : FedAvg now aggregates the FULL state (weights + BatchNorm running
               statistics). Undefended FedAvg really has no defence. Same training
               budget (epochs) as centralized and VFL; early stopping on validation.
  4. ATTACKS : HFL -- sign-flip/scaled model poisoning, aggregators Mean / ZT /
               Multi-Krum / ZT+Multi-Krum (n=10, f_assumed=3 satisfies n >= 2f+3).
               VFL -- a passive party turns malicious after a clean warm-up and
               sends corrupted embeddings (training + inference). ZT check at the
               active party drops a party whose embedding statistics deviate.
               The poisoned artifacts are actually consumed by the model.
  5. DP      : feature-level DP for passive parties. Poisson sampling (rate q),
               per-example L2 clipping of each released embedding to C, Gaussian
               noise N(0, sigma^2 C^2). Replace-one adjacency (sensitivity 2C).
               epsilon from Opacus' RDP accountant over every training step.
               Scope stated explicitly: protects passive-party feature records in the
               training-time embeddings; labels/backward gradients are not covered.
  6. IMBALANCE: positives subsampled to realistic prevalence (5%, 1%) to test the
               risk-adaptive gate with fraud-class PR-AUC and recall@k.

Usage:
  python vfl_fraudnet_v2.py --data_dir DATA --out results            # everything
  python vfl_fraudnet_v2.py --data_dir DATA --exp main --quick       # smoke test
"""
import argparse, glob, json, math, os, random, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, precision_score, recall_score)

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("VFL_THREADS", max(1, os.cpu_count() or 1))))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------- config
CFG = dict(
    H=192, BS=512, LR=1e-3, WD=1e-4, EPOCHS=30, PATIENCE=6,
    ALPHA=2.0, BETA=10.0, TAU_R=0.3,          # risk gate
    HFL_CLIENTS=10, HFL_LOCAL_EPOCHS=1, HFL_BS=256,   # HFL rounds = EPOCHS
    POISON_SCALE=-5.0, F_ASSUMED=3,           # HFL attack / Krum
    ZT_TAU=3.0, ZT_LMIN=0.05,                 # zero-trust
    VFL_ATTACK_START=3, PARTY_DROPOUT=0.1,    # VFL attack / robustness to missing parties
    DP_C=1.0, DP_CG=1.0, DP_DELTA=1e-5,
    SEEDS_MAIN=[42, 123, 456, 789, 1011], SEEDS_COMP=[42, 123, 456], IMB_PREV=[0.05, 0.01],
)
PASSIVE = ["hospital", "outpatient"]
ACTIVE = "insurer"
PARTIES = ["hospital", "insurer", "outpatient"]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ============================================================================ DATA
def _find(data_dir, prefix):
    hits = sorted(glob.glob(os.path.join(data_dir, prefix + "*.csv")))
    if not hits:
        raise FileNotFoundError(f"No file starting with '{prefix}' in {data_dir}")
    return hits[0]


def load_data(data_dir):
    """Returns per-party feature frames aligned on BeneID, label vector, info dict."""
    prov = pd.read_csv(_find(data_dir, "Train-"))
    bene = pd.read_csv(_find(data_dir, "Train_Beneficiarydata"))
    inp = pd.read_csv(_find(data_dir, "Train_Inpatientdata"))
    out = pd.read_csv(_find(data_dir, "Train_Outpatientdata"))

    flagged = set(prov.loc[prov["PotentialFraud"].astype(str).str.strip().str.lower() == "yes", "Provider"])

    # ---------------- hospital party (inpatient claims) -- defines the cohort
    for c in ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt"]:
        inp[c] = pd.to_datetime(inp[c], errors="coerce")
    inp["stay"] = (inp["DischargeDt"] - inp["AdmissionDt"]).dt.days.clip(lower=0).fillna(0) + 1
    dx_cols = [c for c in inp.columns if c.startswith("ClmDiagnosisCode")]
    px_cols = [c for c in inp.columns if c.startswith("ClmProcedureCode")]
    inp["n_dx"] = inp[dx_cols].notna().sum(1)
    inp["n_px"] = inp[px_cols].notna().sum(1)
    inp["n_phys"] = inp[["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]].notna().sum(1)
    inp["fraud_prov"] = inp["Provider"].isin(flagged).astype(int)
    g = inp.groupby("BeneID")
    hosp = pd.DataFrame({
        "ip_claims": g.size(),
        "ip_reimb_total": g["InscClaimAmtReimbursed"].sum(),
        "ip_reimb_max": g["InscClaimAmtReimbursed"].max(),
        "ip_reimb_mean": g["InscClaimAmtReimbursed"].mean(),
        "ip_deduct_total": g["DeductibleAmtPaid"].sum(),
        "ip_stay_total": g["stay"].sum(),
        "ip_stay_max": g["stay"].max(),
        "ip_dx_mean": g["n_dx"].mean(),
        "ip_px_total": g["n_px"].sum(),
        "ip_phys_mean": g["n_phys"].mean(),
        "ip_unique_drg": g["DiagnosisGroupCode"].nunique(),
    }).fillna(0)
    hosp["ip_reimb_per_day"] = hosp["ip_reimb_total"] / hosp["ip_stay_total"].clip(lower=1)
    # LABEL (independent of model inputs): any inpatient claim billed by a flagged provider
    label = g["fraud_prov"].max().rename("y")

    # ---------------- insurer party (beneficiary file) -- holds labels
    b = bene.set_index("BeneID")
    dob = pd.to_datetime(b["DOB"], errors="coerce")
    ins = pd.DataFrame(index=b.index)
    ins["age"] = ((pd.Timestamp("2009-12-01") - dob).dt.days / 365.25).fillna(70)
    ins["gender"] = (b["Gender"] == 1).astype(int)
    ins["renal"] = (b["RenalDiseaseIndicator"].astype(str) == "Y").astype(int)
    ins["dead"] = b["DOD"].notna().astype(int)
    ins["months_a"] = b["NoOfMonths_PartACov"]
    ins["months_b"] = b["NoOfMonths_PartBCov"]
    cc = [c for c in b.columns if c.startswith("ChronicCond")]
    ins["n_chronic"] = (b[cc] == 1).sum(1)
    for c in ["IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt",
              "OPAnnualReimbursementAmt", "OPAnnualDeductibleAmt"]:
        ins[c] = b[c]
    # NOTE: Race is deliberately excluded (the original code used it as "age" by mistake).

    # ---------------- outpatient party
    odx = [c for c in out.columns if c.startswith("ClmDiagnosisCode")]
    opx = [c for c in out.columns if c.startswith("ClmProcedureCode")]
    out["n_dx"] = out[odx].notna().sum(1)
    out["n_px"] = out[opx].notna().sum(1)
    go = out.groupby("BeneID")
    outp = pd.DataFrame({
        "op_claims": go.size(),
        "op_reimb_total": go["InscClaimAmtReimbursed"].sum(),
        "op_reimb_max": go["InscClaimAmtReimbursed"].max(),
        "op_reimb_mean": go["InscClaimAmtReimbursed"].mean(),
        "op_deduct_total": go["DeductibleAmtPaid"].sum(),
        "op_dx_mean": go["n_dx"].mean(),
        "op_px_total": go["n_px"].sum(),
        "op_unique_prov": go["Provider"].nunique(),
    }).fillna(0)

    # ---------------- alignment (simulated PSI): inner hospital x insurer, left outpatient
    ids = hosp.index.intersection(ins.index)
    X = {
        "hospital": hosp.loc[ids].astype(float),
        "insurer": ins.loc[ids].astype(float),
        "outpatient": outp.reindex(ids).fillna(0).astype(float),
    }
    y = label.loc[ids].values.astype(int)
    info = dict(N=len(ids), prevalence=float(y.mean()),
                n_flagged_providers=len(flagged), n_providers=len(prov),
                n_with_outpatient=int(outp.index.isin(ids).sum()),
                features={k: list(v.columns) for k, v in X.items()})
    return X, y, info


def _claim_feats(c, pre, inpatient):
    c = c.copy()
    for k in ["ClaimStartDt", "ClaimEndDt"]: c[k] = pd.to_datetime(c[k], errors="coerce")
    c["dur"] = (c["ClaimEndDt"] - c["ClaimStartDt"]).dt.days + 1
    c["ndx"] = c.filter(like="ClmDiagnosisCode").notna().sum(axis=1)
    c["npx"] = c.filter(like="ClmProcedureCode").notna().sum(axis=1)
    c["nphy"] = c[["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]].notna().sum(axis=1)
    g = c.groupby("Provider")
    f = pd.DataFrame({
        "claims": g.size(), "benes": g["BeneID"].nunique(),
        "reimb_sum": g["InscClaimAmtReimbursed"].sum(), "reimb_mean": g["InscClaimAmtReimbursed"].mean(),
        "reimb_max": g["InscClaimAmtReimbursed"].max(), "reimb_std": g["InscClaimAmtReimbursed"].std(),
        "deduct_mean": g["DeductibleAmtPaid"].mean(), "claim_days_mean": g["dur"].mean(),
        "dx_mean": g["ndx"].mean(), "px_mean": g["npx"].mean(), "phys_per_claim": g["nphy"].mean(),
        "attending_unique": g["AttendingPhysician"].nunique(), "operating_unique": g["OperatingPhysician"].nunique()})
    f["claims_per_bene"] = f["claims"] / f["benes"]
    f["claims_per_attending"] = f["claims"] / f["attending_unique"].clip(lower=1)
    if inpatient:
        c["los"] = (pd.to_datetime(c["DischargeDt"], errors="coerce") - pd.to_datetime(c["AdmissionDt"], errors="coerce")).dt.days + 1
        f["los_mean"] = c.groupby("Provider")["los"].mean()
        f["drg_unique"] = g["DiagnosisGroupCode"].nunique()
    return f.add_prefix(pre)


def load_provider_data(data_dir):
    """Provider-level task (the benchmark's native unit). Label = PotentialFraud.
    Hospital network: inpatient-claim aggregates; outpatient network: outpatient-claim
    aggregates; insurer (active, label holder): enrolment/annual-cost profile of the
    beneficiaries each provider served. Providers absent from a party get zeros and a
    presence indicator."""
    prov = pd.read_csv(_find(data_dir, "Train-"))
    bene = pd.read_csv(_find(data_dir, "Train_Beneficiarydata"))
    inp = pd.read_csv(_find(data_dir, "Train_Inpatientdata"))
    out = pd.read_csv(_find(data_dir, "Train_Outpatientdata"))
    H = _claim_feats(inp, "ip_", True)
    O = _claim_feats(out, "op_", False)
    b = bene.copy()
    b["age"] = (pd.Timestamp("2009-12-01") - pd.to_datetime(b["DOB"], errors="coerce")).dt.days / 365.25
    b["dead"] = b["DOD"].notna().astype(int)
    b["n_chronic"] = (b.filter(like="ChronicCond") == 1).sum(axis=1)
    b["renal"] = (b["RenalDiseaseIndicator"].astype(str) == "Y").astype(int)
    b["gender"] = (b["Gender"] == 1).astype(int)
    cols = ["age", "dead", "n_chronic", "renal", "gender", "NoOfMonths_PartACov", "NoOfMonths_PartBCov",
            "IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt", "OPAnnualReimbursementAmt", "OPAnnualDeductibleAmt"]
    links = pd.concat([inp[["Provider", "BeneID"]], out[["Provider", "BeneID"]]]).drop_duplicates()
    pb = links.merge(b[["BeneID"] + cols], on="BeneID")
    I = pb.groupby("Provider")[cols].mean().add_prefix("ins_")
    I["ins_n_benes"] = pb.groupby("Provider").size()
    P = prov.set_index("Provider")
    y = (P["PotentialFraud"].astype(str).str.strip().str.lower() == "yes").astype(int).values
    Hx = H.reindex(P.index); Ox = O.reindex(P.index)
    Hx["ip_present"] = Hx["ip_claims"].notna().astype(float); Ox["op_present"] = Ox["op_claims"].notna().astype(float)
    X = {"hospital": Hx.fillna(0).astype(float), "insurer": I.reindex(P.index).fillna(0).astype(float),
         "outpatient": Ox.fillna(0).astype(float)}
    info = dict(unit="provider", N=len(y), prevalence=float(y.mean()), n_flagged_providers=int(y.sum()),
                with_inpatient=int(Hx["ip_present"].sum()), with_outpatient=int(Ox["op_present"].sum()),
                features={k: list(v.columns) for k, v in X.items()})
    return X, y, info


def make_split(X, y, seed, prevalence=None):
    """Stratified 60/20/20; optional positive subsampling to a target prevalence.
    Each party standardizes its own features on the training split only."""
    idx = np.arange(len(y))
    rng = np.random.default_rng(seed)
    if prevalence is not None:
        pos, neg = idx[y == 1], idx[y == 0]
        n_pos = int(round(prevalence * len(neg) / (1 - prevalence)))
        pos = rng.choice(pos, size=min(n_pos, len(pos)), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
    tr, tmp = train_test_split(idx, test_size=0.4, random_state=seed, stratify=y[idx])
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=y[tmp])
    S = {"y": {"tr": y[tr], "va": y[va], "te": y[te]}, "X": {}}
    for p, df in X.items():
        a = np.log1p(df.values.clip(min=0))          # heavy-tailed money/count features
        sc = StandardScaler().fit(a[tr])
        S["X"][p] = {k: sc.transform(a[i]).astype(np.float32) for k, i in
                     [("tr", tr), ("va", va), ("te", te)]}
    S["X"]["all"] = {k: np.hstack([S["X"][p][k] for p in PARTIES]) for k in ["tr", "va", "te"]}
    return S


# ============================================================================ METRICS
def metrics(y, prob):
    """prob = P(fraud). Threshold 0.5 for hard metrics. A diverged model (NaN/inf outputs,
    e.g. undefended FedAvg under poisoning) is scored as an uninformative 0.5 predictor."""
    prob = np.nan_to_num(np.asarray(prob, dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
    pred = (prob >= 0.5).astype(int)
    k = max(1, int(round(0.10 * len(y))))           # investigation capacity: top 10%
    top = np.argsort(-prob)[:k]
    return dict(
        acc=100 * accuracy_score(y, pred),
        f1_macro=100 * f1_score(y, pred, average="macro", zero_division=0),
        roc_auc=roc_auc_score(y, prob) if len(np.unique(y)) > 1 else np.nan,
        pr_auc_fraud=average_precision_score(y, prob),
        prec_fraud=100 * precision_score(y, pred, zero_division=0),
        rec_fraud=100 * recall_score(y, pred, zero_division=0),
        prec_legit=100 * precision_score(1 - y, 1 - pred, zero_division=0),
        rec_legit=100 * recall_score(1 - y, 1 - pred, zero_division=0),
        recall_at_10pct=100 * y[top].sum() / max(1, y.sum()),
    )


def best_threshold_free(y, prob):  # helper for early stopping
    prob = np.nan_to_num(np.asarray(prob, dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
    return roc_auc_score(y, prob) if len(np.unique(y)) > 1 else 0.0


# ============================================================================ MODELS
class RiskGate(nn.Module):
    """r = sigma(h W_r + b_r);  g = sigma(beta (r - tau_r));  h' = h (1 + alpha g)."""
    def __init__(self, h, tau_r, alpha, beta):
        super().__init__()
        self.r = nn.Linear(h, 1); self.tau_r, self.alpha, self.beta = tau_r, alpha, beta
    def forward(self, h):
        r = torch.sigmoid(self.r(h))
        return h * (1 + self.alpha * torch.sigmoid(self.beta * (r - self.tau_r)))


class MLP(nn.Module):
    def __init__(self, d_in, H, risk=False, out=None, norm="batch"):
        super().__init__()
        norm_layer = (lambda: nn.BatchNorm1d(H)) if norm == "batch" else (lambda: nn.LayerNorm(H))
        self.f = nn.Sequential(nn.Linear(d_in, H), nn.ReLU(), norm_layer(), nn.Dropout(0.1),
                               nn.Linear(H, H), nn.ReLU(), norm_layer(), nn.Dropout(0.1))
        self.g = RiskGate(H, CFG["TAU_R"], CFG["ALPHA"], CFG["BETA"]) if risk else None
        self.head = nn.Linear(H, out) if out else None
    def forward(self, x):
        h = self.f(x)
        if self.g is not None: h = self.g(h)
        return self.head(h) if self.head is not None else h


class Top(nn.Module):
    """Active-party top model: transformer over one token per party + classifier."""
    def __init__(self, H, n_parties):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_parties, H))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 2 * H, 0.1, batch_first=True), 2)
        self.fc = nn.Sequential(nn.Linear(H, H // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(H // 2, 2))
    def forward(self, e):                    # e: [B, P, H]
        return self.fc(self.tr(e + self.pos).mean(1))


class TopMLP(nn.Module):
    """Simpler active-party top model: concatenate party embeddings, two-layer MLP."""
    def __init__(self, H, n_parties):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(n_parties * H, H), nn.ReLU(), nn.Dropout(0.2), nn.Linear(H, 2))
    def forward(self, e):
        return self.fc(e.flatten(1))


class TopLinear(nn.Module):
    """Linear top on concatenated linear embeddings = vertical logistic regression."""
    def __init__(self, H, n_parties):
        super().__init__()
        self.fc = nn.Linear(n_parties * H, 2)
    def forward(self, e):
        return self.fc(e.flatten(1))


def class_weights(y):
    c = np.bincount(y, minlength=2).astype(float)
    w = c.sum() / (2 * np.clip(c, 1, None))
    return torch.tensor(w, dtype=torch.float32, device=DEV)


def _predict_mlp(m, X):
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(X, device=DEV)), 1)[:, 1].cpu().numpy()


# ============================================================================ CENTRALIZED
def train_central(S, seed, risk=False, feats="all", weighted=False, return_prob=False):
    set_seed(seed)
    Xtr, ytr = S["X"][feats]["tr"], S["y"]["tr"]
    m = MLP(Xtr.shape[1], CFG["H"], risk, out=2).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), CFG["LR"], weight_decay=CFG["WD"])
    cw = class_weights(ytr) if weighted else None
    Xt, yt = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)
    best, best_state, bad = -1, None, 0
    for ep in range(CFG["EPOCHS"]):
        m.train()
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(yt), CFG["BS"]):
            b = perm[i:i + CFG["BS"]]
            if len(b) < 2: continue
            opt.zero_grad(); F.cross_entropy(m(Xt[b]), yt[b], weight=cw).backward(); opt.step()
        v = best_threshold_free(S["y"]["va"], _predict_mlp(m, S["X"][feats]["va"]))
        if v > best: best, best_state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= CFG["PATIENCE"]: break
    m.load_state_dict(best_state)
    p = _predict_mlp(m, S["X"][feats]["te"])
    return (metrics(S["y"]["te"], p), p) if return_prob else metrics(S["y"]["te"], p)


def train_sklearn(S, kind, feats="all", return_prob=False):
    Xtr, ytr = S["X"][feats]["tr"], S["y"]["tr"]
    clf = LogisticRegression(max_iter=2000) if kind == "lr" else HistGradientBoostingClassifier(random_state=0)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(S["X"][feats]["te"])[:, 1]
    return (metrics(S["y"]["te"], p), p) if return_prob else metrics(S["y"]["te"], p)


# ============================================================================ HFL
def _flat(sd, keys):
    return torch.cat([sd[k].float().flatten() for k in keys])


def zt_weights(norms, tau=None, lmin=None):
    """Robust zero-trust trust weights: median / MAD of update norms (f < n/2)."""
    tau, lmin = tau or CFG["ZT_TAU"], lmin or CFG["ZT_LMIN"]
    med = np.median(norms); mad = 1.4826 * np.median(np.abs(norms - med)) + 1e-12
    return np.where(np.abs(norms - med) <= tau * mad, 1.0, lmin)


def multi_krum(vecs, f):
    """Multi-Krum (El Mhamdi et al. 2018): select the m = n - f updates with the lowest
    Krum score (sum of squared distances to n - f - 2 nearest neighbours)."""
    n = len(vecs)
    assert n >= 2 * f + 3, "Krum requires n >= 2f + 3"
    V = torch.stack(vecs)
    D = torch.cdist(V, V) ** 2
    k = n - f - 2
    scores = torch.sort(D, 1)[0][:, 1:k + 1].sum(1).cpu().numpy()
    sel = np.argsort(scores)[: n - f]
    w = np.zeros(n); w[sel] = 1.0
    return w


def train_hfl(S, seed, risk=False, n_clients=None, f=0, agg="mean", partition="iid", alpha=0.5):
    set_seed(seed)
    n_clients = n_clients or CFG["HFL_CLIENTS"]
    Xtr, ytr = S["X"]["all"]["tr"], S["y"]["tr"]
    rng = np.random.default_rng(seed)
    if partition == "iid":
        shards = np.array_split(rng.permutation(len(ytr)), n_clients)
    else:  # Dirichlet label skew
        shards = [[] for _ in range(n_clients)]
        for c in np.unique(ytr):
            ic = rng.permutation(np.where(ytr == c)[0])
            cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients)) * len(ic)).astype(int)[:-1]
            for k, part in enumerate(np.split(ic, cuts)): shards[k] += part.tolist()
        shards = [np.array(s) for s in shards]
    malicious = set(range(n_clients - f, n_clients))
    server = MLP(Xtr.shape[1], CFG["H"], risk, out=2).to(DEV)
    keys = [k for k, v in server.state_dict().items() if v.dtype.is_floating_point]   # params + BN stats
    pkeys = [k for k, _ in server.named_parameters()]
    Xt, yt = torch.tensor(Xtr, device=DEV), torch.tensor(ytr, device=DEV)
    best, best_state, bad, log = -1, None, 0, []
    for rnd in range(CFG["EPOCHS"]):
        g_sd = {k: v.clone() for k, v in server.state_dict().items()}
        deltas = []
        for k in range(n_clients):
            ck = MLP(Xtr.shape[1], CFG["H"], risk, out=2).to(DEV); ck.load_state_dict(g_sd)
            opt = torch.optim.AdamW(ck.parameters(), CFG["LR"], weight_decay=CFG["WD"])
            sh = torch.tensor(shards[k], device=DEV)
            ck.train()
            for _ in range(CFG["HFL_LOCAL_EPOCHS"]):
                perm = sh[torch.randperm(len(sh), device=DEV)]
                for i in range(0, len(perm), CFG["HFL_BS"]):
                    b = perm[i:i + CFG["HFL_BS"]]
                    if len(b) < 2: continue
                    opt.zero_grad(); F.cross_entropy(ck(Xt[b]), yt[b]).backward(); opt.step()
            sd = ck.state_dict()
            d = {kk: (sd[kk].float() - g_sd[kk].float()) for kk in keys}
            if k in malicious:
                d = {kk: v * CFG["POISON_SCALE"] for kk, v in d.items()}
            deltas.append(d)
        n_k = np.array([len(s) for s in shards], float)
        pvecs = [_flat(d, pkeys) for d in deltas]
        if agg == "mean":
            w = n_k.copy()
        elif agg == "zt":
            w = n_k * zt_weights(np.array([v.norm().item() for v in pvecs]))
        elif agg == "krum":
            w = n_k * multi_krum(pvecs, CFG["F_ASSUMED"])
        elif agg == "zt_krum":
            w = n_k * zt_weights(np.array([v.norm().item() for v in pvecs])) * multi_krum(pvecs, CFG["F_ASSUMED"])
        else:
            raise ValueError(agg)
        w = w / w.sum()
        new = {kk: v.clone() for kk, v in g_sd.items()}
        for kk in keys:
            new[kk] = (g_sd[kk].float() + sum(wi * d[kk] for wi, d in zip(w, deltas))).to(g_sd[kk].dtype)
        server.load_state_dict(new)
        v = best_threshold_free(S["y"]["va"], _predict_mlp(server, S["X"]["all"]["va"]))
        log.append(dict(round=rnd + 1, val_auc=v, mal_weight=float(w[list(malicious)].sum()) if f else 0.0))
        if v > best: best, best_state, bad = v, {k: t.clone() for k, t in server.state_dict().items()}, 0
        elif f == 0:   # early stopping only in benign runs; attacked runs keep the full budget
            bad += 1
            if bad >= CFG["PATIENCE"]: break
    # benign: best-on-validation; attacked: final model (a defender cannot roll back without a clean val set)
    if f == 0 and best_state is not None: server.load_state_dict(best_state)
    res = metrics(S["y"]["te"], _predict_mlp(server, S["X"]["all"]["te"]))
    res["rounds"] = len(log)
    return res, log


# ============================================================================ VFL (split learning)
class VFL:
    """Split-learning VFL. Passive parties (hospital, outpatient) own bottom models and
    release only embeddings; the active party (insurer) owns its bottom model, the top
    model and the labels, and returns d(loss)/d(embedding) to each passive party."""

    def __init__(self, S, seed, risk=False, parties=None, dp_sigma=None, attack=None,
                 attack_parties=(), defend=False, weighted=False, party_dropout=None, arch="transformer",
                 norm="batch"):
        set_seed(seed)
        self.S, self.parties = S, parties or PARTIES
        H = CFG["H"]
        if arch == "linear":       # vertical logistic regression: linear bottoms + linear top
            self.bottom = {p: nn.Linear(S["X"][p]["tr"].shape[1], H).to(DEV) for p in self.parties}
            self.top = TopLinear(H, len(self.parties)).to(DEV)
        else:
            self.bottom = {p: MLP(S["X"][p]["tr"].shape[1], H, risk, norm=norm).to(DEV) for p in self.parties}
            self.top = (TopMLP if arch == "mlp_top" else Top)(H, len(self.parties)).to(DEV)
        if dp_sigma:   # passive bottoms are trained with DP-SGD: per-sample gradients via Opacus
            from opacus import GradSampleModule
            for p in self.parties:
                if p in PASSIVE: self.bottom[p] = GradSampleModule(self.bottom[p])
        self.opt = {p: torch.optim.AdamW(self.bottom[p].parameters(), CFG["LR"], weight_decay=CFG["WD"])
                    for p in self.parties}
        self.opt_top = torch.optim.AdamW(self.top.parameters(), CFG["LR"], weight_decay=CFG["WD"])
        self.dp_sigma, self.attack, self.attack_parties = dp_sigma, attack, set(attack_parties)
        self.defend, self.cw = defend, (class_weights(S["y"]["tr"]) if weighted else None)
        self.pdrop = CFG["PARTY_DROPOUT"] if party_dropout is None else party_dropout
        self.attack_on, self.calibrating = False, False
        self.ref = {p: [] for p in self.parties}     # clean reference statistics (warm-up)
        self.dropped = {p: 0 for p in self.parties}
        self.bytes_sent = 0

    # ---- passive-party side: produce the message that leaves the institution
    def _release(self, p, e):
        if self.dp_sigma and p in PASSIVE:
            n = e.norm(dim=1, keepdim=True).clamp(min=1e-12)
            e = e * torch.clamp(CFG["DP_C"] / n, max=1.0)                 # per-example clipping
            e = e + torch.randn_like(e) * self.dp_sigma * CFG["DP_C"]     # Gaussian mechanism
        if self.attack_on and p in self.attack_parties:
            if self.attack == "scale":
                e = e * CFG["POISON_SCALE"]
            elif self.attack == "noise":
                e = torch.randn_like(e) * 5.0 * e.detach().std().clamp(min=1e-3)
            elif self.attack == "shuffle":   # misaligned records (sends someone else's embedding)
                e = e[torch.randperm(len(e), device=e.device)]
        return e

    # ---- active-party side: zero-trust verification of each received embedding batch
    def _verify(self, p, e, train):
        if not self.defend or p == ACTIVE:
            return 1.0
        stat = np.array([e.norm(dim=1).mean().item(), e.std().item()])
        if self.calibrating and train:         # calibration during the trusted warm-up epochs
            self.ref[p].append(stat); return 1.0
        R = np.array(self.ref[p][-200:])      # rolling window of accepted batches (tracks slow drift)
        if len(R) < 5: return 1.0
        med = np.median(R, 0); mad = 1.4826 * np.median(np.abs(R - med), 0)
        band = np.maximum(CFG["ZT_TAU"] * mad, 0.5 * np.abs(med)) + 1e-6   # robust + relative tolerance
        ok = bool(np.all(np.abs(stat - med) <= band))
        if ok and train: self.ref[p].append(stat)
        if not ok: self.dropped[p] += 1
        return 1.0 if ok else 0.0                                   # untrusted party is masked out

    def _forward(self, idx, split, train):
        embs, sent = [], {}
        for p in self.parties:
            x = torch.tensor(self.S["X"][p][split][idx], device=DEV)
            e = self.bottom[p](x)
            if p == ACTIVE:
                embs.append(e); continue
            msg = self._release(p, e)
            recv = msg.detach().requires_grad_(train)      # crosses the institutional boundary
            self.bytes_sent += recv.numel() * 4 * (2 if train else 1)
            trust = self._verify(p, recv.detach(), train)
            if train and self.pdrop and random.random() < self.pdrop:
                trust = 0.0                                 # party-dropout: robustness to missing domains
            sent[p] = (msg, recv)
            embs.append(recv * trust)
        return self.top(torch.stack(embs, 1)), sent

    def fit(self):
        ytr = torch.tensor(self.S["y"]["tr"], device=DEV)
        N = len(ytr); q = CFG["BS"] / N
        best, best_state, bad, self.steps = -1, None, 0, 0
        for ep in range(CFG["EPOCHS"]):
            self.calibrating = ep < CFG["VFL_ATTACK_START"]
            self.attack_on = self.attack is not None and not self.calibrating
            for m in list(self.bottom.values()) + [self.top]: m.train()
            # Shuffled fixed-size batches: every training record is used exactly once per epoch.
            # With DP this gives an exact participation count (E epochs) for the insurer-side
            # accountant, which knows batch membership, so no subsampling amplification is claimed.
            perm = np.random.permutation(N)
            batches = [perm[i:i + CFG["BS"]] for i in range(0, N, CFG["BS"])]
            for b in batches:
                if len(b) < 2: continue
                self.opt_top.zero_grad()
                for o in self.opt.values(): o.zero_grad()
                logits, sent = self._forward(b, "tr", True)
                loss = F.cross_entropy(logits, ytr[b], weight=self.cw)
                loss.backward()                                       # active side
                for p, (msg, recv) in sent.items():                   # gradient message back
                    if recv.grad is not None and msg.requires_grad:
                        msg.backward(recv.grad)                        # passive side
                        if self.dp_sigma: self._dp_sgd_step(p, len(b))
                    self.bytes_sent += recv.numel() * 4
                for o in self.opt.values(): o.step()
                self.opt_top.step(); self.steps += 1
            v = best_threshold_free(self.S["y"]["va"], self.predict("va"))
            if v > best and not self.attack_on:
                best, bad = v, 0
                best_state = ({p: {k: t.clone() for k, t in m.state_dict().items()} for p, m in self.bottom.items()},
                              {k: t.clone() for k, t in self.top.state_dict().items()})
            elif self.attack is None:
                bad += 1
                if bad >= CFG["PATIENCE"]: break
        if self.attack is None and best_state:     # benign: best-on-validation
            for p, sd in best_state[0].items(): self.bottom[p].load_state_dict(sd)
            self.top.load_state_dict(best_state[1])
        return self

    def _dp_sgd_step(self, p, B):
        """Passive-party DP-SGD: clip each record's gradient contribution to C_g and add
        N(0, sigma^2 C_g^2) to the sum, so the bottom model (and hence every later embedding)
        is a DP function of the party's records. Replaces .grad before the optimizer step."""
        params = [w for w in self.bottom[p].parameters() if w.requires_grad]
        gs = [w.grad_sample.reshape(w.grad_sample.shape[0], -1) for w in params]
        norms = torch.cat(gs, 1).norm(dim=1)
        factor = torch.clamp(CFG["DP_CG"] / norms.clamp(min=1e-12), max=1.0)
        for w, g in zip(params, gs):
            summed = (g * factor[:, None]).sum(0)
            noise = torch.randn_like(summed) * self.dp_sigma * CFG["DP_CG"]
            w.grad = ((summed + noise) / B).view_as(w)
            w.grad_sample = None

    def predict(self, split):
        for m in list(self.bottom.values()) + [self.top]: m.eval()
        out = []
        with torch.no_grad():
            n = len(self.S["y"][split])
            for i in range(0, n, 4096):
                logits, _ = self._forward(np.arange(i, min(n, i + 4096)), split, False)
                out.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def evaluate(self):
        return metrics(self.S["y"]["te"], self.predict("te"))


# ============================================================================ DP accounting
def dp_epsilon_insurer(sigma, epochs, delta):
    """Privacy loss of one passive-party record against the insurer (who knows batch membership).
    Each epoch the record is used exactly once, in two Gaussian mechanisms: its clipped embedding
    (sensitivity 2C, noise sigma*C) and its clipped DP-SGD gradient (sensitivity 2C_g, noise sigma*C_g).
    Replace-one adjacency -> effective noise multiplier sigma/2 for each; no subsampling amplification,
    so 2*E un-amplified compositions (sample_rate = 1)."""
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    acc.history = [(sigma / 2.0, 1.0, 2 * int(epochs))]
    return acc.get_epsilon(delta)


def sigma_for_epsilon(eps, epochs, delta):
    lo, hi = 0.1, 2000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if dp_epsilon_insurer(mid, epochs, delta) > eps: lo = mid
        else: hi = mid
    return hi


# ============================================================================ EXPERIMENTS
def agg_rows(rows, keys):
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in keys and pd.api.types.is_numeric_dtype(df[c]) and c != "seed"]
    g = df.groupby(keys, sort=False)[num]
    m, s = g.mean(), g.std(ddof=1).fillna(0)
    out = m.copy().astype(object)
    for c in num:
        out[c] = [f"{a:.2f} ± {b:.2f}" if c not in ("roc_auc", "pr_auc_fraud") else f"{a:.3f} ± {b:.3f}"
                  for a, b in zip(m[c], s[c])]
    return df, out.reset_index()


def exp_main(X, y, seeds, out):
    rows = []
    for sd in seeds:
        S = make_split(X, y, sd)
        runs = {
            "Centralized NN (upper bound)": lambda: train_central(S, sd),
            "Logistic Regression (centralized)": lambda: train_sklearn(S, "lr"),
            "Gradient Boosting (centralized)": lambda: train_sklearn(S, "hgb"),
            "Insurer only (no federation)": lambda: train_central(S, sd, feats="insurer"),
            "HFL FedAvg, IID (10 clients)": lambda: train_hfl(S, sd)[0],
            "HFL FedAvg, non-IID Dir(0.5)": lambda: train_hfl(S, sd, partition="dirichlet")[0],
            "VFL (split learning)": lambda: VFL(S, sd).fit().evaluate(),
            "VFL + Risk gate": lambda: VFL(S, sd, risk=True).fit().evaluate(),
        }
        for name, fn in runs.items():
            t0 = time.time(); r = fn(); r["time_s"] = time.time() - t0
            rows.append(dict(model=name, seed=sd, **r)); print(f"[main] seed {sd} {name}: AUC {r['roc_auc']:.3f}")
    raw, tab = agg_rows(rows, ["model"])
    raw.to_csv(f"{out}/main_raw.csv", index=False); tab.to_csv(f"{out}/main_table.csv", index=False)
    return tab


def exp_hfl_attack(X, y, seeds, out):
    rows, logs = [], []
    for sd in seeds:
        S = make_split(X, y, sd)
        for f in [0, 1, 2, 3]:
            for agg in ["mean", "zt", "krum", "zt_krum"]:
                r, log = train_hfl(S, sd, f=f, agg=agg)
                rows.append(dict(aggregator=agg, f=f, seed=sd, **r))
                logs += [dict(aggregator=agg, f=f, seed=sd, **l) for l in log]
                print(f"[hfl-attack] seed {sd} f={f} {agg}: acc {r['acc']:.2f}")
    raw, tab = agg_rows(rows, ["aggregator", "f"])
    raw.to_csv(f"{out}/hfl_attack_raw.csv", index=False); tab.to_csv(f"{out}/hfl_attack_table.csv", index=False)
    pd.DataFrame(logs).to_csv(f"{out}/hfl_attack_rounds.csv", index=False)
    return tab


def exp_vfl_attack(X, y, seeds, out):
    rows = []
    scen = [("none", ()), ("noise", ("hospital",)), ("noise", ("outpatient",)),
            ("noise", ("hospital", "outpatient")), ("scale", ("hospital",)), ("shuffle", ("hospital",))]
    for sd in seeds:
        S = make_split(X, y, sd)
        for atk, who in scen:
            for defend in [False, True]:
                v = VFL(S, sd, risk=True, attack=None if atk == "none" else atk,
                        attack_parties=who, defend=defend).fit()
                r = v.evaluate()
                rows.append(dict(attack=atk, malicious="+".join(who) or "-", defence="ZT" if defend else "none",
                                 seed=sd, dropped_batches=sum(v.dropped.values()), **r))
                print(f"[vfl-attack] seed {sd} {atk} {who} defend={defend}: acc {r['acc']:.2f}")
    raw, tab = agg_rows(rows, ["attack", "malicious", "defence"])
    raw.to_csv(f"{out}/vfl_attack_raw.csv", index=False); tab.to_csv(f"{out}/vfl_attack_table.csv", index=False)
    return tab


def exp_dp(X, y, seeds, out, targets=(16.0, 8.0, 4.0, 2.0, 1.0)):
    """Feature-level DP for passive parties, accounted against the insurer.
    All runs (including the non-private baseline) use LayerNorm bottoms (no cross-row coupling)
    and the same fixed budget of E epochs without early stopping."""
    rows = []
    epochs = CFG["EPOCHS"]
    old = CFG["PATIENCE"]; CFG["PATIENCE"] = 10 ** 6
    try:
        for sd in seeds:
            S = make_split(X, y, sd)
            v = VFL(S, sd, risk=True, norm="layer").fit(); r = v.evaluate()
            rows.append(dict(target_eps="inf", sigma=0.0, eps=np.inf, epochs=epochs, steps=v.steps, seed=sd, **r))
            print(f"[dp] seed {sd} no DP: AUC {r['roc_auc']:.3f}")
            for eps in targets:
                sig = sigma_for_epsilon(eps, epochs, CFG["DP_DELTA"])
                v = VFL(S, sd, risk=True, dp_sigma=sig, norm="layer").fit()
                got = dp_epsilon_insurer(sig, epochs, CFG["DP_DELTA"])
                r = v.evaluate()
                rows.append(dict(target_eps=eps, sigma=sig, eps=got, epochs=epochs, steps=v.steps, seed=sd, **r))
                print(f"[dp] seed {sd} eps={got:.2f} sigma={sig:.2f}: AUC {r['roc_auc']:.3f}")
    finally:
        CFG["PATIENCE"] = old
    raw, tab = agg_rows(rows, ["target_eps"])
    raw.to_csv(f"{out}/dp_raw.csv", index=False); tab.to_csv(f"{out}/dp_table.csv", index=False)
    return tab


def exp_imbalance(X, y, seeds, out, prevalences=None):
    prevalences = prevalences or CFG["IMB_PREV"]
    rows = []
    for prev in prevalences:
        for sd in seeds:
            S = make_split(X, y, sd, prevalence=None if prev == "natural" else prev)
            for name, kw in [("VFL", dict()), ("VFL + Risk gate", dict(risk=True)),
                             ("VFL + class weights", dict(weighted=True)),
                             ("VFL + Risk gate + class weights", dict(risk=True, weighted=True))]:
                r = VFL(S, sd, **kw).fit().evaluate()
                rows.append(dict(prevalence=prev, model=name, seed=sd, **r))
                print(f"[imbalance] prev {prev} seed {sd} {name}: PR-AUC {r['pr_auc_fraud']:.3f}")
            r = train_sklearn(S, "hgb")
            rows.append(dict(prevalence=prev, model="Gradient Boosting (centralized)", seed=sd, **r))
    raw, tab = agg_rows(rows, ["prevalence", "model"])
    raw.to_csv(f"{out}/imbalance_raw.csv", index=False); tab.to_csv(f"{out}/imbalance_table.csv", index=False)
    return tab


def _paired_stats(y, pa, pb, B=2000, rng=None):
    """Per-seed paired bootstrap of the test set: returns array of (AUC_a - AUC_b, AP_a - AP_b)."""
    rng = rng or np.random.default_rng(0)
    n, out = len(y), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max(): continue
        out.append((roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]),
                    average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i])))
    return np.array(out)


def exp_extra(X, y, seeds, out):
    """Party ablation, simpler VFL architectures, and paired significance tests."""
    from scipy import stats
    rows, preds = [], {}
    for sd in seeds:
        S = make_split(X, y, sd)
        runs = {
            "Insurer only (no federation)": lambda: train_central(S, sd, feats="insurer", return_prob=True),
            "Insurer only, logistic regression": lambda: train_sklearn(S, "lr", feats="insurer", return_prob=True),
            "VFL: insurer + inpatient": lambda: _vfl_pred(VFL(S, sd, parties=["hospital", "insurer"])),
            "VFL: insurer + outpatient": lambda: _vfl_pred(VFL(S, sd, parties=["insurer", "outpatient"])),
            "VFL: all three parties": lambda: _vfl_pred(VFL(S, sd)),
            "VFL, MLP top (no transformer)": lambda: _vfl_pred(VFL(S, sd, arch="mlp_top")),
            "VFL, linear (vertical logistic regression)": lambda: _vfl_pred(VFL(S, sd, arch="linear")),
            "Centralized NN (upper bound)": lambda: train_central(S, sd, return_prob=True),
            "Logistic Regression (centralized)": lambda: train_sklearn(S, "lr", return_prob=True),
        }
        for name, fn in runs.items():
            t0 = time.time(); r, p = fn()
            rows.append(dict(model=name, seed=sd, time_s=time.time() - t0, **r)); preds[(name, sd)] = p
            print(f"[extra] seed {sd} {name}: AUC {r['roc_auc']:.3f}")
        preds[("y", sd)] = S["y"]["te"]
    raw, tab = agg_rows(rows, ["model"])
    raw.to_csv(f"{out}/extra_raw.csv", index=False); tab.to_csv(f"{out}/extra_table.csv", index=False)
    pd.DataFrame([dict(model=k[0], seed=k[1], idx=i, value=v) for k, arr in preds.items() for i, v in enumerate(arr)]
                 ).to_csv(f"{out}/extra_test_predictions.csv", index=False)
    comps = [("VFL: all three parties", "Insurer only (no federation)"),
             ("VFL: insurer + inpatient", "Insurer only (no federation)"),
             ("VFL: insurer + outpatient", "Insurer only (no federation)"),
             ("VFL: all three parties", "VFL: insurer + inpatient"),
             ("VFL: all three parties", "Centralized NN (upper bound)"),
             ("VFL: all three parties", "Logistic Regression (centralized)"),
             ("VFL, linear (vertical logistic regression)", "VFL: all three parties"),
             ("VFL, MLP top (no transformer)", "VFL: all three parties")]
    srows = []
    for a, b in comps:
        boots, d_auc, d_ap = [], [], []
        for k, sd in enumerate(seeds):
            yy = preds[("y", sd)]
            d_auc.append(roc_auc_score(yy, preds[(a, sd)]) - roc_auc_score(yy, preds[(b, sd)]))
            d_ap.append(average_precision_score(yy, preds[(a, sd)]) - average_precision_score(yy, preds[(b, sd)]))
            boots.append(_paired_stats(yy, preds[(a, sd)], preds[(b, sd)], rng=np.random.default_rng(1000 + k)))
        m = min(len(x) for x in boots)
        pooled = np.mean([x[:m] for x in boots], axis=0)          # mean over seeds, per bootstrap draw
        lo, hi = np.percentile(pooled, [2.5, 97.5], axis=0)
        t_auc = stats.ttest_1samp(d_auc, 0.0); t_ap = stats.ttest_1samp(d_ap, 0.0)
        srows.append(dict(comparison=f"{a} vs. {b}",
                          d_roc_auc=np.mean(d_auc), ci_roc_auc=f"[{lo[0]:+.3f}, {hi[0]:+.3f}]", p_roc_auc=t_auc.pvalue,
                          d_pr_auc=np.mean(d_ap), ci_pr_auc=f"[{lo[1]:+.3f}, {hi[1]:+.3f}]", p_pr_auc=t_ap.pvalue,
                          boot_p_roc_auc=float(np.mean(pooled[:, 0] <= 0) if np.mean(d_auc) > 0 else np.mean(pooled[:, 0] >= 0))))
    st = pd.DataFrame(srows); st.to_csv(f"{out}/significance_table.csv", index=False)
    print(st.to_string(index=False))
    return tab


def _vfl_pred(v):
    v.fit(); p = v.predict("te")
    return metrics(v.S["y"]["te"], p), p


def exp_overhead(X, y, out):
    S = make_split(X, y, 42)
    old = CFG["EPOCHS"], CFG["PATIENCE"]; CFG["EPOCHS"], CFG["PATIENCE"] = 3, 10 ** 6
    t0 = time.time(); train_central(S, 42); tc = (time.time() - t0) / 3
    v = VFL(S, 42, risk=True, defend=True); t0 = time.time(); v.fit(); tv = (time.time() - t0) / 3
    CFG["EPOCHS"], CFG["PATIENCE"] = old
    tab = pd.DataFrame([
        dict(setting="Centralized NN", sec_per_epoch=tc, MB_exchanged_per_epoch=0.0),
        dict(setting="VFL + Risk + ZT", sec_per_epoch=tv, MB_exchanged_per_epoch=v.bytes_sent / 3 / 1e6),
    ])
    tab["hardware"] = f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | torch {torch.__version__}"
    tab.to_csv(f"{out}/overhead_table.csv", index=False)
    return tab


# ============================================================================ PARTY-PRESENCE / CONTENT ABLATION

def exp_party_ablation(X, y, seeds, out):
    """Isolate whether VFL gains come from party presence, claim volume, or claim content.

    The same provider split, insurer features, model, and training protocol are used
    for every variant within a seed. Counts are separated from claim-content features.
    """
    import copy

    ip_cols = list(X["hospital"].columns)
    op_cols = list(X["outpatient"].columns)
    ip_count_cols = [c for c in ip_cols if c in {
        "ip_claims", "ip_benes", "ip_claims_per_bene", "ip_claims_per_attending"
    }]
    op_count_cols = [c for c in op_cols if c in {
        "op_claims", "op_benes", "op_claims_per_bene", "op_claims_per_attending"
    }]

    # Presence only; presence plus volume; content excluding presence and volume; all.
    variants = {
        "Inpatient: presence only": ("hospital", ["ip_present"]),
        "Inpatient: presence + counts": ("hospital", ["ip_present"] + ip_count_cols),
        "Inpatient: content only": ("hospital", [c for c in ip_cols if c != "ip_present" and c not in ip_count_cols]),
        "Inpatient: all features": ("hospital", ip_cols),
        "Outpatient: presence only": ("outpatient", ["op_present"]),
        "Outpatient: presence + counts": ("outpatient", ["op_present"] + op_count_cols),
        "Outpatient: content only": ("outpatient", [c for c in op_cols if c != "op_present" and c not in op_count_cols]),
        "Outpatient: all features": ("outpatient", op_cols),
    }

    rows = []
    for sd in seeds:
        # Baseline and all variants use exactly the same stratified split for this seed.
        base_split = make_split(X, y, sd)
        baseline_runs = {
            "Insurer only": ("insurer", None),
            "VFL: all three parties": ("all", None),
        }
        for name, (kind, _) in baseline_runs.items():
            if kind == "insurer":
                r, _ = train_central(base_split, sd, feats="insurer", return_prob=True)
            else:
                r, _ = _vfl_pred(VFL(base_split, sd))
            rows.append(dict(experiment=name, seed=sd, **r))
            print(f"[ablation] seed {sd} {name}: AUC {r['roc_auc']:.3f}")

        for name, (party, cols) in variants.items():
            Xv = {k: v.copy() for k, v in X.items()}
            Xv[party] = Xv[party][cols].copy()
            Sv = make_split(Xv, y, sd)
            parties = ["hospital", "insurer"] if party == "hospital" else ["insurer", "outpatient"]
            r, _ = _vfl_pred(VFL(Sv, sd, parties=parties))
            rows.append(dict(experiment=name, seed=sd, **r))
            print(f"[ablation] seed {sd} {name}: AUC {r['roc_auc']:.3f}")

    raw, tab = agg_rows(rows, ["experiment"])
    raw.to_csv(f"{out}/party_ablation_raw.csv", index=False)
    tab.to_csv(f"{out}/party_ablation_table.csv", index=False)
    return tab


# ============================================================================ MAIN
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--exp", default="all", choices=["all", "main", "hfl_attack", "vfl_attack", "dp", "imbalance", "overhead", "extra", "ablation"])
    ap.add_argument("--quick", action="store_true", help="2 seeds, 4 epochs: smoke test only")
    ap.add_argument("--unit", default="provider", choices=["provider", "patient"],
                    help="provider = benchmark's native task (default); patient = provider-flag exposure label")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.quick:
        CFG.update(EPOCHS=4, PATIENCE=2, VFL_ATTACK_START=1, SEEDS_MAIN=[42, 123], SEEDS_COMP=[42, 123])
    if a.unit == "provider":
        CFG.update(BS=128, HFL_BS=32, EPOCHS=80, PATIENCE=12, VFL_ATTACK_START=10,
                   SEEDS_COMP=[42, 123, 456], IMB_PREV=["natural", 0.05, 0.025])
        if a.quick: CFG.update(EPOCHS=6, PATIENCE=3, VFL_ATTACK_START=2, SEEDS_MAIN=[42, 123], SEEDS_COMP=[42, 123])
        X, y, info = load_provider_data(a.data_dir)
    else:
        X, y, info = load_data(a.data_dir)
    info["config"] = {k: v for k, v in CFG.items()}
    json.dump(info, open(f"{a.out}/dataset_info.json", "w"), indent=2)
    print(f"Unit={a.unit}  N={info['N']:,}  fraud prevalence={info['prevalence']:.3f}")
    todo = ["main", "hfl_attack", "vfl_attack", "dp", "imbalance", "overhead", "extra", "ablation"] if a.exp == "all" else [a.exp]
    for e in todo:
        t = {"main": lambda: exp_main(X, y, CFG["SEEDS_MAIN"], a.out),
             "hfl_attack": lambda: exp_hfl_attack(X, y, CFG["SEEDS_COMP"], a.out),
             "vfl_attack": lambda: exp_vfl_attack(X, y, CFG["SEEDS_COMP"], a.out),
             "dp": lambda: exp_dp(X, y, CFG["SEEDS_COMP"], a.out),
             "imbalance": lambda: exp_imbalance(X, y, CFG["SEEDS_COMP"], a.out),
             "overhead": lambda: exp_overhead(X, y, a.out),
             "extra": lambda: exp_extra(X, y, CFG["SEEDS_MAIN"], a.out),
             "ablation": lambda: exp_party_ablation(X, y, CFG["SEEDS_MAIN"], a.out)}[e]()
        print(f"\n===== {e} =====\n{t.to_string(index=False)}\n")
