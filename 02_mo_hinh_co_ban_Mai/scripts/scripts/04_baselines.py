import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

RAW_DIR = Path("data/raw/oulad")
SPLITS_DIR = Path("data/processed/splits")
OUT_DIR = Path("outputs")
KEYS = ["id_student", "code_module", "code_presentation"]
CUTOFF = 28
SEEDS = [11, 23, 37, 53, 71]
N_WEEKS = 4  # ngày 0..28 chia 4 tuần (0-6, 7-13, 14-20, 21-28)


def build_features_up_to_cutoff(splits: dict[str, pd.DataFrame]):
    # 1. VLE logs <= CUTOFF (không lấy < 0, không dùng nhãn)
    vle = pd.read_csv(
        RAW_DIR / "studentVle.csv",
        usecols=KEYS + ["id_site", "date", "sum_click"],
    )
    vle = vle[(vle["date"] >= 0) & (vle["date"] <= CUTOFF)].copy()
    vle["week"] = np.clip(vle["date"] // 7, 0, N_WEEKS - 1).astype(int)

    # 2. Assessment submissions sạch (loại score ở bản chính, loại is_banked, date_submitted <= CUTOFF)
    assess = pd.read_csv(RAW_DIR / "assessments.csv", usecols=["id_assessment", "code_module", "code_presentation", "weight"])
    sa = pd.read_csv(RAW_DIR / "studentAssessment.csv")
    sa = sa[(sa["is_banked"].fillna(0) == 0) & sa["date_submitted"].notna() & (sa["date_submitted"] >= 0) & (sa["date_submitted"] <= CUTOFF)].copy()
    sa = sa.merge(assess, on="id_assessment", how="left")

    # Tổng hợp bảng (flat features)
    vle_agg = vle.groupby(KEYS, as_index=False).agg(
        vle_clicks_sum=("sum_click", "sum"),
        vle_clicks_mean=("sum_click", "mean"),
        vle_active_days=("date", "nunique"),
        vle_sites_nunique=("id_site", "nunique"),
    )
    sa_agg = sa.groupby(["id_student", "code_module", "code_presentation"], as_index=False).agg(
        sub_count=("id_assessment", "count"),
        sub_weight_sum=("weight", "sum"),
    )

    # Chuỗi tuần (sequence features: shape [N, N_WEEKS, 2])
    wk_clicks = vle.groupby(KEYS + ["week"], as_index=False)["sum_click"].sum()
    wk_days = vle.groupby(KEYS + ["week"], as_index=False)["date"].nunique()

    out = {}
    for name, df in splits.items():
        base = df[KEYS + ["y"]].copy()
        feat = base.merge(vle_agg, on=KEYS, how="left").merge(sa_agg, on=KEYS, how="left")
        num_cols = ["vle_clicks_sum", "vle_clicks_mean", "vle_active_days", "vle_sites_nunique", "sub_count", "sub_weight_sum"]
        feat[num_cols] = feat[num_cols].fillna(0.0)
        feat["vle_clicks_log1p"] = np.log1p(feat["vle_clicks_sum"])

        # Xây tensor chuỗi tuần
        idx_map = {tuple(row): i for i, row in enumerate(base[KEYS].itertuples(index=False, name=None))}
        seq = np.zeros((len(base), N_WEEKS, 2), dtype=np.float32)

        sub_wk_c = wk_clicks.merge(base[KEYS], on=KEYS, how="inner")
        for r in sub_wk_c.itertuples(index=False):
            i = idx_map[(r.id_student, r.code_module, r.code_presentation)]
            seq[i, int(r.week), 0] = np.log1p(float(r.sum_click))

        sub_wk_d = wk_days.merge(base[KEYS], on=KEYS, how="inner")
        for r in sub_wk_d.itertuples(index=False):
            i = idx_map[(r.id_student, r.code_module, r.code_presentation)]
            seq[i, int(r.week), 1] = float(r.date)

        X_cols = num_cols + ["vle_clicks_log1p"]
        out[name] = (feat[X_cols].to_numpy(dtype=np.float32), seq, feat["y"].to_numpy(dtype=np.int64))
    return out


class SmallGRU(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def train_gru_seed(X_tr, y_tr, X_va, y_va, seed=11, d=32, lr=1e-3, epochs=30, patience=8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pos = max(1, int(y_tr.sum()))
    neg = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    dl_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)

    model = SmallGRU(in_dim=X_tr.shape[-1], hidden_dim=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_ap = -1.0
    best_prob = None
    wait = 0
    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob_va = torch.sigmoid(model(torch.from_numpy(X_va))).numpy()
        ap = average_precision_score(y_va, prob_va)
        if ap > best_ap:
            best_ap = ap
            best_prob = prob_va
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_ap, best_prob


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {n: pd.read_parquet(SPLITS_DIR / f"{n}.parquet") for n in ["train", "validation", "calibration", "test"]}
    data = build_features_up_to_cutoff(splits)

    X_tr, S_tr, y_tr = data["train"]
    X_va, S_va, y_va = data["validation"]

    rows = []

    # 1. Prevalence baseline
    prev_prob = np.full_like(y_va, y_tr.mean(), dtype=np.float64)
    rows.append({
        "family": "prevalence", "config": "prior_mean", "seed": 11,
        "val_ap": float(average_precision_score(y_va, prev_prob)),
        "val_brier": float(brier_score_loss(y_va, prev_prob)),
    })

    # 2. Permutation leakage gate trên train (LR)
    rng = np.random.default_rng(11)
    y_tr_perm = rng.permutation(y_tr)
    perm_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    perm_clf.fit(X_tr, y_tr_perm)
    perm_prob_tr = perm_clf.predict_proba(X_tr)[:, 1]
    perm_ap_tr = float(average_precision_score(y_tr_perm, perm_prob_tr))
    prior_ap_tr = float(y_tr_perm.mean())
    print(f"[GATE] train permutation AP={perm_ap_tr:.4f} vs prior={prior_ap_tr:.4f}")
    if perm_ap_tr > prior_ap_tr + 0.05:
        raise RuntimeError("STOP Step 4: AP permutation trên train vượt nền đáng kể -> dừng dò leakage!")

    # 3. Tabular baselines (<= 12 cấu hình mỗi họ)
    candidates = []
    for C in [0.1, 1.0, 10.0]:
        candidates.append(("logreg", f"C={C}", lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))))
    for depth in [6, 12, None]:
        candidates.append(("rf", f"depth={depth}", lambda depth=depth: RandomForestClassifier(n_estimators=300, max_depth=depth, n_jobs=-1, random_state=11)))
    for depth in [3, 5, 7]:
        for lr in [0.03, 0.1]:
            candidates.append(("xgb", f"depth={depth}_lr={lr}", lambda depth=depth, lr=lr: xgb.XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=11)))
    for leaves in [15, 31]:
        for lr in [0.03, 0.1]:
            candidates.append(("histgb", f"leaves={leaves}_lr={lr}", lambda leaves=leaves, lr=lr: HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=lr, random_state=11)))

    best_flat = {"val_ap": -1.0}
    for fam, cfg, ctor in candidates:
        clf = ctor()
        clf.fit(X_tr, y_tr)
        prob_va = clf.predict_proba(X_va)[:, 1]
        ap = float(average_precision_score(y_va, prob_va))
        brier = float(brier_score_loss(y_va, prob_va))
        rows.append({"family": fam, "config": cfg, "seed": 11, "val_ap": ap, "val_brier": brier})
        if ap > best_flat["val_ap"]:
            best_flat = {"family": fam, "config": cfg, "val_ap": ap, "val_brier": brier}

    # 4. GRU sequence baseline
    best_seq = {"val_ap": -1.0}
    for d in [32, 64]:
        for lr in [3e-4, 1e-3]:
            ap, prob_va = train_gru_seed(S_tr, y_tr, S_va, y_va, seed=11, d=d, lr=lr)
            brier = float(brier_score_loss(y_va, prob_va))
            rows.append({"family": "gru_seq", "config": f"d={d}_lr={lr}", "seed": 11, "val_ap": float(ap), "val_brier": brier})
            if ap > best_seq["val_ap"]:
                best_seq = {"family": "gru_seq", "config": f"d={d}_lr={lr}", "val_ap": float(ap), "val_brier": brier}

    runs_df = pd.DataFrame(rows).sort_values("val_ap", ascending=False)
    runs_df.to_csv(OUT_DIR / "baseline_runs.csv", index=False)

    selection = {
        "cutoff_t": CUTOFF,
        "seeds_protocol": SEEDS,
        "permutation_gate_train": {"perm_ap": perm_ap_tr, "prior_ap": prior_ap_tr},
        "frozen_best_flat": best_flat,
        "frozen_best_seq": best_seq,
    }
    (OUT_DIR / "baseline_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("STEP 4 PASS -> Đã khóa best flat & seq theo AP validation:")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()