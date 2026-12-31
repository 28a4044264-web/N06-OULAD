from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

RAW_DIR = Path("data/raw/oulad")
SPLITS_DIR = Path("data/processed/splits")
LINEAGE_DIR = Path("data/processed/lineage")
OUT_DIR = Path("outputs")

KEYS = ["id_student", "code_module", "code_presentation"]
CUTOFF = 28
SEEDS = [11, 23, 37, 53, 71]
N_WEEKS = 4  # ngày 0..28 chia 4 tuần (0-6, 7-13, 14-20, 21-28)

FORBIDDEN_FEATURE_COLS = {
    "score",
    "final_result",
    "date_unregistration",
    "is_banked",
    "gender",
    "region",
    "age_band",
    "highest_education",
    "imd_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
}


def assert_no_forbidden_columns(columns, stage: str) -> None:
    leaked = sorted(FORBIDDEN_FEATURE_COLS.intersection(columns))
    if leaked:
        raise ValueError(f"[LEAKAGE STOP] Phát hiện cột cấm tại {stage}: {leaked}")


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_features_up_to_cutoff(splits: dict[str, pd.DataFrame]):
    # 1. VLE logs trong [0, CUTOFF] (không lấy < 0, không dùng nhãn)
    vle = pd.read_csv(
        RAW_DIR / "studentVle.csv",
        usecols=KEYS + ["id_site", "date", "sum_click"],
    )
    vle["date"] = pd.to_numeric(vle["date"], errors="coerce")
    vle["sum_click"] = pd.to_numeric(vle["sum_click"], errors="coerce").fillna(0.0)
    vle = vle[vle["date"].notna() & (vle["date"] >= 0) & (vle["date"] <= CUTOFF)].copy()
    if not vle.empty and float(vle["date"].max()) > CUTOFF:
        raise ValueError("[LEAKAGE STOP] VLE max date vượt CUTOFF")
    vle["week"] = np.clip((vle["date"] // 7).astype(int), 0, N_WEEKS - 1)

    # 2. Assessment submissions sạch:
    #    - Loại score ở bản chính
    #    - Loại is_banked != 0
    #    - studentAssessment không có code_module/code_presentation -> merge qua id_assessment với assessments
    assess = pd.read_csv(
        RAW_DIR / "assessments.csv",
        usecols=["id_assessment", "code_module", "code_presentation", "weight"],
    ).drop_duplicates(subset=["id_assessment"])
    assess["weight"] = pd.to_numeric(assess["weight"], errors="coerce").fillna(0.0)

    sa_raw = pd.read_csv(RAW_DIR / "studentAssessment.csv")
    sa = sa_raw.drop(columns=["score"], errors="ignore").copy()
    sa["date_submitted"] = pd.to_numeric(sa["date_submitted"], errors="coerce")
    banked = pd.to_numeric(sa["is_banked"], errors="coerce").fillna(0) if "is_banked" in sa.columns else 0
    sa = sa[
        (banked == 0)
        & sa["date_submitted"].notna()
        & (sa["date_submitted"] >= 0)
        & (sa["date_submitted"] <= CUTOFF)
    ].copy()

    sa = sa.merge(
        assess,
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )
    sa = sa.dropna(subset=KEYS).copy()
    sa["id_student"] = sa["id_student"].astype(np.int64)
    if not sa.empty and float(sa["date_submitted"].max()) > CUTOFF:
        raise ValueError("[LEAKAGE STOP] Submission max date vượt CUTOFF")

    # 3. Tổng hợp đặc trưng bảng + cờ quan sát trước khi quy 0
    vle_agg = vle.groupby(KEYS, as_index=False).agg(
        vle_clicks_sum=("sum_click", "sum"),
        vle_clicks_mean=("sum_click", "mean"),
        vle_active_days=("date", "nunique"),
        vle_sites_nunique=("id_site", "nunique"),
    )
    vle_agg["vle_observed_in_window"] = 1

    sa_agg = sa.groupby(KEYS, as_index=False).agg(
        sub_count=("id_assessment", "count"),
        sub_weight_sum=("weight", "sum"),
    )
    sa_agg["sub_observed_in_window"] = 1

    # 4. Chuỗi tuần (sequence features: shape [N, N_WEEKS, 2])
    wk_clicks = vle.groupby(KEYS + ["week"], as_index=False)["sum_click"].sum()
    wk_days = (
        vle.groupby(KEYS + ["week"], as_index=False)["date"]
        .nunique()
        .rename(columns={"date": "active_days"})
    )

    num_cols = [
        "vle_clicks_sum",
        "vle_clicks_mean",
        "vle_active_days",
        "vle_sites_nunique",
        "sub_count",
        "sub_weight_sum",
    ]
    obs_cols = ["vle_observed_in_window", "sub_observed_in_window"]
    x_cols = num_cols + ["vle_clicks_log1p"] + obs_cols
    assert_no_forbidden_columns(x_cols, "feature_columns")

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lineage_splits: dict[str, dict] = {}

    for name, df in splits.items():
        assert_no_forbidden_columns(df.columns, f"split_{name}")
        if "y" not in df.columns:
            raise KeyError(f"Thiếu cột nhãn 'y' trong split {name}")

        base = df[KEYS + ["y"]].copy()
        feat = (
            base.merge(vle_agg, on=KEYS, how="left", validate="one_to_one")
            .merge(sa_agg, on=KEYS, how="left", validate="one_to_one")
        )

        for col in obs_cols:
            feat[col] = feat[col].fillna(0).astype(np.int64)
        for col in num_cols:
            feat[col] = pd.to_numeric(feat[col], errors="coerce").fillna(0.0).astype(np.float64)
        feat["vle_clicks_log1p"] = np.log1p(np.clip(feat["vle_clicks_sum"], 0.0, None))

        assert_no_forbidden_columns(feat[x_cols].columns, f"features_{name}")

        idx_map = {
            tuple(row): i
            for i, row in enumerate(base[KEYS].itertuples(index=False, name=None))
        }
        seq = np.zeros((len(base), N_WEEKS, 2), dtype=np.float32)

        sub_wk_c = wk_clicks.merge(base[KEYS], on=KEYS, how="inner")
        for r in sub_wk_c.itertuples(index=False):
            i = idx_map[(r.id_student, r.code_module, r.code_presentation)]
            seq[i, int(r.week), 0] = np.log1p(max(0.0, float(r.sum_click)))

        sub_wk_d = wk_days.merge(base[KEYS], on=KEYS, how="inner")
        for r in sub_wk_d.itertuples(index=False):
            i = idx_map[(r.id_student, r.code_module, r.code_presentation)]
            seq[i, int(r.week), 1] = float(r.active_days)

        out[name] = (
            feat[x_cols].to_numpy(dtype=np.float32),
            seq,
            feat["y"].to_numpy(dtype=np.int64),
        )

        lineage_splits[name] = {
            "n_rows": int(len(feat)),
            "max_vle_date_used": None if vle.empty else float(vle["date"].max()),
            "max_sub_date_used": None if sa.empty else float(sa["date_submitted"].max()),
            "vle_observed_rate": float(feat["vle_observed_in_window"].mean()),
            "sub_observed_rate": float(feat["sub_observed_in_window"].mean()),
        }

    LINEAGE_DIR.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__)
    lineage_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "H01_OULAD",
        "cutoff_t": CUTOFF,
        "n_weeks": N_WEEKS,
        "sequence_channels": ["log1p_clicks_sum", "active_days"],
        "keys": KEYS,
        "forbidden_columns_blocked": sorted(FORBIDDEN_FEATURE_COLS),
        "feature_columns": x_cols,
        "source_script": str(script_path.as_posix()),
        "source_script_sha256": sha256_file(script_path),
        "splits": lineage_splits,
    }
    (LINEAGE_DIR / "feature_lineage.json").write_text(
        json.dumps(lineage_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out


class SmallGRU(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def train_gru_seed(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = 11,
    d: int = 32,
    lr: float = 1e-3,
    epochs: int = 30,
    patience: int = 8,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pos = max(1, int(y_tr.sum()))
    neg = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    ds_tr = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32)))
    dl_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)

    model = SmallGRU(in_dim=x_tr.shape[-1], hidden_dim=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_ap = -1.0
    best_prob = None
    wait = 0
    x_va_t = torch.from_numpy(x_va)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob_va = torch.sigmoid(model(x_va_t)).numpy()
        ap = float(average_precision_score(y_va, prob_va))
        if ap > best_ap:
            best_ap = ap
            best_prob = prob_va
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_ap, best_prob


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        name: pd.read_parquet(SPLITS_DIR / f"{name}.parquet")
        for name in ["train", "validation", "calibration", "test"]
    }
    data = build_features_up_to_cutoff(splits)

    x_tr, s_tr, y_tr = data["train"]
    _, s_va, y_va = data["validation"]
    x_va = data["validation"][0]

    rows = []

    # 1. Prevalence baseline
    prev_prob = np.full(len(y_va), float(y_tr.mean()), dtype=np.float64)
    rows.append({
        "family": "prevalence",
        "config": "prior_mean",
        "seed": 11,
        "val_ap": float(average_precision_score(y_va, prev_prob)),
        "val_brier": float(brier_score_loss(y_va, prev_prob)),
    })

    # 2. Permutation leakage gate trên train (LR)
    rng = np.random.default_rng(11)
    y_tr_perm = rng.permutation(y_tr)
    perm_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    perm_clf.fit(x_tr, y_tr_perm)
    perm_prob_tr = perm_clf.predict_proba(x_tr)[:, 1]
    perm_ap_tr = float(average_precision_score(y_tr_perm, perm_prob_tr))
    prior_ap_tr = float(y_tr_perm.mean())
    print(f"[GATE] train permutation AP={perm_ap_tr:.4f} vs prior={prior_ap_tr:.4f}")
    if perm_ap_tr > prior_ap_tr + 0.05:
        raise RuntimeError("STOP Step 4: AP permutation trên train vượt nền đáng kể -> dừng dò leakage!")

    # 3. Tabular baselines
    candidates = []
    for c_val in [0.1, 1.0, 10.0]:
        candidates.append((
            "logreg",
            f"C={c_val}",
            lambda c=c_val: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000)),
        ))
    for depth in [6, 12, None]:
        candidates.append((
            "rf",
            f"depth={depth}",
            lambda d=depth: RandomForestClassifier(n_estimators=300, max_depth=d, n_jobs=-1, random_state=11),
        ))
    for depth in [3, 5, 7]:
        for lr in [0.03, 0.1]:
            candidates.append((
                "xgb",
                f"depth={depth}_lr={lr}",
                lambda d=depth, l=lr: xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=d,
                    learning_rate=l,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=11,
                ),
            ))
    for leaves in [15, 31]:
        for lr in [0.03, 0.1]:
            candidates.append((
                "histgb",
                f"leaves={leaves}_lr={lr}",
                lambda lv=leaves, l=lr: HistGradientBoostingClassifier(
                    max_leaf_nodes=lv,
                    learning_rate=l,
                    random_state=11,
                ),
            ))

    best_flat = {"val_ap": -1.0}
    for fam, cfg, ctor in candidates:
        clf = ctor()
        clf.fit(x_tr, y_tr)
        prob_va = clf.predict_proba(x_va)[:, 1]
        ap = float(average_precision_score(y_va, prob_va))
        brier = float(brier_score_loss(y_va, prob_va))
        rows.append({"family": fam, "config": cfg, "seed": 11, "val_ap": ap, "val_brier": brier})
        if ap > best_flat["val_ap"]:
            best_flat = {"family": fam, "config": cfg, "seed": 11, "val_ap": ap, "val_brier": brier}

    # 4. GRU sequence baseline
    best_seq = {"val_ap": -1.0}
    for d in [32, 64]:
        for lr in [3e-4, 1e-3]:
            ap, prob_va = train_gru_seed(s_tr, y_tr, s_va, y_va, seed=11, d=d, lr=lr)
            brier = float(brier_score_loss(y_va, prob_va))
            rows.append({"family": "gru_seq", "config": f"d={d}_lr={lr}", "seed": 11, "val_ap": ap, "val_brier": brier})
            if ap > best_seq["val_ap"]:
                best_seq = {"family": "gru_seq", "config": f"d={d}_lr={lr}", "seed": 11, "val_ap": ap, "val_brier": brier}

    runs_df = pd.DataFrame(rows).sort_values("val_ap", ascending=False)
    runs_df.to_csv(OUT_DIR / "baseline_runs.csv", index=False)

    selection = {
        "cutoff_t": CUTOFF,
        "seeds_protocol": SEEDS,
        "lineage_file": str((LINEAGE_DIR / "feature_lineage.json").as_posix()),
        "permutation_gate_train": {"perm_ap": perm_ap_tr, "prior_ap": prior_ap_tr},
        "frozen_best_flat": best_flat,
        "frozen_best_seq": best_seq,
    }
    (OUT_DIR / "baseline_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("STEP 4 PASS -> Đã khóa best flat & seq theo AP validation:")
    print(json.dumps(selection, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
