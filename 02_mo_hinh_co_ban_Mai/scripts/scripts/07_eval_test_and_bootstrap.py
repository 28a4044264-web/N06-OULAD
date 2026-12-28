import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW_DIR = Path("data/raw/oulad")
SPLITS_DIR = Path("data/processed/splits")
OUT_DIR = Path("outputs")
KEYS = ["id_student", "code_module", "code_presentation"]
CUTOFF = 28
SEEDS = [11, 23, 37, 53, 71]
N_BOOT = 2000


def build_flat(df_split: pd.DataFrame, vle: pd.DataFrame, sa_agg: pd.DataFrame) -> pd.DataFrame:
    vle_sub = vle[(vle["date"] >= 0) & (vle["date"] <= CUTOFF)]
    vle_agg = vle_sub.groupby(KEYS, as_index=False).agg(
        vle_clicks_sum=("sum_click", "sum"),
        vle_clicks_mean=("sum_click", "mean"),
        vle_active_days=("date", "nunique"),
        vle_sites_nunique=("id_site", "nunique"),
    )
    out = df_split[KEYS + ["y"]].merge(vle_agg, on=KEYS, how="left").merge(sa_agg, on=KEYS, how="left")
    cols = [
        "vle_clicks_sum",
        "vle_clicks_mean",
        "vle_active_days",
        "vle_sites_nunique",
        "sub_count",
        "sub_weight_sum",
    ]
    out[cols] = out[cols].fillna(0.0)
    out["vle_clicks_log1p"] = np.log1p(out["vle_clicks_sum"])
    return out


def paired_student_bootstrap(df_eval: pd.DataFrame, col_model: str, col_ref: str, n_boot: int = 2000, seed: int = 11):
    rng = np.random.default_rng(seed)
    students = df_eval["id_student"].drop_duplicates().to_numpy()
    groups = {sid: idx.to_numpy() for sid, idx in df_eval.groupby("id_student").groups.items()}

    deltas, ap_models, ap_refs = [], [], []
    dropped_single_class = 0
    for _ in range(n_boot):
        sampled_s = rng.choice(students, size=len(students), replace=True)
        idx = np.concatenate([groups[s] for s in sampled_s])
        y_b = df_eval["y"].to_numpy()[idx]
        if np.unique(y_b).size < 2:
            dropped_single_class += 1
            continue
        p_m = df_eval[col_model].to_numpy()[idx]
        p_r = df_eval[col_ref].to_numpy()[idx]
        ap_m = average_precision_score(y_b, p_m)
        ap_r = average_precision_score(y_b, p_r)
        ap_models.append(ap_m)
        ap_refs.append(ap_r)
        deltas.append(ap_m - ap_r)

    deltas = np.asarray(deltas, dtype=np.float64)
    return {
        "n_valid_boot": int(len(deltas)),
        "dropped_single_class": int(dropped_single_class),
        "delta_ap_mean": float(deltas.mean()),
        "delta_ap_ci95_low": float(np.percentile(deltas, 2.5)),
        "delta_ap_ci95_high": float(np.percentile(deltas, 97.5)),
        "model_ap_mean": float(np.mean(ap_models)),
        "ref_ap_mean": float(np.mean(ap_refs)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        k: pd.read_parquet(SPLITS_DIR / f"{k}.parquet")
        for k in ["train", "validation", "calibration", "test"]
    }
    vle = pd.read_csv(RAW_DIR / "studentVle.csv", usecols=KEYS + ["id_site", "date", "sum_click"])
    assess = pd.read_csv(
        RAW_DIR / "assessments.csv",
        usecols=["id_assessment", "code_module", "code_presentation", "weight"],
    )
    sa = pd.read_csv(RAW_DIR / "studentAssessment.csv")
    sa = sa[
        (sa["is_banked"].fillna(0) == 0)
        & sa["date_submitted"].notna()
        & (sa["date_submitted"] >= 0)
        & (sa["date_submitted"] <= CUTOFF)
    ].merge(assess, on="id_assessment", how="left")
    sa_agg = sa.groupby(KEYS, as_index=False).agg(
        sub_count=("id_assessment", "count"),
        sub_weight_sum=("weight", "sum"),
    )

    feats = {k: build_flat(v, vle, sa_agg) for k, v in splits.items()}
    x_cols = [
        "vle_clicks_sum",
        "vle_clicks_mean",
        "vle_active_days",
        "vle_sites_nunique",
        "sub_count",
        "sub_weight_sum",
        "vle_clicks_log1p",
    ]

    tr, cal, te = feats["train"], feats["calibration"], feats["test"]
    y_tr = tr["y"].to_numpy(dtype=np.int64)
    y_te = te["y"].to_numpy(dtype=np.int64)

    # Prevalence (đối chứng nền)
    p_prev_te = np.full(len(te), float(y_tr.mean()), dtype=np.float64)

    # Logistic Regression (đối chứng bảng đã khóa ở Bước 4)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    clf.fit(tr[x_cols].to_numpy(dtype=np.float32), y_tr)
    p_lr_cal = clf.predict_proba(cal[x_cols].to_numpy(dtype=np.float32))[:, 1]
    p_lr_te = clf.predict_proba(te[x_cols].to_numpy(dtype=np.float32))[:, 1]

    # Lưu dự báo test (1 dòng / K)
    pred_df = te[KEYS + ["y"]].copy()
    pred_df["prob_prevalence"] = p_prev_te
    pred_df["prob_logreg"] = p_lr_te
    pred_df.to_parquet(OUT_DIR / "predictions.parquet", index=False)

    # Lưu hiệu chuẩn (đo trên calibration & test)
    cal_report = {
        "cutoff_t": CUTOFF,
        "calibration_brier_logreg": float(brier_score_loss(cal["y"], p_lr_cal)),
        "test_ap_prevalence": float(average_precision_score(y_te, p_prev_te)),
        "test_brier_prevalence": float(brier_score_loss(y_te, p_prev_te)),
        "test_ap_logreg": float(average_precision_score(y_te, p_lr_te)),
        "test_brier_logreg": float(brier_score_loss(y_te, p_lr_te)),
    }
    (OUT_DIR / "calibration.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")

    # Paired bootstrap theo id_student (LR vs Prevalence)
    boot = paired_student_bootstrap(pred_df, "prob_logreg", "prob_prevalence", n_boot=N_BOOT, seed=SEEDS[0])
    boot["comparison"] = "logreg_vs_prevalence"
    pd.DataFrame([boot]).to_csv(OUT_DIR / "paired_bootstrap.csv", index=False)

    # Top-k (10% ngân sách tư vấn)
    k = max(1, int(np.ceil(0.10 * len(pred_df))))
    order = np.argsort(-p_lr_te)[:k]
    tp_k = int(y_te[order].sum())
    alerts_df = pd.DataFrame([{
        "budget_frac": 0.10,
        "k_alerts": k,
        "tp_caught": tp_k,
        "precision_at_k": float(tp_k / k),
        "recall_at_k": float(tp_k / max(1, int(y_te.sum()))),
    }])
    alerts_df.to_csv(OUT_DIR / "alerts.csv", index=False)

    # Tổng hợp model_runs.csv mức test
    runs_df = pd.DataFrame([
        {"model": "prevalence", "split": "test", "ap": cal_report["test_ap_prevalence"], "brier": cal_report["test_brier_prevalence"]},
        {"model": "logreg_C1", "split": "test", "ap": cal_report["test_ap_logreg"], "brier": cal_report["test_brier_logreg"]},
    ])
    runs_df.to_csv(OUT_DIR / "model_runs.csv", index=False)

    print("STEP 7 PASS -> Đã xuất predictions.parquet, calibration.json, paired_bootstrap.csv, alerts.csv, model_runs.csv")
    print(json.dumps({"calibration": cal_report, "bootstrap": boot}, indent=2))


if __name__ == "__main__":
    main()