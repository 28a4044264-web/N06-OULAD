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


def build_flat_df(df_split: pd.DataFrame, vle: pd.DataFrame, sa_agg: pd.DataFrame) -> pd.DataFrame:
    vle_sub = vle[(vle["date"] >= 0) & (vle["date"] <= CUTOFF)]
    vle_agg = vle_sub.groupby(KEYS, as_index=False).agg(
        vle_clicks_sum=("sum_click", "sum"),
        vle_clicks_mean=("sum_click", "mean"),
        vle_active_days=("date", "nunique"),
        vle_sites_nunique=("id_site", "nunique"),
    )
    out = df_split[KEYS + ["y"]].merge(vle_agg, on=KEYS, how="left").merge(sa_agg, on=KEYS, how="left")
    num_cols = [
        "vle_clicks_sum",
        "vle_clicks_mean",
        "vle_active_days",
        "vle_sites_nunique",
        "sub_count",
        "sub_weight_sum",
    ]
    out[num_cols] = out[num_cols].fillna(0.0)
    out["vle_clicks_log1p"] = np.log1p(out["vle_clicks_sum"])
    return out


def eval_subset(name: str, cols: list[str], tr: pd.DataFrame, va: pd.DataFrame, base_ap: float) -> dict:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    clf.fit(tr[cols].to_numpy(dtype=np.float32), tr["y"].to_numpy(dtype=np.int64))
    prob = clf.predict_proba(va[cols].to_numpy(dtype=np.float32))[:, 1]
    ap = float(average_precision_score(va["y"], prob))
    brier = float(brier_score_loss(va["y"], prob))
    return {
        "ablation": name,
        "n_features": len(cols),
        "val_ap": ap,
        "delta_ap_vs_full": ap - base_ap,
        "val_brier": brier,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_s = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_s = pd.read_parquet(SPLITS_DIR / "validation.parquet")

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

    tr = build_flat_df(train_s, vle, sa_agg)
    va = build_flat_df(val_s, vle, sa_agg)

    full_cols = [
        "vle_clicks_sum",
        "vle_clicks_mean",
        "vle_active_days",
        "vle_sites_nunique",
        "sub_count",
        "sub_weight_sum",
        "vle_clicks_log1p",
    ]
    no_res_cols = ["sub_count", "sub_weight_sum"]
    no_sub_cols = [c for c in full_cols if c not in {"sub_count", "sub_weight_sum"}]
    vle_only_cols = ["vle_clicks_sum", "vle_active_days", "vle_clicks_log1p"]

    full_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    full_clf.fit(tr[full_cols].to_numpy(dtype=np.float32), tr["y"].to_numpy(dtype=np.int64))
    full_ap = float(average_precision_score(va["y"], full_clf.predict_proba(va[full_cols])[:, 1]))

    rows = [
        eval_subset("full_flat", full_cols, tr, va, full_ap),
        eval_subset("drop_resource_edges", no_res_cols, tr, va, full_ap),
        eval_subset("drop_assessment_edges", no_sub_cols, tr, va, full_ap),
        eval_subset("vle_click_summary_only", vle_only_cols, tr, va, full_ap),
    ]

    # Xáo trộn ngẫu nhiên cột nộp bài (kiểm soát âm mức đặc trưng)
    rng = np.random.default_rng(11)
    va_shuf = va.copy()
    va_shuf["sub_count"] = rng.permutation(va_shuf["sub_count"].to_numpy())
    va_shuf["sub_weight_sum"] = rng.permutation(va_shuf["sub_weight_sum"].to_numpy())
    prob_shuf = full_clf.predict_proba(va_shuf[full_cols].to_numpy(dtype=np.float32))[:, 1]
    ap_shuf = float(average_precision_score(va["y"], prob_shuf))
    rows.append({
        "ablation": "shuffle_assessment_val",
        "n_features": len(full_cols),
        "val_ap": ap_shuf,
        "delta_ap_vs_full": ap_shuf - full_ap,
        "val_brier": float(brier_score_loss(va["y"], prob_shuf)),
    })

    out_df = pd.DataFrame(rows).sort_values("val_ap", ascending=False)
    out_df.to_csv(OUT_DIR / "ablations.csv", index=False)
    print("STEP 6 PASS -> Đã xuất outputs/ablations.csv")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()