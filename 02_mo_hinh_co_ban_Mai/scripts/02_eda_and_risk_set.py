from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/oulad")
INTERIM_DIR = Path("data/interim")
KEYS = ["id_student", "code_module", "code_presentation"]
CUTOFFS = [28, 14, 42]
VALID_RESULTS = ["Withdrawn", "Pass", "Fail", "Distinction"]


def main():
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    si = pd.read_csv(RAW_DIR / "studentInfo.csv")
    sr = pd.read_csv(RAW_DIR / "studentRegistration.csv")
    courses = pd.read_csv(RAW_DIR / "courses.csv")
    vle = pd.read_csv(RAW_DIR / "studentVle.csv", usecols=KEYS + ["id_site", "date", "sum_click"])
    sa = pd.read_csv(RAW_DIR / "studentAssessment.csv")

    # 1. Tách kho nhãn độc lập (không đưa vào kho feature)
    label_vault = si[KEYS + ["final_result"]].merge(
        sr[KEYS + ["date_registration", "date_unregistration"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    label_vault.to_parquet(INTERIM_DIR / "label_vault.parquet", index=False)

    # 2. Nối khóa đăng ký + độ dài kỳ và đưa bản ghi mâu thuẫn/thiếu mốc vào quarantine
    base = label_vault.merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )

    bad_mask = (
        base["module_presentation_length"].isna()
        | base["final_result"].isna()
        | ~base["final_result"].isin(VALID_RESULTS)
        | base["date_registration"].isna()
        | (
            base["date_unregistration"].notna()
            & base["date_registration"].notna()
            & (base["date_unregistration"] < base["date_registration"])
        )
        # Đồng bộ 102 dòng mâu thuẫn (93 Withdrawn thiếu ngày rút + 9 không Withdrawn có ngày rút)
        | ((base["final_result"] == "Withdrawn") & base["date_unregistration"].isna())
        | ((base["final_result"] != "Withdrawn") & base["date_unregistration"].notna())
    )
    quarantine = base[bad_mask].copy()
    quarantine.to_csv(INTERIM_DIR / "label_quarantine.csv", index=False)

    eligible = base[~bad_mask].copy()

    # 3. Làm sạch & lưu dữ liệu sự kiện (không lấy date < 0, bỏ score, lọc is_banked == 0)
    vle_valid = vle[vle["date"].notna() & (vle["date"] >= 0)].copy()
    sa_valid = (
        sa[
            (sa["is_banked"].fillna(0) == 0)
            & sa["date_submitted"].notna()
            & (sa["date_submitted"] >= 0)
        ]
        .drop(columns=["score"], errors="ignore")
        .copy()
    )
    vle_valid.to_parquet(INTERIM_DIR / "vle_clean_ge0.parquet", index=False)
    sa_valid.to_parquet(INTERIM_DIR / "sa_clean_no_score.parquet", index=False)

    vle_keys = set(zip(vle_valid["id_student"], vle_valid["code_module"], vle_valid["code_presentation"]))
    elig_keys = set(zip(eligible["id_student"], eligible["code_module"], eligible["code_presentation"]))
    missing_vle_rate = 1.0 - (len(elig_keys & vle_keys) / max(1, len(elig_keys)))

    unreg_gt_len_mask = (
        eligible["date_unregistration"].notna()
        & (eligible["date_unregistration"] > eligible["module_presentation_length"])
    )
    n_unreg_gt_len = int(unreg_gt_len_mask.sum())

    # 4. Xây risk set cho t = 28 (chính) và t = 14, 42 (phụ) + cổng STOP thiếu lớp
    cohort_rows = []
    for t in CUTOFFS:
        reg_after_t = eligible["date_registration"] > t
        started = eligible[~reg_after_t].copy()
        withdrawn_by_t = started["date_unregistration"].notna() & (started["date_unregistration"] <= t)
        risk_set = started[~withdrawn_by_t].copy()

        # Không siết <= module_presentation_length để tránh ép nhầm ca rút trễ thành y = 0
        risk_set["y"] = (
            (risk_set["final_result"] == "Withdrawn")
            & risk_set["date_unregistration"].notna()
            & (risk_set["date_unregistration"] > t)
        ).astype(int)

        n_pos = int(risk_set["y"].sum())
        n_neg = int((risk_set["y"] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise RuntimeError(f"STOP Step 2 tại t={t}: cohort thiếu lớp (pos={n_pos}, neg={n_neg})")

        n_pos_gt_len = int(
            (
                (risk_set["y"] == 1)
                & (risk_set["date_unregistration"] > risk_set["module_presentation_length"])
            ).sum()
        )

        risk_set[KEYS + ["y"]].to_parquet(INTERIM_DIR / f"risk_set_t{t}.parquet", index=False)
        cohort_rows.append({
            "cutoff_t": t,
            "is_primary": t == 28,
            "n_eligible": len(eligible),
            "n_dropped_reg_after_t": int(reg_after_t.sum()),
            "n_dropped_withdrawn_by_t": int(withdrawn_by_t.sum()),
            "n_risk_set": len(risk_set),
            "n_pos_withdrawn": n_pos,
            "n_pos_withdrawn_gt_len": n_pos_gt_len,
            "n_neg_other": n_neg,
            "pos_rate": round(n_pos / len(risk_set), 6),
        })

    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(INTERIM_DIR / "cohort_counts.csv", index=False)

    timeline_audit = pd.DataFrame([{
        "n_total_registrations": len(base),
        "n_quarantined": len(quarantine),
        "n_eligible": len(eligible),
        "n_unreg_gt_len": n_unreg_gt_len,
        "vle_rows_ge_0": len(vle_valid),
        "sa_rows_clean_no_score": len(sa_valid),
        "eligible_missing_vle_ge0_rate": round(missing_vle_rate, 6),
        "date_reg_min": eligible["date_registration"].min(),
        "date_reg_max": eligible["date_registration"].max(),
        "date_unreg_min": eligible["date_unregistration"].min(),
        "date_unreg_max": eligible["date_unregistration"].max(),
    }])
    timeline_audit.to_csv(INTERIM_DIR / "timeline_audit.csv", index=False)

    print(
        f"STEP 2 PASS -> quarantined={len(quarantine)}, eligible={len(eligible)}, "
        f"n_unreg_gt_len={n_unreg_gt_len}"
    )


if __name__ == "__main__":
    main()