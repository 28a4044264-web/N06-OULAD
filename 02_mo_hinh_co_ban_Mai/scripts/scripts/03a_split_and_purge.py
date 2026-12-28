import hashlib
import json
from pathlib import Path
import pandas as pd

INTERIM_DIR = Path("data/interim")
SPLITS_DIR = Path("data/processed/splits")
LINEAGE_DIR = Path("data/processed/lineage")
KEYS = ["id_student", "code_module", "code_presentation"]

def hash_keys(df: pd.DataFrame) -> str:
    s = (
        df[KEYS]
        .astype(str)
        .sort_values(KEYS)
        .agg("|".join, axis=1)
        .str.cat(sep="\n")
    )
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    LINEAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Dùng risk set mốc chính t = 28 làm chuẩn chia split
    r28 = pd.read_parquet(INTERIM_DIR / "risk_set_t28.parquet")

    # 1. Chia theo khối code_presentation (ứng viên: 2013B -> 2013J -> 2014B/2014J)
    presentations = sorted(r28["code_presentation"].unique().tolist())
    print("Presentations found:", presentations)

    train_p = {"2013B"}
    val_cal_p = {"2013J"}
    test_p = {"2014B", "2014J"}

    train_df = r28[r28["code_presentation"].isin(train_p)].copy()
    val_cal_raw = r28[r28["code_presentation"].isin(val_cal_p)].copy()
    test_raw = r28[r28["code_presentation"].isin(test_p)].copy()

    # 2. Purge id_student đã xuất hiện ở train khỏi validation/calibration
    train_students = set(train_df["id_student"])
    val_cal_purged = val_cal_raw[~val_cal_raw["id_student"].isin(train_students)].copy()

    # Chia đôi validation và calibration theo id_student (không trùng người)
    vc_students = sorted(val_cal_purged["id_student"].unique().tolist())
    mid = len(vc_students) // 2
    cal_students = set(vc_students[:mid])
    val_df = val_cal_purged[~val_cal_purged["id_student"].isin(cal_students)].copy()
    cal_df = val_cal_purged[val_cal_purged["id_student"].isin(cal_students)].copy()

    # 3. Purge khỏi test mọi id_student đã gặp ở train / validation / calibration
    seen_before_test = train_students | set(val_df["id_student"]) | set(cal_df["id_student"])
    test_df = test_raw[~test_raw["id_student"].isin(seen_before_test)].copy()

    # 4. Kiểm tra bắt buộc overlap = 0 và có đủ 2 lớp (0/1)
    assert len(set(train_df["id_student"]) & set(val_df["id_student"])) == 0
    assert len(set(train_df["id_student"]) & set(cal_df["id_student"])) == 0
    assert len(set(val_df["id_student"]) & set(cal_df["id_student"])) == 0
    assert len(seen_before_test & set(test_df["id_student"])) == 0

    splits = {
        "train": train_df,
        "validation": val_df,
        "calibration": cal_df,
        "test": test_df,
    }
    for name, df in splits.items():
        n_pos = int(df["y"].sum())
        n_neg = int((df["y"] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise RuntimeError(f"STOP: Split '{name}' thiếu lớp (pos={n_pos}, neg={n_neg})")
        df[KEYS + ["y"]].to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)

    # 5. Xuất lineage
    lineage = {
        "presentations": {
            "train": sorted(train_p),
            "validation_calibration": sorted(val_cal_p),
            "test": sorted(test_p),
        },
        "overlap_id_student": 0,
        "purged_from_val_cal": int(len(val_cal_raw) - len(val_cal_purged)),
        "purged_from_test": int(len(test_raw) - len(test_df)),
        "splits": {
            name: {
                "rows": int(len(df)),
                "unique_students": int(df["id_student"].nunique()),
                "pos": int(df["y"].sum()),
                "neg": int((df["y"] == 0).sum()),
                "sha256": hash_keys(df),
            }
            for name, df in splits.items()
        },
    }
    (LINEAGE_DIR / "split_lineage.json").write_text(
        json.dumps(lineage, indent=2), encoding="utf-8"
    )
    print("STEP 3a PASS -> Đã lưu splits/ và lineage/split_lineage.json (overlap=0).")

if __name__ == "__main__":
    main()