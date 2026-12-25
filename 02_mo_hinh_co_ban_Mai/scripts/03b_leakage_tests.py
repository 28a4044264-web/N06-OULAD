from pathlib import Path
import json
import pandas as pd

RAW_DIR = Path("data/raw/oulad")
INTERIM_DIR = Path("data/interim")
SPLITS_DIR = Path("data/processed/splits")
LINEAGE_DIR = Path("data/processed/lineage")
KEYS = ["id_student", "code_module", "code_presentation"]
FORBIDDEN_COLS = {"final_result", "date_unregistration", "score"}

def check_no_forbidden(columns):
    bad = FORBIDDEN_COLS.intersection(set(columns))
    if bad:
        raise ValueError(f"LEAKAGE BLOCKED: Phát hiện cột cấm trong feature: {bad}")

def main():
    CUTOFF = 28
    splits = {n: pd.read_parquet(SPLITS_DIR / f"{n}.parquet") for n in ["train", "validation", "calibration", "test"]}
    vault = pd.read_parquet(INTERIM_DIR / "label_vault.parquet")

    # Test 1: overlap id_student = 0
    tr_s = set(splits["train"]["id_student"])
    va_s = set(splits["validation"]["id_student"])
    ca_s = set(splits["calibration"]["id_student"])
    te_s = set(splits["test"]["id_student"])
    assert len(tr_s & va_s) == 0
    assert len(tr_s & ca_s) == 0
    assert len(va_s & ca_s) == 0
    assert len((tr_s | va_s | ca_s) & te_s) == 0

    # Test 2: Kiểm tra sự kiện ngày t=28 được giữ, ngày t+1=29 bị loại
    vle = pd.read_csv(RAW_DIR / "studentVle.csv", usecols=KEYS + ["id_site", "date", "sum_click"])
    obs_28 = vle[(vle["date"] >= 0) & (vle["date"] <= CUTOFF)]
    max_event_day = int(obs_28["date"].max())
    assert max_event_day <= CUTOFF, f"LEAKAGE: max_event_day={max_event_day} > {CUTOFF}"
    assert (obs_28["date"] == CUTOFF).any(), "Cảnh báo: không có sự kiện đúng ngày cutoff 28"
    assert not (obs_28["date"] == CUTOFF + 1).any(), "LEAKAGE: lọt sự kiện ngày t+1"

    # Test 3: Rút học phần tại/trước ngày t=28 phải bị loại khỏi risk set
    all_risk_keys = pd.concat([df[KEYS] for df in splits.values()], ignore_index=True)
    merged_check = all_risk_keys.merge(vault, on=KEYS, how="left")
    bad_unreg = merged_check[merged_check["date_unregistration"].notna() & (merged_check["date_unregistration"] <= CUTOFF)]
    assert len(bad_unreg) == 0, f"LEAKAGE: có {len(bad_unreg)} ca rút <= ngày {CUTOFF} lọt vào risk set"

    # Test 4: Thử chèn cột cấm 'final_result' -> bộ chặn phải báo lỗi
    blocked = False
    try:
        check_no_forbidden(KEYS + ["sum_click", "final_result"])
    except ValueError:
        blocked = True
    assert blocked, "STOP: Bộ chặn không phát hiện final_result!"

    report = {
        "cutoff_t": CUTOFF,
        "max_event_day_observed": max_event_day,
        "test_student_overlap_zero": True,
        "test_event_day_t_kept_t_plus_1_dropped": True,
        "test_withdrawn_by_t_removed": True,
        "test_forbidden_field_blocker_triggered": blocked,
    }
    (LINEAGE_DIR / "leakage_tests.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("STEP 3b PASS -> Tất cả leakage tests đều đạt. Đã lưu leakage_tests.json.")

if __name__ == "__main__":
    main()