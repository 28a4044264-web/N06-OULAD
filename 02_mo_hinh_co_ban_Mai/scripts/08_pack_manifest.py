import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(".")
OUT_DIR = ROOT / "outputs"
LINEAGE_DIR = ROOT / "data/processed/lineage"


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str | None:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracked_files = [
        ROOT / "requirements.lock.txt",
        LINEAGE_DIR / "split_lineage.json",
        LINEAGE_DIR / "leakage_tests.json",
        OUT_DIR / "baseline_selection.json",
        OUT_DIR / "baseline_runs.csv",
        OUT_DIR / "hgt_gru_smoke_cpu.json",
        OUT_DIR / "ablations.csv",
        OUT_DIR / "calibration.json",
        OUT_DIR / "paired_bootstrap.csv",
        OUT_DIR / "alerts.csv",
        OUT_DIR / "model_runs.csv",
        OUT_DIR / "predictions.parquet",
    ]

    manifest = {
        "protocol": "H01_OULAD",
        "cutoff_t": 28,
        "seeds": [11, 23, 37, 53, 71],
        "git_head_before_pack": git_head(),
        "notes": {
            "hgt_conv_status": "pytorch_only_smoke_fallback_due_to_torch_jit_script",
            "test_policy": "single_locked_evaluation_with_student_paired_bootstrap",
        },
        "artifacts": {
            str(p.as_posix()): {"exists": p.exists(), "sha256": sha256_file(p)}
            for p in tracked_files
        },
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("STEP 8 PASS -> Đã ghi outputs/run_manifest.json")


if __name__ == "__main__":
    main()