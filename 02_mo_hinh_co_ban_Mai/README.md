# 02_mo_hinh_co_ban_Mai (H01 — OULAD)

Thư mục chứa mã nguồn đối chứng, kiểm tra rò rỉ, ablation, đánh giá `test` và manifest cho nhánh H01 trên OULAD.

## Cấu trúc
- `scripts/`: các script chạy theo thứ tự từ kiểm toán, split/leakage, baseline, smoke fallback, ablation, eval/bootstrap đến đóng gói manifest.
- `data/processed/lineage/`: `split_lineage.json`, `leakage_tests.json`.
- `outputs/`: các bảng/tệp tổng hợp (`baseline_runs.csv`, `baseline_selection.json`, `ablations.csv`, `calibration.json`, `paired_bootstrap.csv`, `alerts.csv`, `model_runs.csv`, `hgt_gru_smoke_cpu.json`, `run_manifest.json`).
- `requirements.lock.txt`: danh sách gói đã khóa của môi trường chạy.

## Dữ liệu không đưa lên Git
Dữ liệu thô OULAD, môi trường ảo (`.venv/`), thư mục trung gian/split và tệp `*.parquet` được loại trừ qua `.gitignore`.

## Trạng thái & giới hạn
- Nhánh đồ thị đầy đủ `HGTConv` chưa chạy trên môi trường hiện tại do xung đột `torch.jit.script`; `hgt_gru_smoke_cpu.json` ghi nhận smoke test fallback.
