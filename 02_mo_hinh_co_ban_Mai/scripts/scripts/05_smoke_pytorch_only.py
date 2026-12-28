import json
import time
import tracemalloc
from pathlib import Path
import torch
import torch.nn as nn

OUT_DIR = Path("outputs")
SEEDS = [11, 23, 37, 53, 71]


class TemporalGraphSmokeGRU(nn.Module):
    """Smoke test thuần PyTorch mô phỏng message passing 2 chiều + GRU theo tuần."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.proj_enr = nn.Linear(in_dim, hidden_dim)
        self.proj_ctx = nn.Linear(in_dim, hidden_dim)
        self.msg_fwd = nn.Linear(hidden_dim, hidden_dim)
        self.msg_rev = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _aggregate(msg: torch.Tensor, dst: torch.Tensor, num_dst: int, dtype: torch.dtype) -> torch.Tensor:
        out = torch.zeros((num_dst, msg.size(-1)), dtype=dtype, device=msg.device)
        if msg.numel() == 0 or dst.numel() == 0 or num_dst == 0:
            return out
        out.index_add_(0, dst, msg)
        deg = torch.bincount(dst, minlength=num_dst).clamp(min=1).unsqueeze(-1).to(dtype)
        return out / deg

    def forward_week(
        self,
        x_enr: torch.Tensor,
        x_ctx: torch.Tensor,
        edge_fwd: torch.Tensor,
        edge_rev: torch.Tensor,
    ) -> torch.Tensor:
        h_enr = self.proj_enr(x_enr)
        n_enr = h_enr.size(0)

        if x_ctx.numel() == 0 or x_ctx.size(0) == 0:
            agg = torch.zeros_like(h_enr)
        else:
            h_ctx = self.proj_ctx(x_ctx)
            n_ctx = h_ctx.size(0)

            # Cạnh xuôi: ctx -> enr
            if edge_fwd.numel() > 0:
                src_f = edge_fwd[0].clamp(0, n_ctx - 1)
                dst_f = edge_fwd[1].clamp(0, n_enr - 1)
                agg_fwd = self._aggregate(self.msg_fwd(h_ctx[src_f]), dst_f, n_enr, h_enr.dtype)
            else:
                agg_fwd = torch.zeros_like(h_enr)

            # Cạnh ngược: enr -> ctx -> tổng hợp lại về enr (kiểm tra luồng 2 chiều)
            if edge_rev.numel() > 0:
                src_r = edge_rev[0].clamp(0, n_enr - 1)
                dst_r = edge_rev[1].clamp(0, n_ctx - 1)
                ctx_from_rev = self._aggregate(self.msg_rev(h_enr[src_r]), dst_r, n_ctx, h_enr.dtype)
                # Ánh xạ ngược về enrollment theo ánh xạ chỉ số gần nhất nếu có cạnh xuôi
                if edge_fwd.numel() > 0:
                    src_f = edge_fwd[0].clamp(0, n_ctx - 1)
                    dst_f = edge_fwd[1].clamp(0, n_enr - 1)
                    agg_rev = self._aggregate(ctx_from_rev[src_f], dst_f, n_enr, h_enr.dtype)
                else:
                    agg_rev = torch.zeros_like(h_enr)
            else:
                agg_rev = torch.zeros_like(h_enr)

            agg = 0.5 * (agg_fwd + agg_rev)

        out = self.norm(h_enr + agg)
        return self.drop(torch.relu(out))

    def forward(self, weeks):
        seq = torch.stack(
            [self.forward_week(x_e, x_c, e_f, e_r) for x_e, x_c, e_f, e_r in weeks],
            dim=1,
        )
        _, h = self.gru(seq)
        return self.head(h[-1]).squeeze(-1)


def make_weeks(
    n_students: int,
    n_ctx: int,
    n_weeks: int = 4,
    feat_dim: int = 16,
    empty_edges: bool = False,
):
    weeks = []
    for _ in range(n_weeks):
        x_e = torch.randn(n_students, feat_dim)
        x_c = torch.randn(n_ctx, feat_dim) if n_ctx > 0 else torch.empty((0, feat_dim))
        if empty_edges or n_ctx == 0 or n_students == 0:
            edge_fwd = torch.empty((2, 0), dtype=torch.long)
            edge_rev = torch.empty((2, 0), dtype=torch.long)
        else:
            src = torch.arange(n_students, dtype=torch.long) % n_ctx
            dst = torch.arange(n_students, dtype=torch.long)
            edge_fwd = torch.stack([src, dst])
            edge_rev = torch.stack([dst, src])
        weeks.append((x_e, x_c, edge_fwd, edge_rev))
    return weeks


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEEDS[0])

    tracemalloc.start()
    t0 = time.perf_counter()

    model = TemporalGraphSmokeGRU(in_dim=16, hidden_dim=32, dropout=0.2)
    model.eval()

    with torch.no_grad():
        out_full = model(make_weeks(n_students=16, n_ctx=6, empty_edges=False))
        out_iso = model(make_weeks(n_students=16, n_ctx=0, empty_edges=True))
        out_ind = model(make_weeks(n_students=6, n_ctx=3, empty_edges=False))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert torch.isfinite(out_full).all(), "NaN/Inf in full graph output"
    assert torch.isfinite(out_iso).all(), "NaN/Inf in isolated node output"
    assert list(out_ind.shape) == [6], f"Unexpected inductive shape: {out_ind.shape}"

    report = {
        "mode": "pytorch_only_smoke_fallback",
        "hgt_conv_status": "skipped_due_to_torch_jit_script_conflict",
        "device": "cpu",
        "seeds_protocol": SEEDS,
        "full_shape": list(out_full.shape),
        "isolated_finite": True,
        "inductive_shape": list(out_ind.shape),
        "latency_ms": round(latency_ms, 2),
        "peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
    }
    (OUT_DIR / "hgt_gru_smoke_cpu.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("SMOKE PASS:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()