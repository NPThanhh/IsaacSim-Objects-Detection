#!/usr/bin/env python3
"""Sinh bộ hình chuẩn tỷ lệ trang A4 LaTeX lưu vào thư mục `Markdown/`.

Chạy bằng môi trường `env_rtdetr`:
    conda activate env_rtdetr
    python generate_report_figures.py
"""

from __future__ import annotations

from collections import defaultdict
import glob
from pathlib import Path
import struct
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _parse_msg(buf: bytes) -> dict[int, list]:
    pos, n = 0, len(buf)
    fields: dict[int, list] = defaultdict(list)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, pos = _read_varint(buf, pos)
            fields[fnum].append(v)
        elif wtype == 1:
            fields[fnum].append(struct.unpack_from("<d", buf, pos)[0])
            pos += 8
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            fields[fnum].append(buf[pos : pos + ln])
            pos += ln
        elif wtype == 5:
            fields[fnum].append(struct.unpack_from("<f", buf, pos)[0])
            pos += 4
        else:
            break
    return fields


def load_tfevents_scalars(pattern: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    files = sorted(glob.glob(pattern))
    if not files:
        return {}
    raw: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with open(files[-1], "rb") as f:
        data = f.read()
    pos, n = 0, len(data)
    while pos + 12 <= n:
        length = struct.unpack_from("<Q", data, pos)[0]
        pos += 12
        if pos + length + 4 > n:
            break
        ev = _parse_msg(data[pos : pos + length])
        pos += length + 4
        step = ev.get(2, [0])[0]
        for sb in ev.get(5, []):
            sm = _parse_msg(sb)
            for vb in sm.get(1, []):
                vm = _parse_msg(vb)
                if 1 in vm and 2 in vm and isinstance(vm[2][0], float):
                    tag = vm[1][0].decode("utf-8", errors="replace")
                    raw[tag].append((step, vm[2][0]))
    return {k: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for k, v in raw.items()}


def smooth_ema(y: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    if len(y) == 0:
        return y
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = (1 - alpha) * out[i - 1] + alpha * y[i]
    return out


# ==============================================================================
# HÌNH 1: SO SÁNH 3 BẢN ĐỒ NHIỆT KHÔNG GIAN (ADDITIVE vs GATED vs STAGED)
# ==============================================================================
def make_fig1_spatial_heatmaps(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), sharey=True)
    dist_xy = np.linspace(0.65, 0.0, 220)
    z_grid = np.linspace(0.02, 0.24, 180)
    D_XY, Z = np.meshgrid(dist_xy, z_grid)
    pick_z, target_z, lift_clear_z = 0.020, 0.101, 0.100

    # (a) Unconstrained Additive
    ax = axes[0]
    d_3d = np.sqrt(D_XY**2 + (Z - target_z) ** 2)
    R_add = 0.79 + 0.35 + 3.0 * (1.0 - np.tanh(3.0 * d_3d))
    hm1 = ax.pcolormesh(D_XY * 100, Z * 100, R_add, cmap="magma", shading="auto")
    fig.colorbar(hm1, ax=ax, pad=0.02, fraction=0.046)
    ax.add_patch(patches.Rectangle((0.0, 2.0), 24.0, 8.12, lw=1.8, edgecolor="white", facecolor="#334155", hatch="//", alpha=0.92, zorder=5))
    ax.plot([60, 42, 25.0], [2.3, 2.4, 2.5], color="#38bdf8", lw=2.8, ls="--", zorder=6)
    ax.scatter([60], [2.3], color="#38bdf8", s=60, edgecolors="black", zorder=7)
    ax.scatter([25.0], [2.6], color="#ef4444", marker="X", s=130, edgecolors="white", lw=1.4, zorder=8)
    ax.invert_xaxis()
    ax.text(12.0, 5.5, "Vách bàn\n8.12 cm", color="white", fontweight="bold", ha="center", va="center", fontsize=8.5, zorder=8)
    ax.annotate("Kẹt cứng ở\nMép Bàn! (0%)", xy=(25.0, 2.9), xytext=(55.0, 14.5),
                arrowprops=dict(arrowstyle="->", color="#f87171", lw=1.8),
                color="white", bbox=dict(boxstyle="round,pad=0.3", facecolor="#991b1b", edgecolor="white", alpha=0.92),
                fontsize=8.5, fontweight="bold", zorder=9)
    ax.set_title("(a) Cộng tự do (Additive)\nHút xuyên tường → Kẹt mép bàn", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cách tâm bàn đích (cm)")
    ax.set_ylabel("Độ cao Z của vật (cm)")

    # (b) Gated Cumulative
    ax = axes[1]
    h_above = np.maximum(Z - pick_z, 0.0)
    lift_p = 0.60 * np.tanh(22.0 * h_above) + 0.40 * np.clip(h_above / lift_clear_z, 0.0, 1.0)
    gate_2d = np.clip((h_above - 0.015) / 0.045, 0.0, 1.0)
    desired_z = np.where(D_XY > 0.06, target_z + lift_clear_z, target_z)
    r_trans = 1.0 - np.tanh(3.0 * np.sqrt(D_XY**2 + (Z - desired_z) ** 2))
    at_target = (D_XY < 0.035) & (np.abs(Z - target_z) < 0.016)
    R_gated = 2.20 + 1.85 * lift_p + 1.65 * gate_2d * r_trans + np.where(at_target, 1.80, 0.0)

    hm2 = ax.pcolormesh(D_XY * 100, Z * 100, R_gated, cmap="plasma", shading="auto")
    fig.colorbar(hm2, ax=ax, pad=0.02, fraction=0.046)
    ax.add_patch(patches.Rectangle((0.0, 2.0), 24.0, 8.12, lw=1.8, edgecolor="white", facecolor="#334155", hatch="//", alpha=0.92, zorder=5))
    ax.plot([60, 58, 30, 4.5, 1.5], [2.3, 18.5, 20.1, 19.5, 11.2], color="#38bdf8", lw=2.8, ls="--", zorder=6)
    ax.scatter([60], [2.3], color="#38bdf8", s=60, edgecolors="black", zorder=7)
    ax.scatter([1.5], [11.2], color="#facc15", marker="s", s=115, edgecolors="black", lw=1.5, zorder=8)
    ax.invert_xaxis()
    ax.annotate("Qua được bàn nhưng\nNgậm chặt kẹp! (0%)", xy=(2.0, 11.5), xytext=(56.0, 12.2),
                arrowprops=dict(arrowstyle="->", color="#fde047", lw=1.8),
                color="white", bbox=dict(boxstyle="round,pad=0.3", facecolor="#581c87", edgecolor="#fde047", alpha=0.94),
                fontsize=8.5, fontweight="bold", zorder=9)
    ax.set_title("(b) Khóa tương lai (Gated)\nVượt bàn → Bẫy ôm gạch ở đích", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cách tâm bàn đích (cm)")

    # (c) Monotonic Staged Override (Proposed)
    ax = axes[2]
    R_staged = 2.25 + 1.85 * lift_p + 1.65 * gate_2d * r_trans
    R_staged = np.where(at_target, 8.95, R_staged)
    hm3 = ax.pcolormesh(D_XY * 100, Z * 100, R_staged, cmap="viridis", shading="auto")
    cbar3 = fig.colorbar(hm3, ax=ax, pad=0.02, fraction=0.046)
    cbar3.set_label("Điểm thưởng", fontsize=9.5)
    ax.add_patch(patches.Rectangle((0.0, 2.0), 24.0, 8.12, lw=1.8, edgecolor="white", facecolor="#334155", hatch="//", alpha=0.92, zorder=5))
    ax.plot([60, 58, 30, 4.5, 0.5], [2.3, 18.5, 20.1, 20.0, 10.2], color="white", lw=2.8, ls="--", zorder=6)
    ax.annotate("", xy=(0.5, 19.5), xytext=(0.5, 11.2), arrowprops=dict(arrowstyle="->", color="#4ade80", lw=2.5), zorder=8)
    ax.scatter([60, 0.5], [2.3, 10.2], color=["#38bdf8", "#4ade80"], s=70, edgecolors="black", zorder=7)
    ax.invert_xaxis()
    ax.annotate("Nhả sạch (8.95đ) &\nRút thẳng lên (10đ)!\nThành công 99.2%", xy=(1.2, 10.6), xytext=(56.0, 11.2),
                arrowprops=dict(arrowstyle="->", color="#4ade80", lw=1.8),
                color="white", bbox=dict(boxstyle="round,pad=0.3", facecolor="#065f46", edgecolor="#4ade80", alpha=0.94),
                fontsize=8.5, fontweight="bold", zorder=9)
    ax.set_title("(c) Bậc thang ghi đè (Đề xuất)\nCầu vượt chữ Π → Nhả & Rút tay", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cách tâm bàn đích (cm)")

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_spatial_heatmaps_3way.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# HÌNH 2: ĐỐI CHIẾU ĐƯỜNG CONG THỜI GIAN 250 STEPS (REWARD CLIFF vs MONOTONIC)
# ==============================================================================
def make_fig2_reward_cliff_3way(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9))
    steps = np.arange(250)

    r_staged = np.zeros(250)
    r_gated_rel = np.zeros(250)
    r_gated_hold = np.zeros(250)

    for t in steps:
        if t < 55:
            d = 0.45 * (1 - t / 55.0) + 0.018 * (t / 55.0)
            v = 1.30 * (1 - np.tanh(5.0 * d)) + 0.35
            r_staged[t] = r_gated_rel[t] = r_gated_hold[t] = v
        elif t < 85:
            u = (t - 55) / 30.0
            d = 0.018 * (1 - u)
            cp = np.clip((u - 0.15) / 0.85, 0, 1)
            v = 1.30 * (1 - np.tanh(5.0 * d)) + 0.35 + 0.20 + 0.35 * cp
            r_staged[t] = r_gated_rel[t] = r_gated_hold[t] = v
        elif t < 130:
            u = (t - 85) / 45.0
            h = 0.10 * u
            lp = 0.60 * np.tanh(22.0 * h) + 0.40 * np.clip(h / 0.10, 0, 1)
            gate = np.clip((h - 0.015) / 0.045, 0, 1)
            rt = 1.0 - np.tanh(3.0 * 0.55)
            r_staged[t] = 2.25 + 1.85 * lp + 1.65 * gate * rt
            r_gated_rel[t] = r_gated_hold[t] = 2.20 + 1.85 * lp + 1.65 * gate * rt
        elif t < 180:
            u = (t - 130) / 50.0
            dw = 0.55 * (1 - u)
            lp = 0.60 * np.tanh(22.0 * 0.09) + 0.40 * 0.90
            rt = 1.0 - np.tanh(3.0 * dw)
            r_staged[t] = 2.25 + 1.85 * lp + 1.65 * rt
            r_gated_rel[t] = r_gated_hold[t] = 2.20 + 1.85 * lp + 1.65 * rt
        elif t < 196:
            u = (t - 180) / 16.0
            sp = 0.15 * (1 - u)
            rs = 1.0 - np.tanh(8.0 * sp)
            ub = 0.35 if rs > 0.70 else 0.0
            r_staged[t] = 6.10 + 1.45 * rs + ub
            r_gated_rel[t] = r_gated_hold[t] = 2.20 + 1.68 + 1.65 + 1.45 * rs + ub
        elif t < 222:
            u = (t - 196) / 26.0
            op = 0.52 + 0.48 * u
            r_staged[t] = 6.10 + 1.45 + 1.40 * (0.5 * op + 0.5)
            r_gated_hold[t] = 7.33
            r_gated_rel[t] = (1.30 + 0.35 * op) + (1.45 + 1.40 * (0.5 * op + 0.5))
        else:
            u = (t - 222) / 28.0
            r_staged[t] = 9.10 + 0.90 * u
            r_gated_hold[t] = 7.33
            d_ret = 0.02 + 0.08 * u
            r_gated_rel[t] = (1.30 * (1 - np.tanh(5.0 * d_ret)) + 0.35) + 2.85 + 0.90 * u

    # Panel (a): Gated Cumulative Reward Cliff
    ax1.axvspan(196, 250, color="#fee2e2", alpha=0.6)
    ax1.plot(steps, r_gated_hold, color="#7c3aed", lw=2.6, label="Giữ chặt kẹp tại đích (Ăn đều 7.33 đ/step)")
    ax1.plot(steps, r_gated_rel, color="#dc2626", lw=2.3, ls="--", label="Mở kẹp nhả vật (Sập mất Stage 2 & 3 → 4.18 đ!)")
    ax1.annotate("Sập hố Reward Cliff (−3.15 đ)!\n→ AI từ chối mở kẹp", xy=(197, 4.15), xytext=(105, 1.35),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.7),
                 color="#991b1b", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Khi vẫn cộng pha cũ (Gated Cumulative)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Bước thời gian trong chu kỳ (Step @ 50Hz)")
    ax1.set_ylabel("Điểm thưởng (Reward)")
    ax1.set_xlim(0, 250)
    ax1.set_ylim(0, 10.8)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.6, framealpha=0.94)

    # Panel (b): Proposed Monotonic Staged Override
    zones = [
        (0, 85, "#e0f2fe", "Stage 1\n[0→2.20]"),
        (85, 130, "#dcfce7", "Stage 2\n[2.25→4.1]"),
        (130, 180, "#fef9c3", "Stage 3\n[4.1→5.75]"),
        (180, 222, "#ffedd5", "Stage 4\n[6.1→8.95]"),
        (222, 250, "#ede9fe", "Stage 5\n[9.1→10]"),
    ]
    for x0, x1, c, lb in zones:
        ax2.axvspan(x0, x1, color=c, alpha=0.65)
        ax2.text((x0 + x1) / 2, 10.05, lb, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.plot(steps, r_staged, color="#1d4ed8", lw=2.8, label="Bậc thang Ghi đè (Bảo lưu hằng số pha cũ)")
    for y_floor, x_pos, txt in [(2.25, 85, "C₁=2.25"), (6.10, 180, "C₃=6.10"), (9.10, 222, "C₄=9.10")]:
        ax2.scatter([x_pos], [y_floor], color="#1d4ed8", s=45, zorder=6)
        ax2.annotate(txt, xy=(x_pos, y_floor), xytext=(x_pos - 30, y_floor + 0.65),
                     arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2),
                     fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax2.set_title("(b) Khi bảo lưu hằng số pha cũ (Staged Override — Đề xuất)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Bước thời gian trong chu kỳ (Step @ 50Hz)")
    ax2.set_xlim(0, 250)
    ax2.set_ylim(0, 11.2)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_reward_cliff_3way.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# HÌNH 3: KẾT QUẢ THỰC NGHIỆM TENSORBOARD ĐỐI ĐẦU CẢ 3 PHƯƠNG PHÁP
# ==============================================================================
def make_fig3_ablation_curves(root: Path, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9))

    add_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_additive_baseline/*/events.out.tfevents.*"))
    gat_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_gated_additive/*/events.out.tfevents.*"))
    stg_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_rotate_release/*/events.out.tfevents.*"))

    # Panel (a): True End-to-End Task Completion Rate (forward_success_ema)
    if stg_sc and gat_sc and add_sc:
        s_it, s_v = stg_sc["Metrics/forward_success_ema"]
        g_it, g_v = gat_sc["Metrics/forward_success_ema"]
        a_it, a_v = add_sc["Metrics/forward_success_ema"]

        ax1.plot(s_it, s_v * 100, color="#1d4ed8", lw=2.8, label="3. Bậc thang ghi đè (Đề xuất) → 99.2%")
        ax1.plot(g_it, g_v * 100, color="#7c3aed", lw=2.6, ls="--", label="2. Cộng có khóa tương lai (Gated) → 0.0%")
        ax1.plot(a_it, a_v * 100, color="#dc2626", lw=2.4, ls=":", label="1. Cộng tích lũy tự do (Additive) → 0.0%")

        ax1.annotate("Hội tụ ổn định ~99.2%\nchỉ sau ~480 vòng lặp!", xy=(520, 98.0), xytext=(780, 74.0),
                     arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.7),
                     color="#1e3a8a", fontsize=9.0, fontweight="bold")
        ax1.set_xlim(0, 2000)

        # Panel (b): Forward Lifted Fraction (explaining WHY each baseline failed!)
        _, s_l = stg_sc["Metrics/fwd_lifted_frac"]
        _, g_l = gat_sc["Metrics/fwd_lifted_frac"]
        _, a_l = add_sc["Metrics/fwd_lifted_frac"]

        ax2.plot(g_it, smooth_ema(g_l * 100), color="#7c3aed", lw=2.8, label="2. Gated: Cầm gạch suốt 80% ván (Không chịu nhả!)")
        ax2.plot(s_it, smooth_ema(s_l * 100), color="#1d4ed8", lw=2.6, label="3. Đề xuất: Giữ ~14% đầu ván → Đặt & nhả gọn!")
        ax2.plot(a_it, smooth_ema(a_l * 100), color="#dc2626", lw=2.5, ls=":", label="1. Additive: 0.0% nhấc gạch (Chỉ rê dưới thấp!)")

        ax2.annotate("Gắp rất nhanh rồi hạ nhả ngay\n→ Thời gian bận giữ kẹp giảm về 14%",
                     xy=(600, 17.5), xytext=(680, 42.0),
                     arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.6),
                     color="#1e3a8a", fontsize=8.8, fontweight="bold")
        ax2.set_xlim(0, 2000)

    ax1.set_title("(a) Tỷ lệ hoàn thành trọn chu trình (Forward Success Rate)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax1.set_ylabel("Tỷ lệ hoàn thành (%)")
    ax1.set_ylim(-4, 106)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="center right", fontsize=8.7, framealpha=0.94)

    ax2.set_title("(b) Tỷ lệ thời gian nhấc giữ vật trên không (fwd_lifted_frac)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax2.set_ylabel("Tỷ lệ thời gian trong 1 chu kỳ (%)")
    ax2.set_ylim(-4, 100)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_ablation_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# HÌNH 4: CƠ CHẾ CỔNG KHÓA ĐỘ CAO & MỞ RỘNG BĂNG CHUYỀN ĐỘNG (LEAD + VEL MATCH)
# ==============================================================================
def make_fig4_mechanics_and_dynamic(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.7))

    # Panel (a): Dual Lift + Transport Gate
    h_m = np.linspace(0, 0.12, 300)
    h_cm = h_m * 100
    c_tanh = 0.60 * np.tanh(22.0 * h_m)
    c_lin = 0.40 * np.clip(h_m / 0.10, 0, 1)
    c_tot = c_tanh + c_lin
    c_gate = np.clip((h_m - 0.015) / 0.045, 0, 1)

    ax1.axvspan(0, 1.5, color="#fee2e2", alpha=0.55)
    ax1.plot(h_cm, c_tot, lw=2.8, color="#1d4ed8", label="Tổng lift_progress (Stage 2)")
    ax1.plot(h_cm, c_tanh, lw=1.8, ls="--", color="#f59e0b", label="0.60·tanh(22h) (Bứt dốc 0→3cm)")
    ax1.plot(h_cm, c_lin, lw=1.8, ls="--", color="#10b981", label="0.40·clamp(h/10cm) (Kéo đều tới 10cm)")
    ax1.plot(h_cm, c_gate, lw=2.3, ls="-.", color="#dc2626", label="transport_gate (Khóa ngang dưới 1.5cm)")
    ax1.text(0.75, 0.55, "Khóa\nngang", ha="center", color="#991b1b", fontsize=8.5, fontweight="bold")
    ax1.set_title("(a) Hàm nhấc kép & Cổng khóa chống kéo lê (Stage 2–3)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Độ cao nhấc khỏi mặt băng tải h (cm)")
    ax1.set_ylabel("Hệ số chuẩn hóa [0 → 1]")
    ax1.set_xlim(0, 12)
    ax1.set_ylim(-0.03, 1.08)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.4, framealpha=0.94)

    # Panel (b): Dynamic Conveyor Velocity Matching & Static Braking
    dv = np.linspace(0, 0.40, 300)
    dv_cms = dv * 100
    r_vel = np.exp(-5.0 * dv)
    r_stat = 1.0 - np.tanh(8.0 * dv)
    s_lock = (np.arctanh(0.30) / 8.0) * 100

    ax2.plot(dv_cms, r_vel, lw=2.8, color="#9333ea", label="Stage 1b Động: r_vel_match = exp(−5·‖v_tcp − v_cube‖)")
    ax2.plot(dv_cms, r_stat, lw=2.5, color="#ea580c", ls="--", label="Stage 4 Đích: r_static = 1 − tanh(8·speed)")
    ax2.axvline(s_lock, color="#ea580c", ls=":", lw=1.5)
    ax2.axhline(0.70, color="#ea580c", ls=":", lw=1.3)
    ax2.scatter([s_lock], [0.70], color="#ea580c", s=55, zorder=5)
    ax2.annotate(f"Ngưỡng mở khóa nhả kẹp\n(speed < {s_lock:.1f} cm/s)", xy=(s_lock, 0.70), xytext=(11.5, 0.76),
                 arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.5),
                 color="#c2410c", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Khớp vận tốc băng chuyền động & Phanh tĩnh tại đích", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Độ lệch vận tốc Δv hoặc Tốc độ vật tại đích (cm/s)")
    ax2.set_ylabel("Giá trị chuẩn hóa [0 → 1]")
    ax2.set_xlim(0, 40)
    ax2.set_ylim(-0.03, 1.08)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_mechanics_and_dynamic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_dynamic_eval(root: Path, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    dyn_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_dynamic_conveyor_pnp/*/events.out.tfevents.*"))

    if dyn_sc:
        it_s, succ = dyn_sc["Metrics/forward_success_ema"]
        _, miss = dyn_sc["Episode_Termination/cube_missed"]
        _, curr = dyn_sc["Curriculum/reverse_curriculum"]

        ax1.plot(it_s, succ * 100, color="#1d4ed8", lw=2.6, label="Tỷ lệ hoàn thành Forward (EMA → 97.2%, đỉnh 99.8%)")
        ax1.plot(it_s, smooth_ema(miss * 100, 0.06), color="#dc2626", lw=2.2, ls="--", label="Tỷ lệ để lọt vật qua vùng gắp (cube_missed → 1.2%)")
        ax1.plot(it_s, curr * 100, color="#16a34a", lw=2.0, ls=":", label="Tỷ lệ mồi Reverse Curriculum (15% → tự tắt về 0%)")
        ax1.set_xlim(0, int(it_s[-1]))

    ax1.set_title("(a) Quá trình huấn luyện Băng chuyền động (2500 vòng lặp)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax1.set_ylabel("Tỷ lệ phần trăm (%)")
    ax1.set_ylim(-3, 106)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="center right", fontsize=8.4, framealpha=0.94)

    categories = [
        "Tổng thể\n(100 mẫu)",
        "Dải Chậm\n0.06–0.11 m/s\n(42 mẫu)",
        "Dải Vừa\n0.11–0.16 m/s\n(35 mẫu)",
        "Dải Nhanh\n0.16–0.20 m/s\n(23 mẫu)",
    ]
    grasp_rates = [100.0, 100.0, 100.0, 100.0]
    full_rates = [99.0, 97.6, 100.0, 100.0]

    x = np.arange(len(categories))
    w = 0.34
    b1 = ax2.bar(x - w / 2, grasp_rates, width=w, color="#38bdf8", edgecolor="#0284c7", label="Chạm & Bóp kẹp dính vật (%)")
    b2 = ax2.bar(x + w / 2, full_rates, width=w, color="#1d4ed8", edgecolor="#1e3a8a", label="Hoàn tất Gắp–Xoay–Nhả–Rút tay (%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax2.set_title("(b) Kiểm định độc lập 100 lần thử (0% Rơi, 0% Lọt)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8.8)
    ax2.set_ylabel("Tỷ lệ thành công (%)")
    ax2.set_ylim(0, 114)
    ax2.grid(True, axis="y", ls=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_dynamic_conveyor_eval.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "Markdown"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 10

    make_fig1_spatial_heatmaps(out_dir)
    make_fig2_reward_cliff_3way(out_dir)
    make_fig3_ablation_curves(root, out_dir)
    make_fig4_mechanics_and_dynamic(out_dir)
    make_fig5_dynamic_eval(root, out_dir)
    print(f"[OK] Đã sinh đủ 5 bộ hình báo cáo A4 tại: {out_dir}")


if __name__ == "__main__":
    main()
