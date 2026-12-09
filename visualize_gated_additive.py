#!/usr/bin/env python3
"""Trực quan hóa 4 Hình Giải Phẫu Bài Toán Gated Additive (Khóa pha tương lai = 0, giữ cộng pha cũ).

Đọc trực tiếp dữ liệu log thật từ `PickAndPlaceRL/logs/rsl_rl/franka_pnp_gated_additive`
đối chiếu với `franka_pnp_rotate_release` (Staged):

    conda activate env_rtdetr
    python visualize_gated_additive.py

Xuất ảnh độ phân giải cao (300 DPI) tại:
    Markdown/gated_additive_collapse_overview.png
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
    return {
        k: (np.array([p[0] for p in v]), np.array([p[1] for p in v]))
        for k, v in raw.items()
    }


def smooth_ema(y: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    if len(y) == 0:
        return y
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = (1 - alpha) * out[i - 1] + alpha * y[i]
    return out


def simulate_gated_trajectory(num_steps: int = 250):
    """So sánh 2 lựa chọn tại đích của Gated Additive: Ngậm chặt gạch vs. Mở kẹp nhả gạch."""
    steps = np.arange(num_steps)
    r_hold_forever = np.zeros(num_steps)   # Lựa chọn PPO học được: Ôm chặt gạch đến hết 250 steps!
    r_try_release = np.zeros(num_steps)    # Nếu thử mở kẹp ở Step 195: Sập mất Stage 2 + Stage 3!

    for t in steps:
        if t < 55:
            # Stage 1a: Tiếp cận + mở ngón (Stage 2..5 = 0)
            u = t / 55.0
            d = 0.45 * (1 - u) + 0.018 * u
            val = 1.30 * (1.0 - np.tanh(5.0 * d)) + 0.35
            r_hold_forever[t] = val
            r_try_release[t] = val
        elif t < 85:
            # Stage 1b: Bóp ngón trong in_jaw_box (Stage 2..5 = 0)
            u = (t - 55) / 30.0
            d = 0.018 * (1 - u)
            close_p = np.clip((u - 0.15) / 0.85, 0.0, 1.0)
            val = 1.30 * (1.0 - np.tanh(5.0 * d)) + 0.35 + 0.20 + 0.35 * close_p
            r_hold_forever[t] = val
            r_try_release[t] = val
        elif t < 130:
            # Stage 2 bật lên (+ Stage 1 vẫn giữ 2.20!)
            u = (t - 85) / 45.0
            h = 0.10 * u
            lift_p = 0.60 * np.tanh(22.0 * h) + 0.40 * np.clip(h / 0.10, 0.0, 1.0)
            gate = np.clip((h - 0.015) / 0.045, 0.0, 1.0)
            r_trans = 1.0 - np.tanh(3.0 * 0.55)
            val = 2.20 + 1.85 * lift_p + 1.65 * gate * r_trans
            r_hold_forever[t] = val
            r_try_release[t] = val
        elif t < 180:
            # Stage 3 bật lên: Xoay 90° qua cầu vượt chữ Π đáp vào Ô Đích
            u = (t - 130) / 50.0
            d_way = 0.55 * (1 - u)
            h = 0.10 if u < 0.7 else (0.10 * (1 - (u - 0.7) / 0.3) + 0.081 * ((u - 0.7) / 0.3))
            lift_p = 0.60 * np.tanh(22.0 * h) + 0.40 * np.clip(h / 0.10, 0.0, 1.0)
            val = 2.20 + 1.85 * lift_p + 1.65 * (1.0 - np.tanh(3.0 * d_way))
            r_hold_forever[t] = val
            r_try_release[t] = val
        elif t < 196:
            # Vào Ô Đích (Stage 4 bật lên), giảm tốc về đứng im nhưng VẪN NGẬM KẸP (is_grasped = True)
            u = (t - 180) / 16.0
            speed = 0.15 * (1 - u)
            r_static = 1.0 - np.tanh(8.0 * speed)
            ungrasp_bonus = (1.40 * 0.25) if r_static > 0.70 else 0.0
            # Stage 1 (2.20) + Stage 2 (1.68) + Stage 3 (1.65) + Stage 4 (1.45*r_static + 0.35) => ~7.33!
            val = 2.20 + 1.68 + 1.65 + 1.45 * r_static + ungrasp_bonus
            r_hold_forever[t] = val
            r_try_release[t] = val
        else:
            # Nhánh 1 (PPO chọn): Cứ ngậm chặt gạch ở Ô Đích hưởng trọn 7.33 đ/step!
            r_hold_forever[t] = 2.20 + 1.68 + 1.65 + 1.45 + 0.35  # = 7.33

            # Nhánh 2 (Nếu bấm mở kẹp nhả gạch & rút tay): Stage 2 & Stage 3 tự tắt về 0!
            if t < 222:
                u = (t - 196) / 26.0
                open_ratio = 0.52 + 0.48 * u
                r_stage1 = 1.30 + 0.35 * open_ratio
                r_stage4 = 1.45 + 1.40 * (0.5 * open_ratio + 0.5)
                r_try_release[t] = r_stage1 + 0.0 + 0.0 + r_stage4
            else:
                u = (t - 222) / 28.0
                d_ret = 0.02 + 0.08 * u
                r_stage1 = 1.30 * (1.0 - np.tanh(5.0 * d_ret)) + 0.35
                r_stage4 = 1.45 + 1.40
                r_stage5 = 0.90 * u
                r_try_release[t] = r_stage1 + 0.0 + 0.0 + r_stage4 + r_stage5

    return steps, r_hold_forever, r_try_release


def main() -> None:
    root = Path(__file__).resolve().parent
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))
    fig.suptitle(
        "Giải Phẫu Thực Nghiệm 2 — Gated Additive (Tắt Pha Chưa Tới = 0, Giữ Cộng Pha Cũ)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --------------------------------------------------------------------------
    # Ô 1: CỨU ĐƯỢC PHA GẮP & NHẤC, NHƯNG SẬP HỐ KHI NHẢ KẸP Ở ĐÍCH (250 STEPS)
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    steps, r_hold, r_rel = simulate_gated_trajectory()

    zones = [
        (0, 55, "#e0f2fe", "1a: Tiếp cận"),
        (55, 85, "#bae6fd", "1b: Bóp kẹp"),
        (85, 130, "#dcfce7", "2: Nhấc lên\n(Giải cứu!)"),
        (130, 180, "#fef9c3", "3: Cầu vượt\n(Qua bàn!)"),
        (180, 250, "#fee2e2", "4–5: Tại Ô Đích\n(Kẹt ngậm gạch!)"),
    ]
    for x0, x1, color, label in zones:
        ax1.axvspan(x0, x1, color=color, alpha=0.65)
        ax1.text((x0 + x1) / 2, 7.65, label, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.plot(
        steps,
        r_hold,
        color="#7c3aed",
        lw=2.8,
        label="PPO chọn: Gắp & đưa tới đích rồi NGẬM CHẶT KẸP (Ăn 7.33 đ/step!)",
    )
    ax1.plot(
        steps,
        r_rel,
        color="#dc2626",
        lw=2.3,
        ls="--",
        label="Nếu mở kẹp nhả gạch: Stage 2 & Stage 3 tắt về 0 → Sập còn 4.18 đ!",
    )

    ax1.annotate(
        "Mở kẹp làm is_grasped = False\n→ Mất sạch điểm Nhấc + Vận chuyển!\n(Rơi thẳng từ 7.33 xuống 4.18 đ)",
        xy=(197, 4.22),
        xytext=(92, 1.55),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
        color="#b91c1c",
        fontsize=8.2,
        fontweight="bold",
    )
    ax1.set_title("1. Đồ thị 250 steps: Gắp & vượt bàn tốt, nhưng sập Reward Cliff lúc nhả!", pad=10, fontsize=10.7, fontweight="bold")
    ax1.set_xlabel("Bước thời gian (Step @ 50Hz)")
    ax1.set_ylabel("Tổng điểm tích lũy (R_gated)")
    ax1.set_xlim(0, 250)
    ax1.set_ylim(0, 8.65)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=7.9, framealpha=0.94)

    # --------------------------------------------------------------------------
    # Ô 2: DỮ LIỆU LOG THẬT (2000 VÒNG): NHẤC ĐẠT 80% NHƯNG THÀNH CÔNG = 0%!
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    staged_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_rotate_release/*/events.out.tfevents.*"))
    gated_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_gated_additive/*/events.out.tfevents.*"))

    if "Metrics/fwd_lifted_frac" in gated_sc and "Metrics/forward_success_ema" in staged_sc:
        g_it, g_lift = gated_sc["Metrics/fwd_lifted_frac"]
        _, g_succ = gated_sc["Metrics/forward_success_ema"]
        s_it, s_succ = staged_sc["Metrics/forward_success_ema"]
        _, s_lift = staged_sc["Metrics/fwd_lifted_frac"]

        ax2.plot(g_it, smooth_ema(g_lift * 100, 0.08), color="#7c3aed", lw=2.8, label="GATED: Tỷ lệ nhấc giữ gạch (fwd_lifted_frac → 80% suốt ván!)")
        ax2.plot(s_it, smooth_ema(s_lift * 100, 0.08), color="#f59e0b", lw=1.9, ls="--", label="STAGED: Chỉ giữ gạch ~15% đầu ván rồi đặt xuống nhả ngay!")
        ax2.plot(s_it, s_succ * 100, color="#1d4ed8", lw=2.6, label="STAGED: Tỷ lệ hoàn thành thật → 99.2%")
        ax2.plot(g_it, g_succ * 100, color="#dc2626", lw=3.0, label="GATED: Tỷ lệ hoàn thành thật = 0.00% (Ôm gạch không nhả!)")

        ax2.set_xlim(0, max(int(g_it[-1]), int(s_it[-1])))
        ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.46), fontsize=7.9, framealpha=0.95)

    ax2.annotate(
        "Cầm gạch lơ lửng suốt 80% thời gian ván!\n(Không còn kẹt mép bàn, nhưng cấm chịu nhả)",
        xy=(1450, 78.5),
        xytext=(680, 86.5),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.6),
        color="#5b21b6",
        fontsize=8.2,
        fontweight="bold",
    )
    ax2.set_title("2. Log Train thực tế (2000 vòng): Gắp nhấc đạt 80% nhưng Nhả sạch = 0%!", fontsize=10.7, fontweight="bold")
    ax2.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax2.set_ylabel("Tỷ lệ phần trăm (%)")
    ax2.set_ylim(-3, 106)
    ax2.grid(True, ls=":", alpha=0.6)

    # --------------------------------------------------------------------------
    # Ô 3: DIỄN BIẾN 5 STAGE TRONG LOG THẬT CỦA GATED ADDITIVE (0 -> 2000 VÒNG)
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    if "GatedStages/stage1_reach_grip" in gated_sc:
        it_g, st1 = gated_sc["GatedStages/stage1_reach_grip"]
        _, st2 = gated_sc["GatedStages/stage2_lift"]
        _, st3 = gated_sc["GatedStages/stage3_transport"]
        _, st4 = gated_sc["GatedStages/stage4_release"]
        _, st5 = gated_sc["GatedStages/stage5_retract"]

        ax3.plot(it_g, smooth_ema(st1, 0.08), color="#2563eb", lw=2.3, label="Stage 1 (Reach & Grip): Lên 1.80 / 2.20 đ")
        ax3.plot(it_g, smooth_ema(st2, 0.08), color="#16a34a", lw=2.3, label="Stage 2 (Steep Lift): Vọt lên 1.25 đ ngay vòng 250!")
        ax3.plot(it_g, smooth_ema(st3, 0.08), color="#d97706", lw=2.5, label="Stage 3 (90° Transport): Vọt lên 0.78 đ (Đưa sang bàn!)")
        ax3.plot(it_g, smooth_ema(st4, 0.08), color="#dc2626", lw=2.0, ls="--", label="Stage 4 (Release): Chết cứng ~0.40 đ (Chỉ ăn 15% ván mồi)")
        ax3.plot(it_g, smooth_ema(st5, 0.08), color="#9333ea", lw=2.0, ls=":", label="Stage 5 (Retract): Chết cứng ~0.13 đ (Không rút tay)")

        ax3.annotate(
            "Từ vòng 950 → 1600:\nHọc xoay 90° đưa gạch sang phía trên đích!",
            xy=(1500, 0.75),
            xytext=(620, 0.88),
            arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.5),
            color="#92400e",
            fontsize=8.1,
            fontweight="bold",
        )
        ax3.set_xlim(0, int(it_g[-1]))

    ax3.set_title("3. Bóc tách 5 hàm con trong Log thật: Học tới hết Stage 3 rồi đứng hình!", fontsize=10.7, fontweight="bold")
    ax3.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax3.set_ylabel("Điểm trung bình từng Stage (GatedStages/*)")
    ax3.set_ylim(-0.05, 2.42)
    ax3.grid(True, ls=":", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    # --------------------------------------------------------------------------
    # Ô 4: BẢN ĐỒ NHIỆT GATED ADDITIVE -> VƯỢT QUA MÉP BÀN NHƯNG KHÓA CHẶT TRÊN ĐÍCH!
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    dist_xy = np.linspace(0.65, 0.0, 240)
    z_grid = np.linspace(0.02, 0.24, 200)
    D_XY, Z = np.meshgrid(dist_xy, z_grid)

    pick_z, target_z, lift_clear_z = 0.020, 0.101, 0.100
    h_above = np.maximum(Z - pick_z, 0.0)
    lift_p = 0.60 * np.tanh(22.0 * h_above) + 0.40 * np.clip(h_above / lift_clear_z, 0.0, 1.0)
    gate_2d = np.clip((h_above - 0.015) / 0.045, 0.0, 1.0)
    desired_z = np.where(D_XY > 0.06, target_z + lift_clear_z, target_z)
    d_way = np.sqrt(D_XY**2 + (Z - desired_z) ** 2)
    r_trans_2d = 1.0 - np.tanh(3.0 * d_way)

    # Điểm khi ĐANG NGẬM CHẶT GẠCH (is_grasped = True)
    at_target_mask = (D_XY < 0.035) & (np.abs(Z - target_z) < 0.016)
    R_gated_hold = 2.20 + 1.85 * lift_p + 1.65 * gate_2d * r_trans_2d + np.where(at_target_mask, 1.80, 0.0)

    hm = ax4.pcolormesh(D_XY * 100, Z * 100, R_gated_hold, cmap="plasma", shading="auto")
    cbar = fig.colorbar(hm, ax=ax4, pad=0.02)
    cbar.set_label("Điểm Gated khi đang giữ kẹp (is_grasped=True)", fontsize=9)

    table_block = patches.Rectangle(
        (0.0, 2.0),
        24.0,
        8.12,
        linewidth=2.0,
        edgecolor="white",
        facecolor="#334155",
        hatch="//",
        alpha=0.90,
        zorder=5,
    )
    ax4.add_patch(table_block)

    # Quỹ đạo thực tế của Gated Additive: Nhấc bổng vượt vách bàn -> Sang trên/sát đích -> Khóa kẹp!
    path_d = [60, 58, 30, 4.5, 1.5]
    path_z = [2.3, 18.5, 20.1, 19.5, 11.2]
    ax4.plot(path_d, path_z, color="#38bdf8", lw=3.0, ls="--", zorder=6, label="Quỹ đạo thực tế: Gắp & bay vượt vách bàn sang Đích!")
    ax4.scatter([60], [2.3], color="#38bdf8", s=75, edgecolors="black", zorder=7)
    ax4.scatter([1.5], [11.2], color="#facc15", marker="s", s=135, edgecolors="black", lw=1.6, zorder=8)

    ax4.invert_xaxis()
    ax4.text(59.0, 3.6, "Điểm Gắp", color="white", fontweight="bold", ha="left", fontsize=8.5, zorder=8)
    ax4.text(12.0, 5.5, "KHỐI BÀN ĐÍCH\n(Đã vượt qua!)", color="white", fontweight="bold", ha="center", va="center", fontsize=8.5, zorder=8)
    ax4.annotate(
        "BẪY NGẬM CHẶT GẠCH Ở ĐÍCH!\nGiữ kẹp = 7.33 đ  >>  Mở kẹp = 4.18 đ\n→ Ôm khư khư viên gạch tới hết giờ!",
        xy=(2.0, 11.4),
        xytext=(48.0, 13.0),
        arrowprops=dict(arrowstyle="->", color="#fde047", lw=2.0),
        color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#581c87", edgecolor="#fde047", alpha=0.94),
        fontsize=8.2,
        fontweight="bold",
        zorder=9,
    )
    ax4.legend(loc="upper left", fontsize=8.0, framealpha=0.90)
    ax4.set_title("4. Bản đồ nhiệt Gated: Thoát kẹt Mép Bàn, nhưng rơi vào Bẫy Ôm Gạch ở Đích!", fontsize=10.7, fontweight="bold")
    ax4.set_xlabel("Khoảng cách ngang từ vật tới tâm bàn đích (cm)")
    ax4.set_ylabel("Độ cao Z của viên gạch (cm)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = root / "Markdown" / "gated_additive_collapse_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Đã xuất ảnh 4 biểu đồ Gated Additive tại: {out_path}")

    if "agg" not in plt.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()
