#!/usr/bin/env python3
"""Trực quan hóa 4 Hình Giải Phẫu Sự Sụp Đổ Của Hàm Thưởng Cộng Tích Lũy (Additive vs. Staged).

Chạy độc lập bằng `env_rtdetr` (chỉ cần `numpy` + `matplotlib`, tự đọc trực tiếp file log
`events.out.tfevents` thật trong `PickAndPlaceRL/logs/rsl_rl/`):

    conda activate env_rtdetr
    python visualize_additive_collapse.py

Xuất ảnh độ phân giải cao (300 DPI) tại:
    Markdown/additive_reward_collapse_overview.png
"""

from __future__ import annotations

from collections import defaultdict
import glob
from pathlib import Path
import struct
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# 1. BỘ ĐỌC TRỰC TIẾP TFEVENTS (KHÔNG CẦN CÀI TENSORBOARD / TENSORFLOW)
# ==============================================================================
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


def smooth_ema(y: np.ndarray, alpha: float = 0.12) -> np.ndarray:
    if len(y) == 0:
        return y
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = (1 - alpha) * out[i - 1] + alpha * y[i]
    return out


# ==============================================================================
# 2. MÔ PHỎNG TOÁN HỌC 2 KỊCH BẢN TRÊN HÀM THƯỞNG CỘNG TÍCH LŨY (250 STEPS)
# ==============================================================================
def simulate_additive_profiles(num_steps: int = 250):
    steps = np.arange(num_steps)
    # Kịch bản A (Lý thuyết nếu cố gắp đặt chuẩn): Bị sập Reward Cliff khi nhả kẹp & rút tay!
    r_ideal_attempt = np.zeros(num_steps)
    # Kịch bản B (Thực tế PPO học được trong 3D): Mở kẹp chụp lồng, rê gạch tới kẹt ở mép bàn!
    r_caging_trap = np.zeros(num_steps)

    for t in steps:
        # --- Kịch bản A: Giả sử robot gắp thật, nhấc qua bàn, đặt xuống rồi mở kẹp & rút tay ---
        if t < 55:
            d = 0.45 * (1 - t / 55.0) + 0.02 * (t / 55.0)
            d_targ = 0.65
            r_ideal_attempt[t] = (1.0 - np.tanh(5.0 * d)) + (0.35 if d > 0.025 else 0.0) + 3.0 * (1.0 - np.tanh(3.0 * d_targ))
        elif t < 85:
            # Khép ngón -> mất điểm open_before_grasp trước khi được tính is_grasped!
            u = (t - 55) / 30.0
            d = 0.02 * (1 - u)
            grasped = 1.0 if u > 0.65 else 0.0
            r_ideal_attempt[t] = (1.0 - np.tanh(5.0 * d)) + 1.5 * grasped + 3.0 * (1.0 - np.tanh(3.0 * 0.65))
        elif t < 176:
            # Nhấc và mang sang tâm đích (is_grasped = True)
            u = (t - 85) / 91.0
            h = 0.10 * np.sin(0.5 * np.pi * min(u * 2.0, 1.0)) if u < 0.7 else 0.081
            d_targ = 0.65 * (1 - u)
            r_ideal_attempt[t] = 1.0 + 1.5 + 1.5 * np.clip(h / 0.10, 0, 1) + 3.0 * (1.0 - np.tanh(3.0 * d_targ))
        elif t < 200:
            # Giữ chặt kẹp tại tâm đích: đạt đỉnh 6.72 điểm/step!
            r_ideal_attempt[t] = 1.0 + 1.5 + 1.5 * 0.81 + 3.0 * 1.0  # = 6.715
        elif t < 225:
            # Bấm mở kẹp nhả vật -> Mất trắng grasp (-1.50) + lift (-1.22) = Sập Reward Cliff!
            u = (t - 200) / 25.0
            open_ratio = 0.52 + 0.48 * u
            r_ideal_attempt[t] = 1.0 + 0.0 + 0.0 + 3.0 * 1.0 + 2.0 * open_ratio
        else:
            # Rút đầu kẹp lên cao +10 cm -> Lại bị phạt tụt điểm reaching_cube!
            u = (t - 225) / 25.0
            d_retract = 0.10 * u
            r_ideal_attempt[t] = (1.0 - np.tanh(5.0 * d_retract)) + 3.0 + 2.0

        # --- Kịch bản B (Thực tế trong 3D): Mở kẹp chụp lồng, lôi gạch tới sát mép bàn rồi ghì luôn ---
        if t < 45:
            u = t / 45.0
            d = 0.45 * (1 - u) + 0.028 * u
            d_targ = 0.65
            r_caging_trap[t] = (1.0 - np.tanh(5.0 * d)) + 0.35 + 3.0 * (1.0 - np.tanh(3.0 * d_targ))
        elif t < 110:
            # Rê trượt gạch dọc mặt băng tải từ cách đích 65cm về sát mép bàn (~26cm)
            u = (t - 45) / 65.0
            d_targ = 0.65 * (1 - u) + 0.26 * u
            r_caging_trap[t] = (1.0 - np.tanh(5.0 * 0.028)) + 0.35 + 3.0 * (1.0 - np.tanh(3.0 * d_targ))
        else:
            # Đứng ghì gạch ở sát vách mép bàn tới hết 250 steps ăn điểm an toàn!
            r_caging_trap[t] = (1.0 - np.tanh(5.0 * 0.028)) + 0.35 + 3.0 * (1.0 - np.tanh(3.0 * 0.26))

    return steps, r_ideal_attempt, r_caging_trap


def main() -> None:
    root = Path(__file__).resolve().parent
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))
    fig.suptitle(
        "Giải Phẫu Sự Sụp Đổ Của Hàm Thưởng Cộng Tích Lũy (Additive Baseline vs. Staged Override)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --------------------------------------------------------------------------
    # Ô 1: BẪY REWARD CLIFF & HÀNH VI CHỤP LỒNG RÊ TỚI MÉP BÀN (250 STEPS)
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    steps, r_ideal, r_cage = simulate_additive_profiles()

    zones = [
        (0, 55, "#f1f5f9", "Tiếp cận"),
        (55, 85, "#fee2e2", "Khép kẹp\n(Hụt đ)"),
        (85, 176, "#fef9c3", "Mang tới đích"),
        (176, 200, "#dcfce7", "Ôm chặt\n(6.72đ)"),
        (200, 225, "#ffedd5", "Mở kẹp\n(Sập!)"),
        (225, 250, "#fae8ff", "Rút tay\n(Tụt!)"),
    ]
    for x0, x1, color, label in zones:
        ax1.axvspan(x0, x1, color=color, alpha=0.7)
        ax1.text((x0 + x1) / 2, 7.25, label, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.plot(
        steps,
        r_ideal,
        color="#dc2626",
        lw=2.5,
        ls="--",
        label="Giả sử làm đúng chu trình (Bị phạt 3 lần khi khép, nhả & rút tay!)",
    )
    ax1.plot(
        steps,
        r_cage,
        color="#d97706",
        lw=2.8,
        label="Thực tế PPO chọn: Há kẹp 'chụp lồng' rê gạch kẹt ở mép bàn (~2.3 đ/step)",
    )

    ax1.annotate(
        "1. Bấm mở kẹp → Mất trắng grasp + lift\n(Tụt gắt từ 6.72 xuống 5.04!)",
        xy=(201, 5.04),
        xytext=(105, 3.05),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
        color="#b91c1c",
        fontsize=8.2,
        fontweight="bold",
    )
    ax1.annotate(
        "2. Rút tay lên → Mất tiếp reaching_cube!",
        xy=(246, 5.55),
        xytext=(88, 6.25),
        arrowprops=dict(arrowstyle="->", color="#9333ea", lw=1.4),
        color="#7e22ce",
        fontsize=8.2,
        fontweight="bold",
    )
    ax1.set_title("1. Mâu thuẫn nội tại khi cộng dồn 6 hàm thưởng theo thời gian", pad=10, fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Bước thời gian (Step @ 50Hz)")
    ax1.set_ylabel("Tổng điểm bước (R_additive)")
    ax1.set_xlim(0, 250)
    ax1.set_ylim(0, 8.15)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    # --------------------------------------------------------------------------
    # Ô 2: ĐỐI ĐẦU SỐ LIỆU LOG THỰC TẾ (STAGED vs ADDITIVE TRÊN TENSORBOARD)
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    staged_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_rotate_release/*/events.out.tfevents.*"))
    add_sc = load_tfevents_scalars(str(root / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_additive_baseline/*/events.out.tfevents.*"))

    if "Metrics/forward_success_ema" in staged_sc and "Metrics/forward_success_ema" in add_sc:
        s_it, s_succ = staged_sc["Metrics/forward_success_ema"]
        _, s_grasp = staged_sc["Metrics/grasped_frac"]
        a_it, a_succ = add_sc["Metrics/forward_success_ema"]
        _, a_rew = add_sc["Train/mean_reward"]

        ax2.plot(s_it, s_succ * 100, color="#1d4ed8", lw=2.8, label="STAGED (Bậc thang): Tỷ lệ hoàn thành thật → 99.2%")
        ax2.plot(s_it, smooth_ema(s_grasp * 100, 0.08), color="#10b981", lw=1.8, ls="--", label="STAGED: Tỷ lệ thời gian kẹp gạch (grasped_frac)")
        ax2.plot(a_it, a_succ * 100, color="#dc2626", lw=3.0, label="ADDITIVE (Cộng dồn): Tỷ lệ hoàn thành thật = 0.00%!")

        # Trục phụ bên phải vẽ đường mean_reward tăng giả tạo của ADDITIVE
        ax2_r = ax2.twinx()
        ax2_r.plot(a_it, smooth_ema(a_rew, 0.08), color="#f59e0b", lw=2.0, ls="-.", label="ADDITIVE: Train/mean_reward (Tăng ảo lên ~14.2!)")
        ax2_r.set_ylabel("Mean Reward của Additive (Ảo giác học tốt)", color="#b45309", fontsize=9)
        ax2_r.tick_params(axis="y", labelcolor="#b45309")
        ax2_r.set_ylim(0, 32)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=7.9, framealpha=0.95)
        max_it = max(int(s_it[-1]), int(a_it[-1]))
        ax2.set_xlim(0, max_it)
    else:
        ax2.text(0.5, 0.5, "Không tìm thấy file log tfevents", ha="center", va="center")

    ax2.annotate(
        "Kẹt cứng 0.00% suốt >1600 vòng!\n(Dù đường cam Reward vẫn tăng ảo)",
        xy=(950, 1.5),
        xytext=(680, 19),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
        color="#b91c1c",
        fontsize=8.3,
        fontweight="bold",
    )
    ax2.set_title("2. Kết quả Train thực tế: Staged (99%) vs. Additive (0% — Reward Hacking)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Vòng lặp huấn luyện PPO (Iteration)")
    ax2.set_ylabel("Tỷ lệ phần trăm (%)", color="#1e3a8a")
    ax2.set_ylim(-3, 106)
    ax2.grid(True, ls=":", alpha=0.6)

    # --------------------------------------------------------------------------
    # Ô 3: TẠI SAO KHÔNG BÓP KẸP & KHÔNG NHẤC? (SO SÁNH ĐỘ CAO h = 0 -> 12 CM)
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    h_m = np.linspace(0, 0.12, 300)
    h_cm = h_m * 100

    # Lực thưởng đi ngang khi ở độ cao h (cách đích 30 cm -> 1 - tanh(3*0.30) = 0.284)
    r_horiz_additive = np.full_like(h_cm, 3.0 * (1.0 - np.tanh(3.0 * 0.28)))
    gate_staged = np.clip((h_m - 0.015) / 0.045, 0.0, 1.0)
    r_horiz_staged = 1.65 * gate_staged * (1.0 - np.tanh(3.0 * 0.28))

    # Đạo hàm thưởng nhấc ở những cm đầu tiên
    lift_additive = 1.50 * np.clip(h_m / 0.10, 0.0, 1.0)
    lift_staged = 1.85 * (0.60 * np.tanh(22.0 * h_m) + 0.40 * np.clip(h_m / 0.10, 0.0, 1.0))

    ax3.plot(h_cm, r_horiz_additive, color="#dc2626", lw=2.6, label="Additive: Điểm kéo ngang cube_to_target (Có sẵn 100% ngay tại h = 0cm!)")
    ax3.plot(h_cm, r_horiz_staged, color="#16a34a", lw=2.4, ls="-.", label="Staged: Điểm kéo ngang bị khóa = 0 dưới 1.5cm (Cấm kéo lê)")
    ax3.plot(h_cm, lift_additive, color="#f59e0b", lw=2.0, ls="--", label="Additive: Điểm nhấc tuyến tính 1.5·(h/10cm) (Tăng quá chậm ở sát bàn)")
    ax3.plot(h_cm, lift_staged, color="#1d4ed8", lw=2.4, ls="--", label="Staged: Điểm nhấc dốc 1.85·lift_progress (Vọt gắt ngay 1–3cm đầu)")

    ax3.scatter([0.0], [r_horiz_additive[0]], color="#dc2626", s=65, zorder=5)
    ax3.annotate(
        "Tại mặt bàn (h = 0 cm):\nKhông cần bóp kẹp hay nhấc,\nchỉ rê trượt ngang đã ăn ngay +0.94 đ!",
        xy=(0.15, r_horiz_additive[0]),
        xytext=(4.3, 1.05),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
        color="#b91c1c",
        fontsize=8.1,
        fontweight="bold",
    )
    ax3.set_title("3. Tại sao chọn 'Rê trượt dưới thấp' thay vì nhấc bổng?", fontsize=10.8, fontweight="bold")
    ax3.set_xlabel("Độ cao viên gạch so với mặt băng tải h (cm)")
    ax3.set_ylabel("Điểm thưởng thành phần")
    ax3.set_xlim(0, 12)
    ax3.set_ylim(-0.05, 2.28)
    ax3.grid(True, ls=":", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    # --------------------------------------------------------------------------
    # Ô 4: BẢN ĐỒ NHIỆT 2D HÀM CỘNG TÍCH LŨY -> ĐÂM SẦM VÀO VÁCH MÉP BÀN!
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    dist_xy = np.linspace(0.65, 0.0, 240)
    z_grid = np.linspace(0.02, 0.24, 200)
    D_XY, Z = np.meshgrid(dist_xy, z_grid)

    target_z = 0.101
    # Trường điểm của chế độ chụp lồng (is_grasped = False): reaching (~0.79) + open (0.35) + 3.0*(1 - tanh(3*d_3d))
    d_3d = np.sqrt(D_XY**2 + (Z - target_z) ** 2)
    R_add_map = 0.79 + 0.35 + 3.0 * (1.0 - np.tanh(3.0 * d_3d))

    hm = ax4.pcolormesh(D_XY * 100, Z * 100, R_add_map, cmap="magma", shading="auto")
    cbar = fig.colorbar(hm, ax=ax4, pad=0.02)
    cbar.set_label("Điểm thưởng Cộng dồn (Chế độ chụp lồng)", fontsize=9)

    # Vẽ khối vật lý Bàn Đích (từ khoảng cách ngang 0 -> 22 cm, cao từ đáy lên z = 8.12 cm + bán kính gạch ~10.1 cm)
    # Lưu ý: tâm viên gạch không thể đi vào vùng X_dist < 24cm khi Z < 10.1cm do vách bàn cao 8.12cm!
    table_block = patches.Rectangle(
        (0.0, 2.0),
        24.0,
        8.12,
        linewidth=2.0,
        edgecolor="white",
        facecolor="#334155",
        hatch="//",
        alpha=0.92,
        zorder=5,
    )
    ax4.add_patch(table_block)

    # Quỹ đạo thực tế bạn nhìn thấy trên 3D: Lôi sệt từ Điểm Gắp (60cm) -> Đụng kịch vách Mép Bàn (24cm)!
    path_d = [60, 48, 36, 25.0]
    path_z = [2.3, 2.3, 2.4, 2.5]
    ax4.plot(path_d, path_z, color="#38bdf8", lw=3.0, ls="--", zorder=6, label="Quỹ đạo thực tế 3D: Rê sệt đụng kịch Mép Bàn!")
    ax4.scatter([60], [2.3], color="#38bdf8", s=75, edgecolors="black", zorder=7)
    ax4.scatter([25.0], [2.6], color="#ef4444", marker="X", s=150, edgecolors="white", lw=1.5, zorder=8)

    # Vẽ đường chim bay xuyên tường của lực hút cube_to_target
    ax4.plot([60, 0], [2.3, 10.1], color="#fde047", lw=1.5, ls=":", zorder=6, label="Hướng kéo thẳng xuyên tường của cube_to_target")
    ax4.scatter([0], [10.1], color="#4ade80", s=75, edgecolors="black", zorder=7)

    ax4.invert_xaxis()  # Bên trái 65cm (Điểm Gắp), bên phải 0cm (Tâm Bàn Đích)
    ax4.text(59.0, 3.6, "Điểm Gắp", color="white", fontweight="bold", ha="left", fontsize=8.5, zorder=8)
    ax4.text(12.0, 5.5, "KHỐI BÀN ĐÍCH\n(Vách cao 8.12 cm)", color="white", fontweight="bold", ha="center", va="center", fontsize=8.5, zorder=8)
    ax4.text(2.5, 11.6, "Tâm Đích", color="white", fontweight="bold", ha="right", fontsize=8.5, zorder=8)
    ax4.annotate(
        "KẸT CỨNG Ở MÉP BÀN!\n(Vòng sáng đồng tâm hút xuyên vách,\nnhấc tay lên thì rơi gạch mất điểm!)",
        xy=(25.0, 2.8),
        xytext=(53.0, 14.5),
        arrowprops=dict(arrowstyle="->", color="#f87171", lw=2.0),
        color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#991b1b", edgecolor="white", alpha=0.92),
        fontsize=8.2,
        fontweight="bold",
        zorder=9,
    )
    ax4.legend(loc="upper right", fontsize=8.0, framealpha=0.90)
    ax4.set_title("4. Bản đồ nhiệt Cộng dồn: Lực hút xuyên vách gây kẹt ở Mép Bàn!", fontsize=10.8, fontweight="bold")
    ax4.set_xlabel("Khoảng cách ngang từ vật tới tâm bàn đích (cm)")
    ax4.set_ylabel("Độ cao Z của viên gạch (cm)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = root / "Markdown" / "additive_reward_collapse_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Đã xuất ảnh 4 biểu đồ giải phẫu sụp đổ tại: {out_path}")

    if "agg" not in plt.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()
