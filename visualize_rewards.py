#!/usr/bin/env python3
"""Trực quan hóa toàn bộ Toán học Hàm Thưởng Pick-and-Place RL bằng Matplotlib.

Chạy độc lập bằng bất kỳ môi trường Python nào có `numpy` và `matplotlib`
(ví dụ `env_rtdetr`), KHÔNG cần bật Isaac Sim / Isaac Lab:

    conda activate env_rtdetr
    python visualize_rewards.py

Script sẽ vừa lưu ảnh độ phân giải cao (300 DPI) dùng chèn thẳng vào Báo cáo / Slide
tại `Markdown/reward_functions_overview.png`, vừa mở cửa sổ đồ thị tương tác.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. CÁC HẰNG SỐ THỬ NGHIỆM (Bạn có thể đổi số ở đây rồi chạy lại để xem đồ thị đổi!)
# ==============================================================================
K_REACH = 5.0          # Độ gắt phễu hút Stage 1 (mặc định: 5.0)
K_LIFT_TANH = 22.0     # Độ dốc nhấc sát mặt bàn Stage 2 (mặc định: 22.0)
LIFT_CLEAR_Z = 0.10    # Độ cao nhấc an toàn Stage 2-3 (mặc định: 0.10 m = 10 cm)
K_TRANSPORT = 3.0      # Độ rộng phễu dẫn đường sang đích Stage 3 (mặc định: 3.0)
K_STATIC = 8.0         # Độ nhạy phanh đứng im Stage 4 (mặc định: 8.0)
STATIC_LOCK = 0.70     # Ngưỡng mở khóa nhả kẹp Stage 4 (mặc định: 0.70 -> ~3.9 cm/s)
K_VEL_MATCH = 5.0      # Độ nhạy lướt đồng tốc băng chuyền động (mặc định: 5.0)


def clamp(x: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return np.clip(x, lo, hi)


# ==============================================================================
# 2. TÁI HIỆN CHÍNH XÁC HÀM THƯỞNG 5 STAGE TRÊN 1 QUỸ ĐẠO MẪU (250 STEPS = 5.0s)
# ==============================================================================
def simulate_ideal_trajectory(num_steps: int = 250):
    """Giả lập 1 pha gắp - nhấc - xoay 90° - hạ - phanh - nhả - rút tay chuẩn."""
    steps = np.arange(num_steps)
    reward_override = np.zeros(num_steps)
    reward_naive_sum = np.zeros(num_steps)  # Minh họa lỗi tụt hố nếu cộng tuyến tính

    for t in steps:
        if t < 55:
            # Stage 1a: Lao tới từ d = 0.45m -> 0.018m, kẹp mở rộng 8cm
            u = t / 55.0
            d = 0.45 * (1 - u) + 0.018 * u
            r_reach = 1.30 * (1.0 - np.tanh(K_REACH * d))
            r_grip = 0.35 * 1.0
            reward_override[t] = r_reach + r_grip
            reward_naive_sum[t] = reward_override[t]

        elif t < 85:
            # Stage 1b: Vật nằm giữa 2 ngón (in_jaw_box = True), phát lệnh đóng & khép ngón
            u = (t - 55) / 30.0
            d = 0.018 * (1 - u)
            r_reach = 1.30 * (1.0 - np.tanh(K_REACH * d))
            close_prog = clamp((u - 0.15) / 0.85, 0.0, 1.0)
            r_grip = 0.35 + 0.20 * 1.0 + 0.35 * close_prog
            reward_override[t] = r_reach + r_grip
            reward_naive_sum[t] = reward_override[t]

        elif t < 130:
            # Stage 2: is_grasped = True -> Nhấc từ h = 0 -> 10 cm
            u = (t - 85) / 45.0
            h = LIFT_CLEAR_Z * u
            vz = 0.15 * np.sin(np.pi * u)
            lift_prog = 0.60 * np.tanh(K_LIFT_TANH * h) + 0.40 * clamp(h / LIFT_CLEAR_Z, 0.0, 1.0)
            up_bonus = 0.30 * clamp(vz / 0.15, 0.0, 1.0) if h < 0.07 else 0.0
            gate = clamp((h - 0.015) / 0.045, 0.0, 1.0)
            r_trans = 1.0 - np.tanh(K_TRANSPORT * 0.55)
            reward_override[t] = 2.25 + up_bonus + 1.85 * lift_prog + 1.65 * gate * r_trans
            reward_naive_sum[t] = reward_override[t]

        elif t < 180:
            # Stage 3: Bay vòng cung trên cao sang đích rồi hạ xuống tâm đích
            u = (t - 130) / 50.0
            d_way = 0.55 * (1 - u)
            lift_prog = 0.60 * np.tanh(K_LIFT_TANH * LIFT_CLEAR_Z) + 0.40 * 1.0
            r_trans = 1.0 - np.tanh(K_TRANSPORT * d_way)
            reward_override[t] = 2.25 + 1.85 * lift_prog + 1.65 * r_trans
            reward_naive_sum[t] = reward_override[t]

        elif t < 220:
            # Stage 4: at_target_zone = True -> Phanh đứng im rồi mở kẹp
            u = (t - 180) / 40.0
            if u < 0.45:
                # Đang giảm tốc từ 18 cm/s về 3 cm/s (vẫn giữ kẹp)
                s = u / 0.45
                speed = 0.18 * (1 - s) + 0.03 * s
                is_grasped = True
                open_ratio = 0.5
            else:
                # Đã chậm < 3.9 cm/s -> Mở kẹp! (is_grasped chuyển về False)
                s = (u - 0.45) / 0.55
                speed = 0.03 * (1 - s)
                is_grasped = False
                open_ratio = 0.5 + 0.5 * s

            r_static = 1.0 - np.tanh(K_STATIC * speed)
            unlocked = 1.0 if r_static > STATIC_LOCK else 0.0
            r_ungrasp = 0.5 * open_ratio + 0.5 * (0.0 if is_grasped else 1.0)
            reward_override[t] = 6.10 + 1.45 * r_static + 1.40 * unlocked * r_ungrasp

            # Nếu cộng tuyến tính ngây thơ: vừa nhả kẹp (is_grasped=False) là mất sạch điểm grasp+lift!
            reward_naive_sum[t] = 5.75 if is_grasped else (2.40 + 1.0 * open_ratio)

        else:
            # Stage 5: is_released_cleanly = True -> Rút thẳng đầu kẹp lên +10 cm
            u = (t - 220) / 30.0
            retract = clamp(u, 0.0, 1.0)
            reward_override[t] = 9.10 + 0.90 * retract
            reward_naive_sum[t] = 3.40 - 0.80 * retract

    return steps, reward_override, reward_naive_sum


def main() -> None:
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.suptitle(
        "Trực Quan Hóa Kiến Trúc Hàm Thưởng 5 Giai Đoạn (Pick-Rotate-Release-Retract)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --------------------------------------------------------------------------
    # Ô 1: BẬC THANG 5 STAGE THEO THỜI GIAN vs. BẪY REWARD CLIFF
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    steps, r_override, r_naive = simulate_ideal_trajectory()

    zones = [
        (0, 55, "#e0f2fe", "1a: Tiếp cận"),
        (55, 85, "#bae6fd", "1b: Bóp kẹp"),
        (85, 130, "#dcfce7", "2: Nhấc lên"),
        (130, 180, "#fef9c3", "3: Xoay 90°"),
        (180, 220, "#ffedd5", "4: Phanh & Nhả"),
        (220, 250, "#ede9fe", "5: Rút tay"),
    ]
    for x0, x1, color, label in zones:
        ax1.axvspan(x0, x1, color=color, alpha=0.65)
        ax1.text((x0 + x1) / 2, 10.35, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.plot(steps, r_override, color="#1d4ed8", lw=2.6, label="Ghi đè đơn điệu (torch.where) [0 → 10]")
    ax1.plot(steps, r_naive, color="#dc2626", lw=1.8, ls="--", label="Cộng tuyến tính truyền thống (sập hố khi nhả kẹp!)")
    ax1.annotate(
        "Reward Cliff!\n(Mở kẹp mất điểm grasp)",
        xy=(198, 2.9),
        xytext=(128, 1.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
        color="#b91c1c",
        fontsize=8.5,
        fontweight="bold",
    )
    ax1.set_title("1. Toàn cảnh bậc thang ghi đè 5 Stage theo 1 chu trình (250 steps)", pad=10, fontweight="bold")
    ax1.set_xlabel("Bước thời gian (Step @ 50Hz)")
    ax1.set_ylabel("Điểm thưởng (Reward)")
    ax1.set_xlim(0, 250)
    ax1.set_ylim(0, 11.3)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    # --------------------------------------------------------------------------
    # Ô 2: HÌNH DÁNG CÁC HÀM "PHỄU HÚT VỀ 0" (1 - tanh(k*x) & exp(-5*x))
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    x = np.linspace(0, 0.50, 300)
    ax2.plot(x * 100, 1 - np.tanh(K_TRANSPORT * x), lw=2.2, color="#16a34a", label=f"1 - tanh({K_TRANSPORT:.0f}·d) : Stage 3 dẫn đường xa")
    ax2.plot(x * 100, 1 - np.tanh(K_REACH * x), lw=2.2, color="#2563eb", label=f"1 - tanh({K_REACH:.0f}·d) : Stage 1 hút vào tâm gạch")
    ax2.plot(x * 100, 1 - np.tanh(K_STATIC * x), lw=2.2, color="#ea580c", label=f"1 - tanh({K_STATIC:.0f}·s) : Stage 4 phanh đứng im")
    ax2.plot(x * 100, np.exp(-K_VEL_MATCH * x), lw=2.0, ls="--", color="#9333ea", label=f"exp(-{K_VEL_MATCH:.0f}·Δv) : Lướt đồng tốc băng chuyền động")

    # Đánh dấu ngưỡng khóa mở kẹp r_static > 0.70 (~3.87 cm/s)
    s_thresh_cm = (np.arctanh(1.0 - STATIC_LOCK) / K_STATIC) * 100
    ax2.axhline(STATIC_LOCK, color="#ea580c", ls=":", lw=1.2)
    ax2.axvline(s_thresh_cm, color="#ea580c", ls=":", lw=1.2)
    ax2.scatter([s_thresh_cm], [STATIC_LOCK], color="#ea580c", zorder=5)
    ax2.annotate(
        f"Mở khóa nhả kẹp\n(s < {s_thresh_cm:.1f} cm/s → r_static > 0.70)",
        xy=(s_thresh_cm, STATIC_LOCK),
        xytext=(14, 0.76),
        arrowprops=dict(arrowstyle="->", color="#ea580c"),
        fontsize=8.5,
        color="#c2410c",
        fontweight="bold",
    )
    ax2.set_title("2. Họ hàm 'Phễu hút về 0': Hệ số k càng lớn, phễu càng hẹp & gắt", fontweight="bold")
    ax2.set_xlabel("Khoảng cách d (cm)  hoặc  Tốc độ s / Δv (cm/s)")
    ax2.set_ylabel("Giá trị chuẩn hóa [0 → 1]")
    ax2.set_xlim(0, 50)
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5)

    # --------------------------------------------------------------------------
    # Ô 3: HÀM NHẤC KÉP (lift_progress) & CỔNG KHÓA (transport_gate)
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    h_m = np.linspace(0, 0.12, 300)
    h_cm = h_m * 100
    c_tanh = 0.60 * np.tanh(K_LIFT_TANH * h_m)
    c_lin = 0.40 * clamp(h_m / LIFT_CLEAR_Z, 0.0, 1.0)
    c_lift = c_tanh + c_lin
    c_gate = clamp((h_m - 0.015) / 0.045, 0.0, 1.0)

    ax3.plot(h_cm, c_tanh, ls="--", lw=1.8, color="#f59e0b", label=f"0.60 · tanh({K_LIFT_TANH:.0f}·h) (Kéo vọt gắt 0→3 cm đầu)")
    ax3.plot(h_cm, c_lin, ls="--", lw=1.8, color="#10b981", label="0.40 · clamp(h / 10cm) (Kéo đều tới đủ 10 cm)")
    ax3.plot(h_cm, c_lift, lw=2.8, color="#1d4ed8", label="Tổng lift_progress (Stage 2)")
    ax3.plot(h_cm, c_gate, lw=2.2, ls="-.", color="#dc2626", label="transport_gate (Khóa = 0 dưới 1.5cm chống kéo lê)")

    ax3.axvspan(0, 1.5, color="#fee2e2", alpha=0.5)
    ax3.text(0.75, 0.52, "Khóa\nngang", ha="center", color="#b91c1c", fontsize=8, fontweight="bold")
    ax3.set_title("3. Cấu tạo hàm nhấc kép & Cổng khóa chống kéo lê gạch (Stage 2–3)", fontweight="bold")
    ax3.set_xlabel("Độ cao nhấc khỏi mặt đặt h (cm)")
    ax3.set_ylabel("Tỷ lệ hoàn thành [0 → 1]")
    ax3.set_xlim(0, 12)
    ax3.set_ylim(-0.02, 1.08)
    ax3.grid(True, ls=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=8.5)

    # --------------------------------------------------------------------------
    # Ô 4: BẢN ĐỒ NHIỆT 2D (HEATMAP) QUỸ ĐẠO CẦU VƯỢT CHỮ Π (STAGE 2 & 3)
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    dist_xy = np.linspace(0.65, 0.0, 220)   # Từ điểm gắp (cách đích 65cm) tiến về tâm đích (0cm)
    z_grid = np.linspace(0.02, 0.24, 200)  # Độ cao tâm gạch từ 2cm -> 24cm
    D_XY, Z = np.meshgrid(dist_xy, z_grid)

    pick_z, target_z = 0.020, 0.101
    h_above = np.maximum(Z - pick_z, 0.0)
    lift_p = 0.60 * np.tanh(K_LIFT_TANH * h_above) + 0.40 * np.clip(h_above / LIFT_CLEAR_Z, 0.0, 1.0)
    gate_2d = np.clip((h_above - 0.015) / 0.045, 0.0, 1.0)

    desired_z = np.where(D_XY > 0.06, target_z + LIFT_CLEAR_Z, target_z)
    d_waypoint = np.sqrt(D_XY**2 + (Z - desired_z) ** 2)
    r_trans_2d = 1.0 - np.tanh(K_TRANSPORT * d_waypoint)
    R_map = 2.25 + 1.85 * lift_p + 1.65 * gate_2d * r_trans_2d

    # Đánh dấu luôn vùng Stage 4 ở góc sát tâm đích
    at_target_mask = (D_XY < 0.035) & (np.abs(Z - target_z) < 0.016)
    R_map = np.where(at_target_mask, 6.80, R_map)

    hm = ax4.pcolormesh(D_XY * 100, Z * 100, R_map, cmap="viridis", shading="auto")
    cbar = fig.colorbar(hm, ax=ax4, pad=0.02)
    cbar.set_label("Điểm thưởng (Reward)", fontsize=9)

    # Vẽ mũi tên minh họa đường dẫn chữ Π
    path_d = [60, 58, 30, 5, 0]
    path_z = [2.2, 18.5, 20.1, 20.1, 10.1]
    ax4.plot(path_d, path_z, color="white", lw=2.4, ls="--", label="Quỹ đạo cầu vượt chữ Π tự động")
    ax4.scatter([60, 0], [2.3, 10.1], color=["#38bdf8", "#4ade80"], s=75, edgecolors="black", zorder=6)
    ax4.invert_xaxis()  # Bên trái là điểm gắp (65cm), bên phải là tâm đích (0cm)
    ax4.text(58.5, 3.2, "Điểm Gắp", color="white", fontweight="bold", ha="left", fontsize=8.5)
    ax4.text(4.5, 7.0, "Ô Đích (Stage 4)", color="white", fontweight="bold", ha="right", fontsize=8.5)
    ax4.legend(loc="lower center", fontsize=8.5, framealpha=0.85)

    ax4.set_title("4. Bản đồ nhiệt trường điểm thưởng dẫn đường chữ Π (Stage 2 → 4)", fontweight="bold")
    ax4.set_xlabel("Khoảng cách ngang từ vật tới tâm bàn đích (cm)")
    ax4.set_ylabel("Độ cao Z của viên gạch (cm)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = Path(__file__).resolve().parent / "Markdown" / "reward_functions_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Đã xuất ảnh biểu đồ độ phân giải cao tại: {out_path}")

    # Hiển thị cửa sổ tương tác nếu môi trường có màn hình GUI
    if "agg" not in plt.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()
