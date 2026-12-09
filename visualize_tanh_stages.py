#!/usr/bin/env python3
"""Trực quan hóa riêng biệt 4 hàm tanh trong từng giai đoạn (Stage 1, 2, 3, 4).

Mỗi ô biểu diễn duy nhất 1 hàm tanh của giai đoạn đó kèm các mốc giá trị thực tế
(không vẽ chồng chéo các đường so sánh):

    conda activate env_rtdetr
    python visualize_tanh_stages.py

Xuất ảnh độ phân giải cao (300 DPI) tại:
    Markdown/tanh_stages_overview.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def annotate_points(ax, xs, fn, unit_x: str, unit_y: str, color: str, offsets: list[tuple[int, int]]) -> None:
    ys = [float(fn(x)) for x in xs]
    ax.scatter(xs, ys, color=color, s=48, zorder=5, edgecolors="white", linewidth=1.2)
    for x, y, (dx, dy) in zip(xs, ys, offsets):
        ax.annotate(
            f"({x:g}{unit_x} → {y:.2f}{unit_y})",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.90),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.1),
        )


def main() -> None:
    root = Path(__file__).resolve().parent
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0))
    fig.suptitle(
        "Biểu Đồ Chi Tiết Các Hàm tanh() Trong Từng Giai Đoạn (Stage 1 → Stage 4)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --------------------------------------------------------------------------
    # STAGE 1: r_reach = 1.30 * (1 - tanh(5.0 * d))
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    d_cm = np.linspace(0, 50, 300)
    f_s1 = lambda cm: 1.30 * (1.0 - np.tanh(5.0 * (cm / 100.0)))
    ax1.plot(d_cm, f_s1(d_cm), color="#2563eb", lw=3.0)
    ax1.fill_between(d_cm, 0, f_s1(d_cm), color="#dbeafe", alpha=0.45)

    annotate_points(
        ax1,
        xs=[0, 5, 15, 35],
        fn=f_s1,
        unit_x="cm",
        unit_y="đ",
        color="#1d4ed8",
        offsets=[(12, -16), (16, 8), (16, 12), (-15, 18)],
    )
    ax1.set_title("Stage 1 (Tiếp cận):  r_reach = 1.30 · [1 − tanh(5.0 · d)]", fontweight="bold")
    ax1.set_xlabel("Khoảng cách d từ đầu kẹp tới tâm viên gạch (cm)   [Càng nhỏ càng tốt ←]")
    ax1.set_ylabel("Điểm thưởng r_reach (0 → 1.30 đ)")
    ax1.set_xlim(-1, 50)
    ax1.set_ylim(0, 1.45)
    ax1.grid(True, ls=":", alpha=0.65)

    # --------------------------------------------------------------------------
    # STAGE 2: lift_tanh = 1.85 * 0.60 * tanh(22.0 * h)
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    h_cm = np.linspace(0, 10, 300)
    f_s2 = lambda cm: 1.85 * 0.60 * np.tanh(22.0 * (cm / 100.0))
    ax2.plot(h_cm, f_s2(h_cm), color="#16a34a", lw=3.0)
    ax2.fill_between(h_cm, 0, f_s2(h_cm), color="#dcfce7", alpha=0.45)

    annotate_points(
        ax2,
        xs=[0, 1, 3, 7],
        fn=f_s2,
        unit_x="cm",
        unit_y="đ",
        color="#15803d",
        offsets=[(14, 8), (18, -8), (16, -16), (-35, -26)],
    )
    ax2.set_title("Stage 2 (Nhấc bổng):  r_lift_tanh = 1.85 · 0.60 · tanh(22.0 · h)", fontweight="bold")
    ax2.set_xlabel("Độ cao nhấc viên gạch khỏi mặt bàn h (cm)   [→ Càng cao càng tốt]")
    ax2.set_ylabel("Điểm nhấc thành phần tanh (0 → 1.11 đ)")
    ax2.set_xlim(-0.2, 10)
    ax2.set_ylim(0, 1.25)
    ax2.grid(True, ls=":", alpha=0.65)

    # --------------------------------------------------------------------------
    # STAGE 3: r_transport = 1.65 * (1 - tanh(3.0 * d_waypoint))
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    dw_cm = np.linspace(0, 70, 300)
    f_s3 = lambda cm: 1.65 * (1.0 - np.tanh(3.0 * (cm / 100.0)))
    ax3.plot(dw_cm, f_s3(dw_cm), color="#d97706", lw=3.0)
    ax3.fill_between(dw_cm, 0, f_s3(dw_cm), color="#fef3c7", alpha=0.50)

    annotate_points(
        ax3,
        xs=[0, 10, 30, 60],
        fn=f_s3,
        unit_x="cm",
        unit_y="đ",
        color="#b45309",
        offsets=[(12, -16), (18, 8), (18, 12), (-38, 18)],
    )
    ax3.set_title("Stage 3 (Xoay 90° sang đích):  r_trans = 1.65 · [1 − tanh(3.0 · d_way)]", fontweight="bold")
    ax3.set_xlabel("Khoảng cách d_way từ gạch tới điểm hẹn cầu vượt (cm)   [Càng nhỏ càng tốt ←]")
    ax3.set_ylabel("Điểm vận chuyển (0 → 1.65 đ)")
    ax3.set_xlim(-1.5, 70)
    ax3.set_ylim(0, 1.82)
    ax3.grid(True, ls=":", alpha=0.65)

    # --------------------------------------------------------------------------
    # STAGE 4: r_static = 1.45 * (1 - tanh(8.0 * speed))
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    s_cms = np.linspace(0, 35, 300)
    f_s4 = lambda cms: 1.45 * (1.0 - np.tanh(8.0 * (cms / 100.0)))
    ax4.plot(s_cms, f_s4(s_cms), color="#dc2626", lw=3.0)
    ax4.fill_between(s_cms, 0, f_s4(s_cms), color="#fee2e2", alpha=0.45)

    # Vạch mở khóa nhả kẹp r_static > 0.70 <=> s < 3.87 cm/s (điểm = 1.45 * 0.70 = 1.015 đ)
    s_lock = (np.arctanh(0.30) / 8.0) * 100.0
    y_lock = float(f_s4(s_lock))
    ax4.axvline(s_lock, color="#7f1d1d", ls="--", lw=1.4)
    ax4.axvspan(0, s_lock, color="#bbf7d0", alpha=0.45, label="Vùng mở khóa nhả kẹp (< 3.9 cm/s)")

    annotate_points(
        ax4,
        xs=[0, round(s_lock, 1), 12, 25],
        fn=f_s4,
        unit_x="cm/s",
        unit_y="đ",
        color="#b91c1c",
        offsets=[(14, -14), (18, 6), (16, 12), (-32, 18)],
    )
    ax4.legend(loc="upper right", fontsize=8.8, framealpha=0.92)
    ax4.set_title("Stage 4 (Phanh đứng im ở đích):  r_static = 1.45 · [1 − tanh(8.0 · speed)]", fontweight="bold")
    ax4.set_xlabel("Tốc độ rung/trượt của viên gạch tại đích (cm/s)   [Càng chậm càng tốt ←]")
    ax4.set_ylabel("Điểm đứng im (0 → 1.45 đ)")
    ax4.set_xlim(-0.8, 35)
    ax4.set_ylim(0, 1.62)
    ax4.grid(True, ls=":", alpha=0.65)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = root / "Markdown" / "tanh_stages_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[OK] Đã xuất biểu đồ 4 hàm tanh từng giai đoạn tại: {out_path}")

    if "agg" not in plt.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()
