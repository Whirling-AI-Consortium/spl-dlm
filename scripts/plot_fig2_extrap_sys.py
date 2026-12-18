"""Generate Fig. 2: (a) Strict 2x forced-depth extrapolation (d=1..12) and (b) 4K KV & Prefill efficiency."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.17, wspace=0.28)

    # =========================================================
    # Panel (a): Forced Fixed-Depth AR PPL (d=1..12, WikiText-103)
    # =========================================================
    depths = np.array([1, 2, 4, 6, 8, 10, 12])
    ppl_midloop_06b = np.array([20.65, 20.95, 25.76, 33.19, 44.35, 60.85, 83.77])
    ppl_spl_06b = np.array([19.45, 19.47, 20.30, 20.74, 21.05, 21.26, 21.38])
    ppl_spl_4b = np.array([10.15, 10.43, 11.14, 11.69, 12.16, 12.59, 12.96])

    ax1.axvspan(2, 6, color="#e0f2fe", alpha=0.65, zorder=0)
    ax1.axvline(6, color="#64748b", linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(4.0, 88.0, "Sampled cap\nD ∈ [2, 6]", ha="center", va="top", fontsize=6.6, color="#0369a1", fontweight="bold")
    ax1.text(9.0, 88.0, "Extrapolation\n(up to 2×)", ha="center", va="top", fontsize=6.6, color="#475569")

    ax1.plot(
        depths, ppl_midloop_06b,
        color="#dc2626", linestyle="--", marker="^", markersize=4.8, linewidth=1.7,
        label="0.6B + MidLoop (unshared)", zorder=3,
    )
    ax1.plot(
        depths, ppl_spl_06b,
        color="#1d4ed8", linestyle="-", marker="o", markersize=4.6, linewidth=1.8,
        label="0.6B SPL-DLM (shared KV)", zorder=4,
    )
    ax1.plot(
        depths, ppl_spl_4b,
        color="#0f766e", linestyle="-", marker="s", markersize=4.4, linewidth=1.8,
        label="4B SPL-DLM (13.63M transfer)", zorder=4,
    )

    # Clean non-overlapping endpoint annotations
    ax1.annotate(
        "83.77",
        xy=(12, 83.77), xytext=(12.25, 83.77),
        ha="left", va="center", fontsize=7.0, fontweight="bold", color="#dc2626",
    )
    ax1.annotate(
        "21.38\n(−74.5%)",
        xy=(12, 21.38), xytext=(12.25, 25.0),
        ha="left", va="center", fontsize=6.8, fontweight="bold", color="#1d4ed8",
    )
    ax1.annotate(
        "12.96",
        xy=(12, 12.96), xytext=(12.25, 11.5),
        ha="left", va="center", fontsize=7.0, fontweight="bold", color="#0f766e",
    )

    ax1.set_title("(a) Forced-Depth AR PPL (WikiText-103)", fontweight="bold", pad=32)
    ax1.set_xlabel("Forced Recurrent Depth $d$")
    ax1.set_ylabel("Forced-Depth AR PPL (↓)")
    ax1.set_xticks(depths)
    ax1.set_xlim(0.6, 14.3)
    ax1.set_ylim(0, 94)
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
        frameon=False, handlelength=2.0, columnspacing=0.9, fontsize=6.6,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================
    # Panel (b): 4K Context Efficiency (% of Base-LDLM at D=4)
    # =========================================================
    categories = ["0.6B\nPeak KV", "4B\nPeak KV", "0.6B\nPrefill", "4B\nPrefill"]
    x = np.arange(len(categories))
    w = 0.34

    base_pct = [100.0, 100.0, 100.0, 100.0]
    spl_pct = [
        453.25 / 1817.81 * 100.0,    # 24.9%
        584.70 / 2338.90 * 100.0,    # 25.0%
        104.34 / 410.62 * 100.0,     # 25.4%
        316.70 / 1269.50 * 100.0,    # 24.9%
    ]
    base_labels = ["1,818\nMiB", "2,339\nMiB", "410.6\nms", "1,270\nms"]
    spl_labels = ["24.9%", "25.0%", "25.4%", "24.9%"]

    bars_base = ax2.bar(
        x - w / 2, base_pct, width=w,
        color="#cbd5e1", edgecolor="#475569", linewidth=0.8,
    )
    bar_colors = ["#1d4ed8", "#0f766e", "#1d4ed8", "#0f766e"]
    bars_spl = ax2.bar(
        x + w / 2, spl_pct, width=w,
        color=bar_colors, edgecolor="#0f172a", linewidth=0.8,
    )

    for b, lbl in zip(bars_base, base_labels):
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.5, lbl,
            ha="center", va="bottom", fontsize=6.3, color="#334155",
        )
    for b, lbl, col in zip(bars_spl, spl_labels, bar_colors):
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.5, lbl,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col,
        )

    ax2.set_title("(b) 4K Efficiency vs. Base-LDLM (D=4)", fontweight="bold", pad=32)
    ax2.set_ylabel("% of Corresponding Base (↓)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    handles = [
        Patch(facecolor="#cbd5e1", edgecolor="#475569", label="Base-LDLM"),
        Patch(facecolor="#1d4ed8", edgecolor="#0f172a", label="0.6B SPL-DLM"),
        Patch(facecolor="#0f766e", edgecolor="#0f172a", label="4B SPL-DLM"),
    ]
    ax2.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3,
        frameon=False, handlelength=1.1, columnspacing=0.7, fontsize=6.5,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig2_extrap_sys.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
