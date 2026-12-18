"""Generate Fig. 2: (a) Strict 2x depth extrapolation (d=1..12) and (b) 4K KV & Prefill efficiency."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.72), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.19, wspace=0.28)

    # =========================================================
    # Panel (a): Strict 2x Depth Extrapolation (WikiText-103 PPL)
    # =========================================================
    depths = np.array([1, 2, 4, 6, 8, 10, 12])
    ppl_midloop_06b = np.array([20.65, 20.95, 25.76, 33.19, 44.35, 60.85, 83.77])
    ppl_spl_06b = np.array([19.45, 19.47, 20.30, 20.74, 21.05, 21.26, 21.38])
    ppl_spl_4b = np.array([10.15, 10.43, 11.14, 11.69, 12.16, 12.59, 12.96])

    # Shade training depth region [2, 6]
    ax1.axvspan(2, 6, color="#e3f2fd", alpha=0.65, zorder=0)
    ax1.axvline(6, color="#607d8b", linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(4.0, 81.5, "Train [2, 6]", ha="center", va="top", fontsize=7.0, color="#1565c0", fontweight="bold")
    ax1.text(9.0, 81.5, "Extrapolation (up to 2×)", ha="center", va="top", fontsize=7.0, color="#455a64")

    ax1.plot(
        depths, ppl_midloop_06b,
        color="#c62828", linestyle="--", marker="^", markersize=5.0, linewidth=1.7,
        label="0.6B + MidLoop (No Shared KV)", zorder=3,
    )
    ax1.plot(
        depths, ppl_spl_06b,
        color="#1565c0", linestyle="-", marker="o", markersize=4.8, linewidth=1.8,
        label="0.6B SPL-DLM (+ Shared Prefix KV)", zorder=4,
    )
    ax1.plot(
        depths, ppl_spl_4b,
        color="#00695c", linestyle="-", marker="s", markersize=4.5, linewidth=1.8,
        label="4B SPL-DLM (13.63M Transfer)", zorder=4,
    )

    # Annotate d=12 endpoints & reduction
    ax1.annotate(
        "83.77",
        xy=(12, 83.77), xytext=(9.9, 85.0),
        fontsize=7.2, fontweight="bold", color="#c62828",
    )
    ax1.annotate(
        "21.38 (−74.5%)",
        xy=(12, 21.38), xytext=(6.8, 35.0),
        arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.0),
        fontsize=7.2, fontweight="bold", color="#1565c0",
    )
    ax1.annotate(
        "12.96",
        xy=(12, 12.96), xytext=(10.6, 5.2),
        fontsize=7.2, fontweight="bold", color="#00695c",
    )

    ax1.set_title("(a) Strict 2× Depth Extrapolation (WikiText-103)", fontweight="bold", pad=6)
    ax1.set_xlabel("Recurrent Inference Depth $d$")
    ax1.set_ylabel("Perplexity (↓)")
    ax1.set_xticks(depths)
    ax1.set_xlim(0.6, 12.6)
    ax1.set_ylim(0, 93)
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.92, edgecolor="#cfd8dc")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================
    # Panel (b): 4K Context System Efficiency (% of Base-LDLM)
    # =========================================================
    categories = ["0.6B\nPeak KV", "4B\nPeak KV", "0.6B\nPrefill", "4B\nPrefill"]
    x = np.arange(len(categories))
    w = 0.34

    base_pct = [100.0, 100.0, 100.0, 100.0]
    spl_pct = [
        453.0 / 1818.0 * 100.0,      # 24.9%
        584.7 / 2338.9 * 100.0,      # 25.0%
        104.3 / 410.6 * 100.0,       # 25.4%
        316.7 / 1269.5 * 100.0,      # 24.9%
    ]
    base_labels = ["1,818\nMiB", "2,339\nMiB", "410.6\nms", "1,270\nms"]
    spl_labels = ["453\n(−75.1%)", "585\n(−75.0%)", "104.3\n(3.94×)", "316.7\n(4.01×)"]

    bars_base = ax2.bar(
        x - w / 2, base_pct, width=w,
        color="#b0bec5", edgecolor="#546e7a", linewidth=0.8, label="Base-LDLM (d=4)",
    )
    bars_spl = ax2.bar(
        x + w / 2, spl_pct, width=w,
        color=["#1565c0", "#00695c", "#1565c0", "#00695c"],
        edgecolor="#1a237e", linewidth=0.8, label="SPL-DLM (d=4)",
    )

    for b, lbl in zip(bars_base, base_labels):
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.5, lbl,
            ha="center", va="bottom", fontsize=6.4, color="#455a64",
        )
    for b, lbl in zip(bars_spl, spl_labels):
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.5, lbl,
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0d47a1",
        )

    ax2.set_title("(b) 4K Context Efficiency (d=4, bf16, A800)", fontweight="bold", pad=6)
    ax2.set_ylabel("Relative to Base-LDLM (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0, 145)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cfd8dc", fontsize=6.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig2_extrap_sys.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
