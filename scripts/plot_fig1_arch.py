"""Generate Fig. 1: Base-LDLM vs. SPL-DLM architecture and shared-prefix KV gradient flow."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc, ec="#334155", lw=1.05, fs=7.2, bold=False, tc="#0f172a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.22,
        zorder=4,
    )


def draw_arrow(ax, p1, p2, color="#334155", lw=1.15, ls="-", rad=0.0, ms=8.5, zorder=5):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.05)

    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.8)
        ax.axis("off")

    # Background panels with clean non-colliding titles
    for ax, title, bg in [
        (axL, "(a) Base-LDLM (Full-Layer Loop)", "#f8fafc"),
        (axR, "(b) SPL-DLM (Mid-Layer Loop + Shared Prefix KV)", "#f8fbff"),
    ]:
        panel = FancyBboxPatch(
            (0.15, 0.15),
            9.70,
            6.50,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=bg,
            edgecolor="#cbd5e1",
            linewidth=1.0,
            zorder=0,
        )
        ax.add_patch(panel)
        ax.set_title(title, fontsize=8.4, fontweight="bold", color="#0f172a", pad=6)

    # =========================================================
    # Panel (a): Base-LDLM
    # =========================================================
    draw_box(axL, 0.55, 0.45, 3.7, 0.65, "Clean Prefix", "#e0f2fe", "#0284c7", fs=7.3, bold=True)
    draw_box(axL, 5.05, 0.45, 3.9, 0.65, "Noisy [MASK] Block", "#ffedd5", "#ea580c", fs=7.3, bold=True)

    # Full-layer stack
    draw_box(
        axL,
        0.55,
        2.05,
        8.40,
        1.50,
        "All Layers [0, L) Looped Jointly\nfor d = 1, ..., D  (Prefix + Block)",
        "#f1f5f9",
        "#475569",
        lw=1.25,
        fs=7.4,
        bold=True,
    )
    draw_arrow(axL, (2.40, 1.10), (2.40, 2.05), color="#0284c7")
    draw_arrow(axL, (7.00, 1.10), (7.00, 2.05), color="#ea580c")

    # Loop arc neatly inside right margin
    draw_arrow(axL, (8.95, 3.25), (8.95, 2.35), color="#b91c1c", lw=1.25, rad=-0.65)
    axL.text(9.45, 2.80, "×D", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#b91c1c")

    # Per-depth KV cache (write + read loop)
    draw_box(
        axL,
        0.55,
        4.65,
        4.35,
        1.45,
        "Per-Depth Prefix KV\n"
        r"$\{(K_{\mathrm{pre}}^{(d)}, V_{\mathrm{pre}}^{(d)})\}_{d=1}^{D}$"
        "\nO(D) Memory & D× Prefill",
        "#fef2f2",
        "#dc2626",
        lw=1.2,
        fs=6.9,
        bold=True,
        tc="#991b1b",
    )
    # Bi-directional write & read arrows between Full Stack and Per-Depth KV
    draw_arrow(axL, (2.10, 3.55), (2.10, 4.65), color="#dc2626", lw=1.15)
    axL.text(1.90, 4.10, "write", ha="right", va="center", fontsize=6.5, color="#dc2626")
    draw_arrow(axL, (3.15, 4.65), (3.15, 3.55), color="#475569", lw=1.15)
    axL.text(3.32, 4.10, "read d", ha="left", va="center", fontsize=6.5, color="#475569")

    # Output head + sequence-level gate
    draw_box(
        axL,
        5.35,
        4.65,
        3.60,
        1.45,
        "LM Head + Exit Gate\n(Per-Depth Readout)\nSeq-Level Credit",
        "#f3e8ff",
        "#7e22ce",
        lw=1.1,
        fs=6.9,
    )
    draw_arrow(axL, (7.15, 3.55), (7.15, 4.65), color="#475569", lw=1.15)

    # =========================================================
    # Panel (b): SPL-DLM
    # =========================================================
    draw_box(axR, 0.45, 0.40, 3.30, 0.60, "Clean Prefix", "#e0f2fe", "#0284c7", fs=7.2, bold=True)
    draw_box(axR, 5.25, 0.40, 3.55, 0.60, "Noisy [MASK] Block", "#ffedd5", "#ea580c", fs=7.2, bold=True)

    # Prelude (unlooped)
    draw_box(
        axR,
        0.45,
        1.30,
        8.35,
        0.58,
        "Prelude [0, p)   (Executed Once)",
        "#e0f2fe",
        "#0369a1",
        lw=1.05,
        fs=7.1,
        bold=True,
    )
    draw_arrow(axR, (2.10, 1.00), (2.10, 1.30), color="#0284c7")
    draw_arrow(axR, (7.02, 1.00), (7.02, 1.30), color="#ea580c")

    # Prefix d=0 Core pass -> Shared Prefix KV
    draw_box(
        axR,
        0.45,
        2.28,
        3.35,
        0.72,
        "Core [p, L−c) Once (d=0)\nPrefix Single-Pass Prefill",
        "#e0e7ff",
        "#3730a3",
        lw=1.1,
        fs=6.7,
        bold=True,
    )
    draw_arrow(axR, (2.12, 1.88), (2.12, 2.28), color="#0369a1")

    draw_box(
        axR,
        0.45,
        3.48,
        3.35,
        1.15,
        "Shared Prefix KV\n"
        r"$(K_{\mathrm{pre}}^{(0)}, V_{\mathrm{pre}}^{(0)})$"
        "  (O(1) KV)",
        "#ccfbf1",
        "#0f766e",
        lw=1.3,
        fs=6.9,
        bold=True,
        tc="#115e59",
    )
    draw_arrow(axR, (2.12, 3.00), (2.12, 3.48), color="#0f766e")

    # Mid-Layer Core Loop for Noisy Block
    draw_box(
        axR,
        5.20,
        2.58,
        3.60,
        1.65,
        "Core Loop [p, L−c)\nNoisy Block Only (d = 1..D)\nAttends to Shared KV",
        "#e0e7ff",
        "#3730a3",
        lw=1.3,
        fs=6.9,
        bold=True,
        tc="#1e1b4b",
    )
    draw_arrow(axR, (7.02, 1.88), (7.02, 2.58), color="#3730a3")

    # Loop arc on right of Core Loop
    draw_arrow(axR, (8.80, 3.85), (8.80, 2.95), color="#3730a3", lw=1.25, rad=-0.65)
    axR.text(9.38, 3.40, "×D", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#3730a3")

    # Corridor between Shared Prefix KV and Core Loop: forward read + backward grad flow
    draw_arrow(axR, (3.80, 3.92), (5.20, 3.92), color="#0f766e", lw=1.3)
    axR.text(4.50, 4.08, "read KV", ha="center", va="bottom", fontsize=6.4, color="#0f766e", fontweight="bold")
    draw_arrow(axR, (5.20, 3.55), (3.80, 3.55), color="#dc2626", lw=1.3, ls="--")
    axR.text(4.50, 3.40, "grad (train)", ha="center", va="top", fontsize=6.3, color="#dc2626", fontweight="bold")

    # Readout-only Coda + Per-Depth Gate & Decoder
    draw_box(
        axR,
        4.45,
        4.72,
        4.35,
        0.62,
        "Coda [L−c, L)  (Readout-Only; No Loop Feedback)",
        "#e0f2fe",
        "#0369a1",
        lw=1.05,
        fs=6.6,
        bold=True,
    )
    draw_arrow(axR, (6.90, 4.23), (6.90, 4.72), color="#3730a3")
    axR.text(7.05, 4.47, "each d", ha="left", va="center", fontsize=6.3, color="#3730a3")

    draw_box(
        axR,
        0.45,
        5.68,
        4.10,
        0.65,
        "Staged-Gate (Block-Centered)\nPer-Depth Exit p_d",
        "#f3e8ff",
        "#7e22ce",
        lw=1.05,
        fs=6.7,
        bold=True,
    )
    draw_box(
        axR,
        4.85,
        5.68,
        3.95,
        0.65,
        "LM Head + Prefix-Parallel\n/ Spec-Left1 Decoding",
        "#fef3c7",
        "#d97706",
        lw=1.05,
        fs=6.7,
        bold=True,
    )
    draw_arrow(axR, (5.50, 5.34), (3.20, 5.68), color="#7e22ce", lw=1.1)
    draw_arrow(axR, (6.85, 5.34), (6.85, 5.68), color="#d97706", lw=1.1)

    # Compact legend strip at bottom of figure
    fig.text(
        0.50,
        0.015,
        "Solid arrows: forward activations / KV reads    |    Dashed red arrow: end-to-end training gradient flow into Shared Prefix KV",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color="#334155",
    )

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig1_architecture.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
