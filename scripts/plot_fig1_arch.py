"""Generate Fig. 1: Base-LDLM vs. SPL-DLM architecture and shared-prefix KV gradient flow."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc, ec="#334155", lw=1.05, fs=7.0, bold=False, tc="#0f172a"):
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
        linespacing=1.20,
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
        1, 2, figsize=(7.16, 3.30), gridspec_kw={"width_ratios": [1.0, 1.42]}
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.05)

    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.9)
        ax.axis("off")

    # Background panels with clean non-colliding titles
    for ax, title, bg in [
        (axL, "(a) Base-LDLM (Full-Layer Loop)", "#f8fafc"),
        (axR, "(b) SPL-DLM (Mid-Layer Loop + Shared Prefix KV)", "#f8fbff"),
    ]:
        panel = FancyBboxPatch(
            (0.14, 0.14),
            9.72,
            6.62,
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
    draw_box(axL, 0.50, 0.42, 3.45, 0.65, "Clean Prefix", "#e0f2fe", "#0284c7", fs=7.0, bold=True)
    draw_box(axL, 4.35, 0.42, 4.25, 0.65, "Noisy [MASK] Block", "#ffedd5", "#ea580c", fs=6.9, bold=True)

    # Full-layer stack (narrower on right so loop arc & xD have clean margin)
    draw_box(
        axL,
        0.50,
        2.02,
        8.10,
        1.52,
        "All Layers [0, L) Looped Jointly\nfor d = 1, ..., D  (Prefix + Block)",
        "#f1f5f9",
        "#475569",
        lw=1.25,
        fs=7.2,
        bold=True,
    )
    draw_arrow(axL, (2.30, 1.07), (2.30, 2.02), color="#0284c7")
    draw_arrow(axL, (6.68, 1.07), (6.68, 2.02), color="#ea580c")

    # Loop arc + xD well separated inside right margin
    draw_arrow(axL, (8.65, 3.22), (8.65, 2.34), color="#b91c1c", lw=1.25, rad=-0.55)
    axL.text(9.40, 2.78, "×D", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#b91c1c")

    # Per-depth KV cache (split complexity onto two short lines so zero overflow)
    draw_box(
        axL,
        0.50,
        4.62,
        4.30,
        1.70,
        "Per-Depth Prefix KV\n"
        r"$\{(K_{\mathrm{pre}}^{(d)}, V_{\mathrm{pre}}^{(d)})\}_{d=1}^{D}$"
        "\nO(D) Memory\nD× Prefill",
        "#fef2f2",
        "#dc2626",
        lw=1.2,
        fs=6.6,
        bold=True,
        tc="#991b1b",
    )
    draw_arrow(axL, (2.00, 3.54), (2.00, 4.62), color="#dc2626", lw=1.15)
    axL.text(1.82, 4.08, "write", ha="right", va="center", fontsize=6.4, color="#dc2626")
    draw_arrow(axL, (3.05, 4.62), (3.05, 3.54), color="#475569", lw=1.15)
    axL.text(3.22, 4.08, "read d", ha="left", va="center", fontsize=6.4, color="#475569")

    # Output head + sequence-level gate
    draw_box(
        axL,
        5.15,
        4.62,
        3.95,
        1.70,
        "LM Head + Exit Gate\n(Per-Depth Readout)\nSeq-Level Credit",
        "#f3e8ff",
        "#7e22ce",
        lw=1.1,
        fs=6.6,
    )
    draw_arrow(axL, (6.90, 3.54), (6.90, 4.62), color="#475569", lw=1.15)

    # =========================================================
    # Panel (b): SPL-DLM
    # =========================================================
    draw_box(axR, 0.42, 0.38, 3.20, 0.58, "Clean Prefix", "#e0f2fe", "#0284c7", fs=7.1, bold=True)
    draw_box(axR, 5.20, 0.38, 3.55, 0.58, "Noisy [MASK] Block", "#ffedd5", "#ea580c", fs=7.1, bold=True)

    # Prelude (unlooped)
    draw_box(
        axR,
        0.42,
        1.26,
        8.33,
        0.56,
        "Prelude [0, p)   (Executed Once)",
        "#e0f2fe",
        "#0369a1",
        lw=1.05,
        fs=7.0,
        bold=True,
    )
    draw_arrow(axR, (2.02, 0.96), (2.02, 1.26), color="#0284c7")
    draw_arrow(axR, (6.98, 0.96), (6.98, 1.26), color="#ea580c")

    # Prefix d=0 Core pass -> Shared Prefix KV
    draw_box(
        axR,
        0.42,
        2.20,
        3.20,
        0.74,
        "Core [p, L−c) (d=0)\nSingle-Pass Prefill",
        "#e0e7ff",
        "#3730a3",
        lw=1.1,
        fs=6.5,
        bold=True,
    )
    draw_arrow(axR, (2.02, 1.82), (2.02, 2.20), color="#0369a1")

    draw_box(
        axR,
        0.42,
        3.38,
        3.20,
        1.14,
        "Shared Prefix KV\n"
        r"$(K_{\mathrm{pre}}^{(0)}, V_{\mathrm{pre}}^{(0)})$"
        "\nO(1) Prefix KV",
        "#ccfbf1",
        "#0f766e",
        lw=1.3,
        fs=6.6,
        bold=True,
        tc="#115e59",
    )
    draw_arrow(axR, (2.02, 2.94), (2.02, 3.38), color="#0f766e")

    # Mid-Layer Core Loop for Noisy Block (generous corridor on left & margin on right)
    draw_box(
        axR,
        5.22,
        2.44,
        3.53,
        1.76,
        "Core Loop [p, L−c)\nNoisy Block (d = 1..D)\nAttends to Shared KV",
        "#e0e7ff",
        "#3730a3",
        lw=1.3,
        fs=6.6,
        bold=True,
        tc="#1e1b4b",
    )
    draw_arrow(axR, (6.98, 1.82), (6.98, 2.44), color="#3730a3")

    # Loop arc + xD well separated on right of Core Loop
    draw_arrow(axR, (8.80, 3.78), (8.80, 2.86), color="#3730a3", lw=1.25, rad=-0.55)
    axR.text(9.45, 3.32, "×D", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#3730a3")

    # Wide corridor (3.62 -> 5.22, width 1.60) for read KV & grad (train)
    draw_arrow(axR, (3.64, 3.86), (5.20, 3.86), color="#0f766e", lw=1.3)
    axR.text(4.42, 4.02, "read KV", ha="center", va="bottom", fontsize=6.2, color="#0f766e", fontweight="bold")
    draw_arrow(axR, (5.20, 3.48), (3.64, 3.48), color="#dc2626", lw=1.3, ls="--")
    axR.text(4.42, 3.34, "grad\n(train)", ha="center", va="top", fontsize=6.1, color="#dc2626", fontweight="bold", linespacing=1.08)

    # Readout-only Coda (2 lines so zero horizontal overflow)
    draw_box(
        axR,
        4.75,
        4.66,
        4.10,
        0.72,
        "Coda [L−c, L)\n(Readout-Only; No Feedback)",
        "#e0f2fe",
        "#0369a1",
        lw=1.05,
        fs=6.5,
        bold=True,
    )
    draw_arrow(axR, (6.98, 4.20), (6.98, 4.66), color="#3730a3")
    axR.text(7.14, 4.43, "each d", ha="left", va="center", fontsize=6.2, color="#3730a3")

    # Top row: Staged-Gate (h_d / pi_d) + LM Head / Decoder
    draw_box(
        axR,
        0.42,
        5.74,
        4.10,
        0.74,
        "Staged-Gate (Block-Centered)\n"
        r"Per-Depth Exit $h_d / \pi_d$",
        "#f3e8ff",
        "#7e22ce",
        lw=1.05,
        fs=6.5,
        bold=True,
    )
    draw_box(
        axR,
        4.82,
        5.74,
        4.03,
        0.74,
        "LM Head + Prefix-Parallel\n/ Spec-Left1 Decoding",
        "#fef3c7",
        "#d97706",
        lw=1.05,
        fs=6.5,
        bold=True,
    )
    draw_arrow(axR, (5.65, 5.38), (3.15, 5.74), color="#7e22ce", lw=1.1)
    draw_arrow(axR, (6.98, 5.38), (6.98, 5.74), color="#d97706", lw=1.1)

    # Compact legend strip at bottom
    fig.text(
        0.50,
        0.014,
        "Solid arrows: forward activations / KV reads    |    Dashed red arrow: end-to-end training gradient flow into Shared Prefix KV",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#334155",
    )

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig1_architecture.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
