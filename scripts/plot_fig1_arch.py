"""Generate Fig. 1: Base-LDLM vs. SPL-DLM architecture and shared-prefix KV gradient flow."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc, ec="#2c3e50", lw=1.1, fs=7.5, bold=False, tc="#1a1a1a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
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
        zorder=4,
    )


def draw_arrow(ax, p1, p2, color="#34495e", lw=1.1, ls="-", rad=0.0, ms=9, zorder=5):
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
        1, 2, figsize=(7.16, 3.05), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.04, wspace=0.06)

    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.4)
        ax.axis("off")

    # Panel borders
    for ax, title, bg in [
        (axL, "(a) Base-LDLM (Full-Layer Loop, Per-Depth Prefix KV)", "#fafbfc"),
        (axR, "(b) SPL-DLM (Mid-Layer Loop + Training-Time Shared Prefix KV)", "#f7fbff"),
    ]:
        panel = FancyBboxPatch(
            (0.12, 0.12),
            9.76,
            6.16,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=bg,
            edgecolor="#cfd8dc",
            linewidth=1.0,
            zorder=0,
        )
        ax.add_patch(panel)
        ax.text(
            5.0,
            6.52,
            title,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1f2d3d",
        )

    # =========================================================
    # Left Panel: Base-LDLM
    # =========================================================
    draw_box(axL, 0.7, 0.45, 3.6, 0.62, "Clean Prefix Tokens", "#e3f2fd", "#1e88e5", fs=7.3, bold=True)
    draw_box(axL, 5.1, 0.45, 3.9, 0.62, "Noisy [MASK] Block", "#fff3e0", "#fb8c00", fs=7.3, bold=True)

    # Full-layer stack box
    draw_box(
        axL,
        0.7,
        2.15,
        8.3,
        1.55,
        "All Transformer Layers [0, L)\nLooped Jointly for d = 1, ..., D\n(No Prelude / Coda Isolation)",
        "#eceff1",
        "#546e7a",
        lw=1.3,
        fs=7.6,
        bold=True,
    )

    # Inputs up to full stack
    draw_arrow(axL, (2.5, 1.07), (2.5, 2.15), color="#1e88e5", lw=1.2)
    draw_arrow(axL, (7.05, 1.07), (7.05, 2.15), color="#fb8c00", lw=1.2)

    # Per-depth KV caches on top-left
    draw_box(
        axL,
        0.55,
        4.35,
        4.65,
        1.45,
        "Per-Depth Prefix KV Caches\n"
        r"$(K_{\mathrm{pre}}^{(1)}, V_{\mathrm{pre}}^{(1)})\,\ldots\,(K_{\mathrm{pre}}^{(D)}, V_{\mathrm{pre}}^{(D)})$"
        "\nO(D) Memory & D× Prefill",
        "#ffebee",
        "#c62828",
        lw=1.2,
        fs=6.8,
        bold=True,
        tc="#b71c1c",
    )

    # Output + Seq Gate on top-right
    draw_box(
        axL,
        5.55,
        4.55,
        3.45,
        1.25,
        "LM Head + Seq-Level Gate\n(Fixed d=4; Gate Collapse\n& Extrapolation Drift)",
        "#f3e5f5",
        "#6a1b9a",
        lw=1.1,
        fs=6.8,
    )

    draw_arrow(axL, (2.8, 3.70), (2.8, 4.35), color="#c62828", lw=1.2)
    draw_arrow(axL, (7.25, 3.70), (7.25, 4.55), color="#546e7a", lw=1.2)

    # Self-loop arrow on right side of full stack
    draw_arrow(axL, (9.0, 3.35), (9.0, 2.50), color="#d84315", lw=1.3, rad=-0.75)
    axL.text(9.42, 2.92, "×D", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#d84315")

    # =========================================================
    # Right Panel: SPL-DLM
    # =========================================================
    # Inputs
    draw_box(axR, 0.5, 0.42, 3.2, 0.58, "Clean Prefix Tokens", "#e3f2fd", "#1e88e5", fs=7.2, bold=True)
    draw_box(axR, 5.2, 0.42, 3.6, 0.58, "Noisy [MASK] Block", "#fff3e0", "#fb8c00", fs=7.2, bold=True)

    # Prelude (unlooped)
    draw_box(
        axR,
        0.5,
        1.32,
        8.3,
        0.62,
        "Prelude Layers [0, p)   (Executed Once — Protects Token Embeddings)",
        "#e8f5e9",
        "#2e7d32",
        lw=1.1,
        fs=7.1,
        bold=True,
    )
    draw_arrow(axR, (2.1, 1.00), (2.1, 1.32), color="#1e88e5", lw=1.15)
    draw_arrow(axR, (7.0, 1.00), (7.0, 1.32), color="#fb8c00", lw=1.15)

    # Shared Prefix KV Cache (d=0) on left
    draw_box(
        axR,
        0.5,
        2.62,
        3.55,
        1.52,
        "Shared Prefix KV (d=0)\n"
        r"$(K_{\mathrm{pre}}^{(0)}, V_{\mathrm{pre}}^{(0)})$"
        "\nSingle-Pass Prefill: O(1) KV\n(−75% Mem, 4× Prefill)",
        "#e0f2f1",
        "#00695c",
        lw=1.35,
        fs=6.8,
        bold=True,
        tc="#004d40",
    )

    # Mid-Layer Core Loop on right
    draw_box(
        axR,
        5.0,
        2.52,
        3.8,
        1.72,
        "Mid-Layer Core Loop [p, L−c)\nNoisy Block Only for d = 1..D\nRandDepth D ~ U{2..6}\n"
        r"Attends to $(K_{\mathrm{pre}}^{(0)}, V_{\mathrm{pre}}^{(0)})$",
        "#e8eaf6",
        "#283593",
        lw=1.35,
        fs=6.8,
        bold=True,
        tc="#1a237e",
    )

    # Arrows from Prelude
    draw_arrow(axR, (2.1, 1.94), (2.1, 2.62), color="#00695c", lw=1.2)
    axR.text(1.92, 2.26, "d=0 once", ha="right", va="center", fontsize=6.5, color="#00695c", fontweight="bold")
    draw_arrow(axR, (7.0, 1.94), (7.0, 2.52), color="#283593", lw=1.2)

    # Forward attention read: Shared KV -> Mid-Layer Core Loop
    draw_arrow(axR, (4.05, 3.62), (5.0, 3.62), color="#00695c", lw=1.35)
    axR.text(4.52, 3.85, "read KV", ha="center", va="bottom", fontsize=6.5, color="#00695c", fontweight="bold")

    # Backward gradient flow: Mid-Layer Core Loop -> Shared KV (dashed crimson)
    draw_arrow(axR, (5.0, 3.05), (4.05, 3.05), color="#c62828", lw=1.35, ls="--")
    axR.text(4.52, 2.86, "grad flow", ha="center", va="top", fontsize=6.5, color="#c62828", fontweight="bold")

    # Self-loop arrow on right of Mid-Layer Core Loop
    draw_arrow(axR, (8.80, 3.85), (8.80, 2.90), color="#283593", lw=1.3, rad=-0.85)
    axR.text(9.35, 3.38, "×D", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#283593")

    # Coda (unlooped)
    draw_box(
        axR,
        0.5,
        4.60,
        8.3,
        0.58,
        "Coda Layers [L−c, L)   (Executed Once — Stabilizes Output Logits)",
        "#e8f5e9",
        "#2e7d32",
        lw=1.1,
        fs=7.1,
        bold=True,
    )
    draw_arrow(axR, (6.9, 4.24), (6.9, 4.60), color="#283593", lw=1.2)

    # Top row: Staged-Gate + Prefix-Parallel Decoding
    draw_box(
        axR,
        0.5,
        5.46,
        4.0,
        0.64,
        "Staged-Gate (Block-Centered)",
        "#ede7f6",
        "#512da8",
        lw=1.1,
        fs=7.1,
        bold=True,
    )
    draw_box(
        axR,
        4.8,
        5.46,
        4.0,
        0.64,
        "L2R Prefix-Parallel / Spec-Left1",
        "#fff8e1",
        "#ef6c00",
        lw=1.1,
        fs=7.1,
        bold=True,
    )
    draw_arrow(axR, (2.5, 5.18), (2.5, 5.46), color="#512da8", lw=1.15)
    draw_arrow(axR, (6.8, 5.18), (6.8, 5.46), color="#ef6c00", lw=1.15)

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig1_architecture.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
