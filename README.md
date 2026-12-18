# SPL-DLM: Stabilizing Looped Block Diffusion Language Models via Mid-Layer Recurrence and Shared Prefix Caching

Target venue: **IJCNN 2027** (IEEE 2-column conference format, 6 pages including references, double-blind).

## Repository Layout

```text
spl-dlm-ijcnn2027/
├── main.tex                     # IEEEtran conference manuscript (double-blind)
├── references.bib               # BibTeX bibliography
├── Makefile                     # Reproducible figure generation and LaTeX build
├── scripts/
│   ├── plot_fig1_arch.py        # Fig. 1: Base-LDLM vs. SPL-DLM architecture & shared prefix KV flow
│   └── plot_fig2_extrap_sys.py  # Fig. 2: d=1..12 depth extrapolation & 4K KV/Prefill efficiency
└── figures/
    ├── fig1_architecture.pdf    # Vector PDF included in main.tex
    ├── fig1_architecture.png    # High-DPI preview
    ├── fig2_extrap_sys.pdf      # Vector PDF included in main.tex
    └── fig2_extrap_sys.png      # High-DPI preview
```

## Building

### Overleaf (Recommended)
Upload `main.tex`, `references.bib`, and `figures/*.pdf` (or import this git repository directly into Overleaf), and compile with **pdfLaTeX** (`IEEEtran` is pre-installed on Overleaf).

### Local Build
```bash
# 1. Regenerate figures (requires Python 3 + matplotlib + numpy)
make figures

# 2. Compile PDF (requires TeX Live / MiKTeX with IEEEtran)
make pdf
```
