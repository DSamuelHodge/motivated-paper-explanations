# Motivated Paper Explanations

A structured repository of ML, numerical analysis, and systems paper analyses built with the **Motivated Explanation Templates (v1)**—reverse-engineering finished papers into the strategic forks, dead ends, representation shifts, and failure-mode audits that make the winning design feel inevitable.

## Repository Layout

Papers are stored chronologically by **publication year and month** under `analyses/YYYY/MM/`, and cross-indexed by research category in [`categories/README.md`](categories/README.md).

```text
motivated-paper-explanations/
├── README.md
├── templates/
│   └── v1/
│       └── motivated_explanation_templates_v1.md   # Templates A, B, C (Domain-Agnostic Edition)
├── categories/
│   └── README.md                                   # Category taxonomy & cross-index
└── analyses/
    └── 2026/
        ├── 10/
        │   └── 2610.31642_fix-for-softmax-and-cross-entropy.md
        └── 12/
            ├── 2612.34793_low-precision-exact-in-expectation.md
            └── certsplash_support-summary-decoupling.md
```

## Timeline Index

| Year / Month | ID / Repo | Paper | Authors | Primary Category | Tags | Template |
|---|---|---|---|---|---|---|
| **2026 / 12** | [`certsplash`](https://github.com/DSamuelHodge/certsplash) | [Support–Summary Decoupling in $\alpha$-Entmax Attention (CertSplash)](analyses/2026/12/certsplash_support-summary-decoupling.md) | Derrick Hodge | Attention Mechanisms & Sparse/Paged Kernels | `triton`, `entmax`, `flash-attention`, `paged-kv`, `int8`, `roofline` | v1 |
| **2026 / 12** | [`2612.34793v1`](https://arxiv.org/abs/2612.34793) | [Large Scale, Low Precision Neural Networks Can Be Exact in Expectation](analyses/2026/12/2612.34793_low-precision-exact-in-expectation.md) | Beuzeville, Latz, Higham | Numerical Analysis & Low-Precision Arithmetic | `math.NA`, `stochastic-rounding`, `low-precision`, `relu`, `unbiasedness` | v1 |
| **2026 / 10** | [`2610.31642v3`](https://arxiv.org/abs/2610.31642) | [A Fix for Softmax and Cross-Entropy](analyses/2026/10/2610.31642_fix-for-softmax-and-cross-entropy.md) | Barron, Gnanapragasam, Tschannen | Numerical Stability & Loss Primitives | `cs.LG`, `floating-point`, `softmax`, `cross-entropy`, `grokking`, `distillation` | v1 |

## Categories

See [`categories/README.md`](categories/README.md) for the full taxonomy and cross-paper connections:

- **Numerical Analysis & Low-Precision Arithmetic** (1 paper)
- **Numerical Stability & Loss Primitives** (1 paper)
- **Attention Mechanisms & Sparse/Paged Kernels** (1 paper)
- **Optimization & Manifold Geometry** *(planned)*

## Templates

- [**Motivated Explanation Templates v1 (Domain-Agnostic Edition)**](templates/v1/motivated_explanation_templates_v1.md)
  - **Template A:** Full document skeleton (`Abstract & Ground Rules` → `Prior Art` → `Forks` → `Sensitivity & Failure Modes` → `Prototypes` → `Final Assembly` → `Error Log`)
  - **Template B:** Modular fork-in-the-road decision block (`[WIN]` / `[DEAD END]` / `[REVISED]`)
  - **Template C:** Provenance & AI-disclosure boundaries

## Adding a New Paper Analysis

1. Determine the paper's publication **year** and **month** (e.g., `2026/12`).
2. Copy the structure from [`templates/v1/motivated_explanation_templates_v1.md`](templates/v1/motivated_explanation_templates_v1.md).
3. Save the file as:
   ```text
   analyses/<YYYY>/<MM>/<arxiv-id>_<short-kebab-slug>.md
   ```
4. Add a row to the **Timeline Index** in this `README.md` and to the matching section(s) in [`categories/README.md`](categories/README.md).
5. Avoid committing local `file:///` links—reference the arXiv URL and relative repo path to the template version used.
