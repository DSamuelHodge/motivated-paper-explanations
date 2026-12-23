# Paper Categories & Taxonomy

Cross-index of every paper analyzed in this repository, grouped by technical theme. Chronological files live under [`analyses/YYYY/MM/`](../analyses/).

---

## 1. Numerical Analysis & Low-Precision Arithmetic

Focus: rounding error models, probabilistic/stochastic rounding, finite-precision variance bounds, and unbiased neural network evaluation at scale.

| Date | Paper | Key Insight | Analysis |
|---|---|---|---|
| 2026-12 | **Large Scale, Low Precision Neural Networks Can Be Exact in Expectation** (Beuzeville, Latz, & Higham, [`arXiv:2612.34793v1`](https://arxiv.org/abs/2612.34793), `math.NA`) | Under mode 1 stochastic rounding, feedforward ReLU networks achieve $\mathbb{E}[\hat{y}] = F(x)$ even at $n \approx 10^{12}$ operations when preactivations stay away from zero, bypassing the vacuous $O(\sqrt{n}\,u)$ bound. | [Read analysis](../analyses/2026/12/2612.34793_low-precision-exact-in-expectation.md) |

---

## 2. Numerical Stability & Loss Primitives

Focus: exact algebraic reformulations, IEEE floating-point cliffs, autodiff backward-pass bugs, and loss/activation invariants.

| Date | Paper | Key Insight | Analysis |
|---|---|---|---|
| 2026-10 | **A Fix for Softmax and Cross-Entropy** (Barron, Gnanapragasam, & Tschannen, [`arXiv:2610.31642v3`](https://arxiv.org/abs/2610.31642), `cs.LG`) | Replaces shift-by-max `1 + e^{-m}` and `q - p` with `log1p`/`expm1` formulas that isolate the dominant logit as exact `0.0`, eliminating Softmax Collapse and Softmax Cancellation at native precision and exposing the AdamW margin equilibrium $m^\star(\epsilon) \approx \log(1/\epsilon)$. | [Read analysis](../analyses/2026/10/2610.31642_fix-for-softmax-and-cross-entropy.md) |

---

## 3. Attention Mechanisms & Sparse/Paged Kernels

Focus: exact and sparse attention kernels, GPU roofline modeling, paged KV-cache decoding, and certified low-bit interval filtering.

| Date | Paper | Key Insight | Analysis |
|---|---|---|---|
| 2026-12 | **Support–Summary Decoupling in $\alpha$-Entmax Attention: Exact Unified Flash Kernels for Training, Prefill, and Decode** (Hodge, [`certsplash`](https://github.com/DSamuelHodge/certsplash), draft) | Real post-RoPE (and oracle pre-RoPE) page bounds visit 93%–100% of pages while true $\alpha=1.5$ entmax support stays ultra-sparse (median 3 tokens / 16K). Exploiting exact `K`-only Split-K scanning, 1-pass compact histograms, and Mean-Centered Hadamard Certified Exact-Q8 breaks below both `SDPA(K, V)` and Shared-KV `SDPA(K, K)` (`1.99×–2.53×` / `1.02×–1.31×`) with `0/848` real-LLM fallbacks. | [Read analysis](../analyses/2026/12/certsplash_support-summary-decoupling.md) |

---

## Cross-Paper Connection: Two Ways to Beat the Unit Roundoff Cliff

Both numerical papers attack the same underlying enemy—**biased finite-precision rounding hitting unit roundoff $u_d$**—via complementary mechanisms:

- **Stochastic rounding (`2612.34793v1`):** Randomizes rounding to make *linear accumulations* **exact in expectation** ($\mathbb{E}[\hat{y}] = F(x)$) without increasing bit width. Fails when a nonlinearity's kink (like ReLU at `0`) is crossed.
- **Algebraic reparameterization (`2610.31642v3`):** Rewrites nonlinear primitives (`log_softmax`, `cross_entropy`, `soft_target_cross_entropy`) with `log1p`/`expm1` so they are **exact on every single pass**, avoiding Jensen bias on `log`/`1/x` and keeping $\sum_k g_k = 0$ down to exponent underflow.
- **Certified interval arithmetic (`certsplash`):** Extends the same numerical-soundness mindset to INT8 Tensor-Core KV scanning by folding quantization residuals and norm-based FP32 cancellation slack (`Q_MU_SLACK`) into a provable upper bound $\delta$, keeping candidate filtering exact within FP16/FP32 rounding.

---

## Reserved Future Categories

- **Optimization & Manifold Geometry** *(e.g., Muon, Stiefel manifold optimizers, Polar Express, Kähler/Hessian geometry)*
