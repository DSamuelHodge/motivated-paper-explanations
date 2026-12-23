# A Motivated Explanation & Assessment of *CertSplash*

## Abstract & Ground Rules
- **Target outcome:** Reconstruct the strategic decisions, dead ends, and tightening steps behind **CertSplash**—a unified Triton library for exact $\alpha$-entmax prefill/training, paged KV-cache decode, and 1D entmax—and assess the current drafted manuscript (`DSamuelHodge/paper-writing-templates/papers/certsplash/paper.md`) against its post-v0.4 Round 1–4 verification audit.
- **Format goal:** Guided stroll through *why* each design choice was forced by geometry, hardware rooflines, and numerical stability—not a flat feature summary.
- **Decision tagging:**
  - **[WIN]** = choice that advances directly toward the final design.
  - **[DEAD END]** = natural candidate that fails; kept deliberately to show what it rules out.
  - **[REVISED]** = workable starting choice that needed tightening after auditing or profiling.
- **Scope note:** Mathematical proofs of Propositions 1–2 and full benchmark tables live in `papers/certsplash/paper.md` and `docs/PAPER_REVISION_NOTES.md`. This document focuses on the *motivated arc* and *draft readiness*.
- **Provenance & AI Disclosure:** See Template C at the end.

---

## 1. Prior Art, Constraints & Exclusion Zones

- **Known successes / established patterns:**
  - Continuous $\alpha$-entmax ($\alpha > 1$) projects logits onto the probability simplex with exact zeros and a closed-form implicit Jacobian $w_i = \mathbf{1}[p_i > 0]\,p_i^{2-\alpha}$.
  - IO-aware tiled attention (FlashAttention-2), sequence-split decode (Flash-Decoding), and paged KV caches (vLLM) define the modern GPU baseline.
- **Hard constraints & exclusion zones:**
  - **HBM-bandwidth ceiling at $B = 1$ decode:** On an NVIDIA L4 (48 MB L2, ~300 GB/s HBM2e), any exact decode kernel that reads 100% of `K` and 100% of `V` cannot beat FlashDecoding SDPA. Any comparison that does not flush L2 ($\ge 2.5\times$ L2 capacity) is invalidated by asymmetric cache residency (`33.6 MB` `K`-only fits in 48 MB L2 at 16K while `67.1 MB` `K+V` spills).
  - **Unadapted softmax-trained weights:** $\alpha$-entmax is a *different operator* than softmax. Dropping $\alpha \ge 1.25$ into unadapted `Qwen2.5-1.5B` raises prose PPL from `3.15` to `5.77` (`cos = 0.59–0.76`). Production deployment requires entmax pretraining or CPT.
  - **Zero-sync CUDA-Graph capture:** Host-syncing boolean indexing inside `append()` breaks graph capture.
- **Partial precedents (and exact gaps):**
  - **AdaSplash-2** (training/prefill): splits $\tau$-finding into 3–4 full dense $O(N^2)$ `QK^T` passes, keeps a 32 KB per-block `uint64` histogram that collapses to 4 bins at $N \ge 16\text{K}$, computes backward `out2` even under `no_grad`, and statically unrolls `N_INT32s` into >3-minute `D=128` compile stalls.
  - **EntmaxKV** (paged decode): relies on Quest-style per-page min/max boxes or Gaussian moments across 14–54 launches per token, loads KV redundantly per query head in GQA, and returns uncertified approximations (errors up to `4.43` / `3.77` on `Qwen2.5` L14).
  - **TriAttention** (lossy pre-RoPE eviction): targets VRAM capacity via per-head pre-RoPE query centers, but suffers severe deep-layer $\alpha = 1.5$ entmax errors (`7.39` on `Qwen2.5`, `26.33` on `Qwen3-1.7B`, and 10 zero-recall layers on `DeepSeek-R1-Distill-Qwen-1.5B`).
- **Still open (future work & final GPU sanity check):**
  - **Live GPU sanity check for `Q_MU_SLACK` (`certsplash` `862f69a`):** `decode_attn.py` passed `py_compile`, and a quick `git pull && python benchmarks/bench_cert_q8.py` on L4 Colab will confirm the new `Q_MU_SLACK` kernel argument on GPU.
  - **Unmeasured hardware / model axes:** Multi-GPU, A100/H100 (where higher HBM bandwidth could expose Launch-2 overhead more sharply than L4), lossy FP8/INT8 KV-cache baselines (e.g., FlashInfer FP8/INT8), and $D = 128$ native entmax-trained LLMs remain open (all documented honestly in `paper.md` §7).

---

## 2. Fork: High-Level Strategy or Framing?

### Fork: Accelerate Entmax via Page Summaries or via True Support Sparsity?
- **Context:** Real post-RoPE LLM keys violate the spatial clustering assumptions used in synthetic benchmarks.
- **Candidate A:** Tighten page-level geometric summaries (Box, Sphere, 2D Rotary-Pair, or even oracle pre-RoPE trigonometric+sphere bounds) — **[DEAD END]**. Fails because on real `Qwen2.5-1.5B` at $S = 16\text{K}, P = 16$, post-RoPE bounds visit **93.0%–100.0%** of pages, and even oracle pre-RoPE bounds visit **99.86%–100.00%** on mid-to-deep layers (`L2, L14, L21, L25, L27`) because intra-page semantic dispersion dominates ($R^{\text{pre}}/R^{\text{post}} = 0.987\text{–}0.993$). *Kept because it reveals the paper's central discovery: **Post-RoPE Support–Summary Decoupling**.*
- **Candidate B:** Accept that `K` must be scanned exactly on real post-RoPE LLMs, and exploit the *extreme sparsity of the true support* (median 3 active decode tokens out of 16,384; 8.2%–24.5% active $64 \times 64$ causal tiles) to skip `V` reads in decode and skip backward tiles in training — **[WIN]**. Turns a geometric failure into a clean roofline win (~1.5×–1.6× decode vs. FlashDecoding/FlashInfer; 1.36×–1.81× training vs. FA-2 SDPA at 8K–16K).
- **Unresolved Debt:** Under **Shared-KV ($K = V$)**, dense Softmax reuses `K` in SRAM as `V` for free—hitting the exact same `1 B_K` HBM floor as `CS-Exact(FP16)`! That pushes the HBM bottleneck one level deeper (solved later in Round 4 by `exact_q8` reading `0.5 B_K`).

---

## 3. Fork: Representation & Level of Abstraction?

### Fork: Raw Logits vs. Scaled-Logit Gauge, and Static vs. Runtime Tile Loops?
- **Context:** General $\alpha \in (1, 2]$ introduces $(\alpha - 1)$ factors inside both root-finding and threshold bounds, while Triton autotune bloat kills `D=128` compile times.
- **Candidate A:** Raw logits $s_i = q^\top k_i / \sqrt{d}$ with FP16 pre-scaled queries `q * scale_z` — **[REVISED]**. Pre-multiplying `q` by `scale_z = (alpha - 1) / sqrt(d)` in FP16 risks subnormal/precision loss when $\alpha \to 1$ (e.g., $\alpha = 1.1$). Tightened by computing `tl.dot(q_in, tl.trans(k))` first and applying `scale_z` in **FP32 post-dot**.
- **Candidate B:** Scaled-logit gauge $z_i = (\alpha - 1) s_i$, $\gamma = 1/(\alpha - 1)$ — **[WIN]**. Converts $\alpha$-entmax into the factor-free form $p_i(\tau) = [z_i - \tau]_+^\gamma$ and makes the candidate window universally `z_i > z_max - 1` for **all** $\alpha > 1$ (confirmed exact in Round 1.1; the earlier worry about `max - 1` was notational only).
- **Unresolved Debt:** Requires clearly labeling units ($z$ vs. $s$) in `paper.md` so readers do not confuse `z_max - 1` with raw logit distance $1/(\alpha - 1)$.

---

## 4. Fork: Reformulating the Goal Into a Testable Target?

The paper converts "exact, fast, general $\alpha$-entmax" into two local, provable mathematical criteria and one normalized hardware metric:
1. **Universal Candidate Superset (Proposition 1):** $z_{\max} - 1 \le \tau^* \le z_{\max} - N^{1-\alpha}$, so $\operatorname{supp}(p^*) \subseteq \{i : z_i > z_{\max} - 1\}$. Testable directly on controlled-logit tail regressions (`[0, -1.5, -1.5, -1.5, -20, ...]`) and FP64 oracle errors.
2. **Active-Set Support Pruning Certificate (Proposition 2):** For any evaluated block subset $\mathcal{C}$, $\tau^* \ge \tau_{\mathcal{C}} \ge \underline{\tau}_{\mathcal{C}}$. Any unvisited block with $(\alpha - 1) U(q, B_j) \le \underline{\tau}_{\mathcal{C}}$ is provably dead. Used both for opt-in prefill pruning *and* for the **split-max lower bound** in decode.
3. **Normalized against trivial blow-up (cheating checks):**
   - **L2-flush discipline:** 128 MB `zero_()` flush before every timed graph replay removes the fake $>2\times$ L2 advantage at 16K.
   - **Randomized needle $V$:** Constant `v = 3.0` on the needle page masked threshold-weight errors (`~0` error even for uniform weights). Randomizing to `v = 3.0 + N(0, 1.5^2)` (where uniform weights incur `0.148` error) prevents the benchmark from being gamed by support-only accuracy.
   - **FP64 oracle certification:** Analytic backward oracle is checked by `torch.autograd.gradcheck` (`eps=1e-6`) before trusting any kernel error table.
   - **Independent paged baseline:** Adding **FlashInfer 0.7.7** caught PyTorch SDPA's 26% dispatch anomaly at `B=16, 16K` (`5.316 ms` vs. flat `4.398 ms`).

---

## 5. Sensitivity, Stability & Failure-Mode Audit

Perturbing one assumption at a time exposed five real failure modes across Rounds 1–4:

| Perturbation | What Broke | Exact Fix |
|---|---|---|
| **Flatter logits near sparsemax** ($\sigma \in \{0.03, 0.10\}, \alpha \in \{1.9, 2.0\}$) | 6 fixed Halley steps failed to converge, spiking error to **`0.698`** at `S=64K`. | Upgraded all decode Halley loops to **early-exit safeguarded Halley (up to 12 steps)** (`abs_f <= 1e-6` or `t_hi - t_lo <= 1e-6`) $\to$ `<= 1.2e-4`. |
| **Heterogeneous batch lengths** (`seq_lens=[2053, 37, 1031]`) | Raw `torch.topk` selected `-inf` sentinel pages including `tail_page = 2`, double-counting it alongside `APPEND_TAIL=True` (**`0.387`** error). | Extracted `select_decode_pages()` masking sentinel/`>= tail_page` slots to `-1`, plus in-kernel defense-in-depth $\to$ `4.81e-4`. |
| **Extreme flat fallback** ($\sigma = 0.3, \alpha \in \{1.25, 1.5, 2.0\}$) | Uncompacted fallback rescanned all 65K scores per Halley step and looped over 4,096 pages (`+1.13–1.36 ms` flat penalty; `5.17 ms` at $\alpha = 1.25$). | **In-place compaction + 16-bin histogram warm-start + 16-row-batched `V` gather + single-`log2/exp2` generic moments** (plus Round-4 FMA $\beta \in \{4,5\}$ and `n_act > 1024` diffuse FP32 Split-K `V` dot). |
| **Real-LLM INT8 quantization** (Round 4 `exact_q8`) | Vanilla per-token INT8 broke on (1) channel outliers (`Qwen2.5 L15`, `entmax43-1B L0`) and (2) huge key-bias DC norms (`Qwen2.5 L0`: `32,768` candidates). | **Per-head mean-centering** ($\tilde{k}_j = k_j - \mu_{b,h}$, exact scalar bias $q \cdot \mu_{b,h}$) + **Sylvester Walsh-Hadamard rotation** $H = H_{\text{sign}}/\sqrt{D}$ $\to$ `Qwen2.5 L0` collapsed `32,768 -> 407` (**`0/848`** fallbacks). |
| **Capacity / graph replay** (`append_cache=True`) | Boolean indexing `phys[tok_idx == ps - 1]` triggered host syncs, breaking CUDA-Graph capture. | Fixed-grid `(B, H_kv)` fused `_paged_append_and_refresh_kernel` with `overflow_flag` + `sync_host(check_overflow=True)`. |

---

## 6. Prototypes & The Minimal Single-Step Problem

### Archetype Comparison
- **Extreme 1 (Clustered / NoPE Best Case):** Keys tightly cluster by page; Proposition 2 Box bounds prune **40.0%** of causal blocks in Pass 1 (48.5% ceiling at $N=2048$ with 16-block chunks) and **71.1%** of `bmask` tiles (`0.00e+00` pruned vs. unpruned in IEEE FP32).
- **Extreme 2 (Real Post-RoPE / Gaussian Unclustered):** Page bounds collapse to 93%–100% visitation; only true support sparsity survives.

### Single-Step Prototype Problem (Decode)
Given a single query $q \in \mathbb{R}^D$ and paged keys/values $(K, V)$ of length $S$, compute exact $\alpha$-entmax output $o$ while:
1. Reading `K` at most once per KV head (no $G\times$ GQA blow-up),
2. Reading `V` only for truly active tokens ($p_i > 0$),
3. Using zero persistent metadata (in `exact` mode) and zero host syncs.

### Fork: Eager vs. Lazy Split-Max Lower Bound?
- **Context:** Proposition 2 lets Launch 2 compute a tighter lower bound $\tau^*(\text{SPLIT\_MAX}) \le \tau^*$ in registers for free. Should it run unconditionally (**eager**) or only on `n_cand > 1024` overflow (**lazy**)?
- **Candidate A:** Lazy LB (Round 2) — **[DEAD END / REVISED]**. Zero prologue cost on non-overflowing heads, *but* leaves non-overflowing heads writing up to `1,018` / `989` Pass-1 candidates instead of `106` / `49`, and forces overflowing heads to pay a second `SCORES_BUF` scan (`+47–80 µs`).
- **Candidate B:** Eager LB (Round 3 default) — **[WIN]**. Beats lazy LB in *every* tested regime: peaked heads (`0.055` vs. `0.074 ms`), borderline heads (`0.081` vs. `0.161 ms` at $\sigma=1.0, \alpha=1.5$), and all 16 layers of `entmax43-1B` (`3.105` vs. `3.149 ms`, `-18 to -23 µs` on overflowing layers `L8/L11/L14`).

---

## 7. Wishlist, Composition & Final Assembly

### Constraint Wishlist (Pre-Round-4 vs. Round-4 Breakthrough)
| Property Needed | `CS-Exact (FP16)` (`paper.md` §6.3 / §6.7) | `CS-Exact-Q8` (Round 4 — integrated in `paper.md` §4.4 / §6.7) |
|---|---|---|
| Exactness (no truncation) | Yes (FP16/FP32 rounding) | Yes (`err_q8 == err_fp16` to 3 digits) |
| Beats `SDPA(K, V)` (`2 B_K`) | **1.5×–1.6×** | **1.99×–2.53×** |
| Beats Shared-KV `SDPA(K, K)` (`1 B_K`) | **No** (ties at `1 B_K` floor) | **Yes — 1.02×–1.31×** (`0.5 B_K` INT8 TC) |
| Extra VRAM for shadow cache | `0%` (`2.0 B_K` total) | `+25%` (`2.5 B_K`, or `1.5 B_K` w/ `shared_kv=True`) |
| Real-LLM fallbacks (`848` heads) | `0 / 848` (w/ eager LB) | `0 / 848` (w/ mean-center + Hadamard) |

### Perspective Shift (Round 4)
Recognizing that **Shared-KV ($K = V$) puts `SDPA(K, K)` on the exact same `1 B_K` HBM floor** forces the key question: *how do you read `< 1 B_K` without losing exactness?* The answer shifts from "exact FP16 scan" to **certified interval filtering in INT8**: read a `0.5 B_K` INT8 shadow cache via INT8×INT8 Tensor Cores with a provable Cauchy–Schwarz upper bound $z_{\text{hi}} = \hat{z} + \delta$, then re-score **only** survivors against exact FP16 `K_CACHE`.

### Assessment of Drafted `paper.md` Readiness (Post-Round-4 Sync)
1. **Rounds 1–4 are now fully integrated and pushed:** Both `certsplash` (`8c96d6d`, `862f69a`) and `paper-writing-templates` (`039df8b`, `d3a8b03`) contain Rounds 1–3 *and* Round 4 (**Shared-KV `1 B_K` roofline** `[Kayyam et al. 2026]`, **Mean-Centered Hadamard `exact_q8`**, and **diffuse FMA + `n_act <= 1024` Split-K `V` crossover**), plus the TurboQuant positioning line.
2. **All reviewer-defense items resolved:**
   - **Frozen $\mu_{b,h}$ & norm-based FP32 cancellation slack:** Verified in `kv_cache.py` (`k_qmean` computed once at `initialize()`) and `metadata.py` (`k_qres` / `k_qnorm` computed against FP16-rounded `scale_h`). Initially hardened with `1e-5 * |q_mu_z|` (`8c96d6d`), then tightened to the true norm-based bound **`Q_MU_SLACK = 2e-5 * scale_z * ||q||_2 * ||mu||_2`** (`862f69a`, precomputed outside Launch 1) to cover catastrophic cancellation even when $|q^\top \mu| \ll \|q\|_2 \|\mu\|_2$ up to $D = 256$.
   - **Shadow-cache VRAM & quantized baselines:** Explicitly accounts for `+25%` VRAM (`2.5 B_K` separate, `1.5 B_K` with `shared_kv=True`) and notes unbenchmarked lossy FP8/INT8 KV-cache baselines in §7.
   - **Table coherence & range harmonization:** Round-3 (`0.780–0.785 ms`, 64-CTA, `MAX_CAND=1024`) vs. Round-4 (`0.890 ms`, 256-CTA, `MAX_CAND=2048`) `CS-Exact(FP16)` numbers are explicitly reconciled via footnote, and the Abstract `SDPA(K, V)` speedup range is harmonized to **`1.99×–2.53×`** (`d3a8b03`).
   - **BF16 precision scope & citation hygiene:** Explicit FP16 (`c_16`) vs. BF16 caveat added to §2.1 and §7, and `arXiv:2606.04032` completed as `[Kayyam et al. 2026]` (*ICML* 2026) (`d3a8b03`).
3. **Only remaining pre-submission check:** Run `git pull && python benchmarks/bench_cert_q8.py` on the L4 Colab environment to verify the new `Q_MU_SLACK` kernel argument on GPU (`decode_attn.py` passed `py_compile` locally).

---

## 8. Error Log & Review Notes (Summary of Caught Bugs)
1. **Prefill pruning overclaim (`>80%`):** Measured reality at $N=2048$ is **40.0%** Pass-1 Box-bound pruned (48.5% ceiling) and **71.1%** `bmask` pruned. *Fixed in `paper.md`.*
2. **6-step Halley non-convergence:** Failed up to `0.698` error on flat sparsemax. *Fixed by 12-step early-exit Halley (`<= 1.2e-4`).*
3. **Heterogeneous `B > 1` `tail_page` duplication:** Caused `0.387` error in `topk` and `certified`. *Fixed by `select_decode_pages()` (`4.81e-4`).*
4. **Needle-in-a-Haystack constant `V = 3.0`:** Masked threshold-weight sensitivity. *Fixed by `v ~ 3.0 + N(0, 1.5^2)`.*
5. **Unconditional CUDA-Graph claim:** Narrowed honestly to `append_cache=True` only on Split-K `exact` (`live_pages > 32`) with preallocated `max_seq_len` + `sync_host()`.
6. **Vanilla INT8 `exact_q8` real-LLM failure:** Channel outliers + key-bias DC norms (`32,768` candidates on `Qwen2.5 L0`). *Fixed by mean-centering + Sylvester Hadamard (`407` max candidates, `0/848` fallbacks).*
7. **`q_mu_slack` cancellation bound tightening (`8c96d6d` → `862f69a`):** Replaced `1e-5 * |q_mu_z|` with the norm-based bound `2e-5 * scale_z * ||q||_2 * ||mu||_2` (`Q_MU_SLACK`) so catastrophic cancellation when $|q^\top \mu| \ll \|q\|_2 \|\mu\|_2$ stays covered.
8. **Abstract range & citation polish (`d3a8b03`):** Harmonized Abstract `exact_q8` range from `2.06×–2.53×` to `1.99×–2.53×` and completed the `arXiv:2606.04032` reference (`Kayyam et al., ICML 2026`).

---

### Template C: AI Disclosure & Reconstruction Note
- **Provenance boundary:** This motivated explanation is a retrospective reconstruction of the engineering and empirical path documented in `papers/certsplash/paper.md` and `docs/PAPER_REVISION_NOTES.md` (Rounds 1–4).
- **What was directly inspected:** `papers/certsplash/paper.md` (fetched verbatim from `DSamuelHodge/paper-writing-templates` and diff-verified at `039df8b`), `certsplash` commit `8c96d6d` (`decode_attn.py`, `kv_cache.py`, `metadata.py`, `README.md`, `docs/PAPER_REVISION_NOTES.md`), `arXiv:2606.04032` metadata, and [`templates/v1/motivated_explanation_templates_v1.md`](../../../templates/v1/motivated_explanation_templates_v1.md). Follow-up fixes `certsplash` `862f69a` and `paper-writing-templates` `d3a8b03` are reflected per the latest commit report (`Q_MU_SLACK` awaits a live L4 GPU run of `benchmarks/bench_cert_q8.py`).
- **Tooling used:** Antigravity drafted this structured assessment using Motivated Explanation Templates v1. Core technical claims, proofs, benchmark numbers, and final manuscript decisions belong to Derrick Hodge.
