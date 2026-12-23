# Motivated Explanation Templates (Domain-Agnostic Edition)

A standalone, copy-paste template kit for reverse-engineering opaque solutions, AI-generated outputs, dense technical systems, or finished proofs into clear, human-reusable explanations.

Use this kit whenever a final solution feels like a "rabbit pulled out of a hat"—and you want to reconstruct the strategic decisions, dead ends, and trade-offs that make the winning design feel inevitable in retrospect.

---

## How to Use This Kit

- **Template A** is the full document skeleton for writing a complete motivated explanation from scratch.
- **Template B** is the modular block to drop in at every major strategic decision point.
- **Template C** sets honest provenance boundaries when documenting reconstructed paths or AI-assisted work.
- **Cross-Domain Translation Table** shows how to instantiate each slot outside mathematics.

Leave the **Optional Domain Addendum** unused unless you are specifically writing a mathematical proof or constructive analysis.

---

## Template A: Domain-Agnostic "Motivated Explanation" Skeleton

```markdown
# A Motivated Explanation of [Solution / System / Result]

## Abstract & Ground Rules
- **Target outcome:** State plainly *what* the solution achieves or builds (not *how* it works yet).
- **Format goal:** Take a guided stroll, not a compressed sprint—prioritize why each choice was forced over brevity.
- **Decision tagging:**
  - **[WIN]** = choice that advances directly toward the final solution.
  - **[DEAD END]** = natural candidate that fails; kept deliberately to show what it rules out.
  - **[REVISED]** = workable starting choice that later needed tightening.
- **Scope note:** What rigor, edge cases, or implementation details are deferred to the end or external references.
- **Provenance & AI Disclosure:** Note what is verified fact vs. reconstructed rationale, and which tools assisted (see Template C).

## 1. Prior Art, Constraints & Exclusion Zones
- **Known successes / established patterns:** What already works and defines the standard baseline.
- **Hard constraints & exclusion zones:** Approaches already ruled out by theory, cost, physics, policy, or prior failure.
- **Partial precedents:** Earlier attempts that came close, and the exact gap they left open.
- **Still open:** Edge cases or adjacent problems this solution does *not* resolve.

## 2. Fork: High-Level Strategy or Framing?
- Frame the broadest strategic split (e.g., analyze vs. construct, simplify vs. replace, top-down vs. bottom-up, optimize vs. satisfy).
- Log the winning frame and the mindset/toolkit it unlocks.

## 3. Fork: Representation & Level of Abstraction?
- Tempting default format/schema/model vs. leaving the representation flexible until the operations dictate it.
- State any notation or diagram conventions—and drop any convention that adds friction without insight.

## 4. Fork: Reformulating the Goal Into a Testable Target?
- Convert a hard-to-check global requirement into an equivalent local, pairwise, or measurable criterion.
- **Normalize against trivial blow-up:** Make sure the metric cannot be gamed by rescaling, overfitting, or edge-case cheating.
- Note any useful symmetry or duality in the reformulated target.

## 5. Sensitivity, Stability & Failure-Mode Audit
- Test how the target criterion behaves when each major input or assumption is perturbed one at a time.
- **Flag missing guarantees explicitly:** Which component has *no* stability guarantee yet? (This usually points straight to the core challenge.)
- **Spot exploitable fragility:** Where does a tiny perturbation produce a disproportionately large effect that you can harness?

## 6. Prototypes & The Minimal Single-Step Problem
- Compare 2 simple extreme archetypes (e.g., rigid/ordered vs. flexible/coupled) to sharpen intuition.
- Strip away scale, history, and orchestration clutter to write a 3–4 requirement **single-step prototype problem**.
- **[DEAD END / REVISED]** Show the first plausible candidate that almost satisfies the prototype, pinpoint the exact mismatch, and apply the smallest clean tweak to the requirements or definitions.

## 7. Wishlist, Composition & Final Assembly
- **Constraint wishlist:** List every property the missing core component must satisfy side by side before proposing the actual design.
- **Perspective shift:** Note if changing the lens, level of abstraction, or framing lets an off-the-shelf tool solve the hard step cleanly.
- **Composition across scale:** Show how single-step wins combine without blowing up errors or losing invariants.
- **Verification & full source:** Link or point to the rigorous proof, production code, benchmark, or formal check.

## 8. Error Log & Review Notes
- Record any plausible-sounding mistake caught during drafting or review, why it failed, and the exact fix applied.
```

---

## Template B: Fork-in-the-Road Decision Block

Drop this block into any section where multiple paths were plausibly on the table.

```markdown
### Fork: [Decision Question]?
- **Context:** Why this choice is forced at this exact point in the argument.
- **Candidate A:** [Brief description] — **[DEAD END / REVISED]** Fails because [exact obstruction]. Kept because it reveals [key insight or hidden constraint].
- **Candidate B:** [Brief description] — **[WIN]** Advances the solution because [specific mechanism].
- **Unresolved Debt:** What new problem this decision pushes downstream to be solved later.
```

---

## Template C: AI Disclosure & Reconstruction Boundary

Use this to keep human reasoning, tool assistance, and retrospective guesswork cleanly separated.

```markdown
### AI Disclosure & Reconstruction Note
- **Provenance boundary:** The discovery path above is a retrospective reconstruction of a plausible route to the solution; it does not claim to describe the internal process of any AI system or original author.
- **Tooling used:** [e.g., AI assisted with literature search, diagramming, proofreading, code formatting, or formal verification]. Core framing, validation, and final wording were authored and checked by [Name / Team].
- **Mistakes caught in review:** [Log 1–2 concrete errors caught during proofreading/testing, why they slipped in, and the resulting correction.]
```

---

## Cross-Domain Slot Translation Table

| Skeleton Slot | Math / Proofs | Software & Systems | ML / Research | Strategy / Ops |
| :--- | :--- | :--- | :--- | :--- |
| **Exclusion zones** | Theorems ruling out trivial cases | Latency, memory, or compliance hard limits | Baselines and known dead architectures | Regulatory, budget, or brand red lines |
| **Defer normalization** | Keep the ambient space abstract | Avoid premature schema or storage lock-in | Delay architecture/loss assumptions | Don't lock org chart before workflow |
| **Testable target** | Pairwise reach + norm bound | SLA, invariant, or unit-testable contract | Surrogate loss / eval metric with bounds | Leading KPI resistant to Goodhart's law |
| **Sensitivity audit** | Continuity in each variable | Fault-injection & load sensitivity | Ablations & hyperparameter stability | Pre-mortem & assumption stress-test |
| **Single-step prototype** | Index-free toy extension problem | Minimal reproducible service / PoC | Single-layer or synthetic dataset test | Small-scope pilot before rollout |
| **Constraint wishlist** | Matrix/operator properties before ansatz | Non-functional + API requirements spec | Loss, compute, and inductive-bias spec | Decision criteria table before picking vendor |
| **Perspective shift** | Change base ring / dual formulation | Change data model / event-driven view | Reparameterize / change objective space | Reframe pricing, buyer, or bottleneck |

---

## Optional Domain Addendum: Constructive Math & Analysis

Only append these checks inside Sections 4–7 when your problem is specifically a mathematical proof or constructive analysis:

- **Open condition check:** Convert strict inequalities ($\neq 0$) into a normalized supremum before taking limits.
- **Soft vs. hard lane:** Choose qualitative compactness (with a rapidly decaying parameter tower $\varepsilon_1 > \varepsilon_2 > \dots > 0$ and subscripted error tracking $O_{\varepsilon_{<n}}(\varepsilon_n)$) *or* explicit quantitative bounds—avoid mixing both blindly.
- **Structure-preserving extension:** Avoid zero-padding when extending finite objects if it collapses the limit into a trivial class (e.g., compact operators); prefer unital algebra morphisms or embeddings that preserve core structure.
- **Finite randomization:** When a deterministic map cannot satisfy two competing constraints (e.g., norm bound and sparsity/diagonality), average over a finite discrete set of simple maps so the *expectation* satisfies both.
- **Base-ring lift:** Check whether a standard theorem (such as Cayley–Hamilton) becomes dramatically sharper when re-applied to the same block object over a commutative ring of operators or polynomials.
