# Group 21 — Per-Slide Talking Points

Bullets are what to say, not what's on the slide. Each block sits inside the slide's target time (see `speaker_split.md`).

---

## Slide 1 — Title (Andrew, 10 s)

- "We're Group 21 — Andrew, Aditya, Cris, Kareem."
- "Our project: a Stackelberg pricing leader for COMP34612."

---

## Slide 2 — The Stackelberg Problem (Andrew, 60 s)

- Pricing game between us (leader) and a follower we know nothing about.
- Each day we set our price `u_L`; the follower reacts with `u_F`.
- Demand: 100 baseline customers, our price hurts us 5×, follower's helps us 3×.
- Profit = (margin) × (volume) = `(u_L − 1) × (100 − 5·u_L + 3·u_F)`. Unit cost is £1.
- Three known followers (MK1, MK2, MK3) and three hidden (MK4–6) — slight parameter changes of the first three.
- We get 100 days of history, then play 30 live days. Goal: maximise total profit across days 101–130.

---

## Slide 3 — Our Iterative Approach (Andrew, 60 s)

- Three phases. **Phase 1 — EDA**: looked at the historical data. Followers appeared random, but it was an illusion.
- **Phase 2 — Active probe**: deliberately priced at extremes to force exploration. Revealed each follower's reaction is linear.
- **Phase 3 — Production leader**: built a Bayesian profit-aware leader, then iterated through eight variants on Colab to land on Robust Profit Bayesian.
- A custom mock-simulation harness let us iterate offline — 30-day runs in <0.05 s versus Colab's 10-minute budget per live game.

---

## Slide 4 — EDA & The "Exploration Fallacy" (Andrew, 50 s)

- Historical leader prices were clustered tightly around £1.79 — almost no variance in `u_L`.
- With `u_L` barely moving, the slope coefficient `b·u_L` is dwarfed by daily noise.
- Naïve regression returned R² of 0.008 to 0.16 across the three followers — looks like pure noise.
- The mistake would be concluding the followers are random. They're not — they're *invisible* until we vary `u_L`.
- This is what motivated the entire probe phase.

---

## Slide 5 — Probe Discoveries (Kareem, 60 s)

- Days 101–103: priced at extremes — up to £100 for MK1/MK2 (unbounded), capped at £15 for MK3 (strategy-space limit) — to force `u_L` spread.
- MK1: `u_F = 2.02 + 0.75·u_L`, R² = 0.998. MK2: `u_F = 1.63 + 0.81·u_L`, R² = 1.000. MK3 (legal probe inside `[1, 15]`): `u_F = 1.14 + 0.14·u_L`, R² = 0.745, σ ≈ 0.42.
- A second "memory probe" confirmed all three followers are 1-step Markov — they react only to today's `u_L`, no grudges, no rolling window.
- Implication: a linear model with Bayesian linear regression is *provably the optimal model class* for this problem.
- The probe is the cornerstone — without it, slope `b` is unidentifiable.

---

## Slide 6 — Bayesian Profit-Aware Leader (Kareem, 90 s)

- **Architecture (left)**: likelihood is `u_F ~ N(a + b·u_L, σ²)`. Prior `θ₀` is informed: `a` from a robust median+MAD-filtered historical mean; `b₀ = 0.4` is the midpoint of the probe range.
- Posterior update is the closed-form Kalman / RLS recursion — O(1) per day, no numerical optimisation.
- **Robustness (right)** — three independent layers:
  - **Adaptive λ ∈ [0.88, 0.99]**: tighten when residuals are small (trust the model), loosen after a surprise (adapt fast).
  - **Predictive-distribution outlier gate**: rejects observations more than 4σ from prediction. This is what catches MK2's £50 spike.
  - **Short 3-day exploration**: 2 extra days at the optimum versus RLS's 5-day probe.
- Together: defence in depth — start near-optimal, react to drift, survive outliers.

---

## Slide 7 — Closed-Form Stackelberg Vertex (Kareem, 60 s)

- Substitute the follower's reaction into profit: `Π(u_L) = (u_L − 1)·(100 + 3a + (3b − 5)·u_L)`.
- Quadratic in `u_L`. Since `b < 5/3` for every realistic follower, the parabola opens downward.
- The vertex has a closed form: `u_L* = (3b − 5 − 100 − 3a) / (2(3b − 5))`.
- For MK1: `u_L* ≈ £19.78`.
- Why analytical matters: O(1) per day, no step-size tuning, and differentiable in `(a, b)` so we can do sensitivity analysis.

---

## Slide 8 — Why the Bias Doesn't Hurt: Parabolic Flatness (Kareem, 75 s)

- At the optimum, the first derivative is zero by definition. The Taylor expansion is purely quadratic in the price error.
- So profit is **quadratically insensitive** to small errors in `u_L`.
- Worked example (MK1): our Bayesian leader's `(a, b)` plateau at `(3.35, 0.68)` — a 66% bias in `â`.
- That bias shifts the implied optimum by only £0.67 in `u_L*`, and costs £1.78/day — 0.2% of optimum.
- The takeaway: estimating `(a, b)` precisely is not the goal. Getting close enough that the implied `u_L*` is close to truth is. This is the strongest "understanding beyond what was taught" claim in the deck.

---

## Slide 9 — Multi-Leader Specialisation (Laurentiu, 60 s)

- The coursework explicitly permits a multi-leader approach. Our final submission is three specialised leaders, one per follower.
- MK1: tiny single-day probe, 4σ outlier gate — smooth follower, doesn't need much.
- MK2: 3-day probe, tight 3σ gate, slope-clipped refit — outlier-prone, needs aggressive defence.
- MK3: narrow probe inside the £15 cap, local price search around the vertex — closed-form optimum is `u_L* ≈ £11.81`, naturally within the strategy-space cap. Higher noise than MK1/MK2 (σ ≈ 0.42) so we lean on the outlier gate.
- A single global λ, probe schedule, and gate cannot serve all three. Specialisation buys us the right defences for each follower's noise profile.

---

## Slide 10 — How We Got Here: Pipeline & Iteration (Laurentiu, 75 s)

- We tested **8 Bayesian-family variants** on the live Colab platform.
- The chart shows monotone gains: profit-aware local search added £142, robust prior refit + outlier rejection added another £116.
- Final delta: £76,221 (original Bayesian) → £76,479 (Robust Profit Bayesian) — a +£258 lift, +0.34%.
- The pipeline (top right) is what every variant shares: prior → Bayesian update → profit-aware local search → price.
- The mock harness was the unsung hero: 3,795 simulations in ~3 minutes locally, equivalent to ~30 hours of Colab quota. We could not have iterated 8 variants without it.

---

## Slide 11 — Experiments (1/2): Live Colab A/B (Laurentiu, 60 s)

- Five leaders, run live on Colab over days 101–130.
- Headline: **Robust Profit Bayesian wins** at £76,479, the top of the table.
- +£258 over the original Bayesian, +£555 over RLS.
- All five sit within £100 of each other — exactly the parabolic-flatness story from slide 8 playing out in the real numbers.
- Each iteration added principled regularisation (robust prior, slope clipping, profit-aware search), not parameter over-fitting.

---

## Slide 12 — Experiments (2/2): Robustness (Laurentiu, 75 s)

- Three robustness checks, each addressing a different failure mode.
- **Per-follower** (live Colab): Robust Profit Bayesian wins MK2 and MK3; Rolling CV OLS edges MK1 by £91 (within noise).
- **Outlier**: synthetic Day-115 £50 spike on MK2 (mock harness, 30 seeds). The 4σ gate absorbs it cleanly — Day 116+ returns to ~£1,000/day with no parameter blow-up.
- **Hidden followers**: 225-cell perturbation grid (Δa ±0.5, Δb ±0.2 around each known follower). Profit varies *smoothly* — no cliff. MK4/5/6 will not surprise us as long as they sit within this envelope.
- The P10 stress test confirms: selected variant ≥ baseline on every follower.

---

## Slide 13 — Extras (Aditya, 30 s)

- Four load-bearing components (★ on the slide):
  1. Active probe leader — without it, `b` is unidentifiable.
  2. Profit-aware local price search — scores candidates by expected profit and posterior risk.
  3. Robust posterior refit — prior shrinkage + slope clipping, daily.
  4. Predictive-distribution outlier rejection — the 4σ gate.
- Plus five more: closed-form vertex, MAD-warm-started prior, mock harness, per-follower probe schedules, and the memory probe.

---

## Slide 14 — Papers and How They Informed Decisions (Aditya, 45 s)

- Five papers, each tied to a single design choice:
  - **Ljung & Söderström** — informed the RLS-with-forgetting recursion.
  - **von Stackelberg** — the leader-follower equilibrium framework that justifies the closed-form vertex.
  - **Bishop Ch. 3** — Bayesian linear regression and informed-prior design.
  - **Conitzer & Sandholm** — validated our model-then-optimise pipeline.
  - **Sutton & Barto Ch. 2** — informed the 3-day exploration schedule.

---

## Slide 15 — Final Verdict (Aditya, 30 s)

- Final submission: the Robust Profit Bayesian trio.
- Live Colab total: £76,479 — at or near the achievable ceiling for a stationary linear-Markov respondent.
- Holds up under perturbation: smooth degradation across the ±0.5/±0.2 grid, so MK4–6 won't surprise us.
- Fast: <0.05 s per 30-day run, well inside the 10-minute Colab budget.
- "We learn the follower; pricing falls out of the math." — Q&A?
