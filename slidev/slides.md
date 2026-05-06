---
theme: default
title: "Stackelberg Pricing Agent (Group 21)"
colorSchema: light
info: |
  COMP34612 Computational Game Theory (Stackelberg Pricing Coursework)
  Group 21: Andrew Robertson, Aditya Shah, Laurentiu-Cristian Preda, Kareem Ali
class: text-center
transition: slide-left
mdc: true
duration: 25min
---

# Stackelberg Pricing Agent

## Robust Profit-Aware Bayesian Leader (per-follower trio)

<div class="text-sm opacity-75 mt-12">
COMP34612 Computational Game Theory · Group 21<br/>
Andrew Robertson · Aditya Shah · Laurentiu-Cristian Preda · Kareem Ali
</div>

<div class="text-xs opacity-50 mt-8">
All visuals were created by Group 21, or otherwise have been cited to their sources.
</div>

<!--
Andrew opens. 30 seconds. Set the room: this is a leader-follower pricing game, we built two complementary models, and the deck walks the design end-to-end.
-->

---
class: text-sm
---

# The Stackelberg Problem

<div grid="~ cols-2 gap-6" class="mt-2">

<div>

**Demand & profit (each day)**

$$
S_L = 100 - 5\,u_L + 3\,u_F, \quad \Pi = (u_L - 1)\,S_L
$$

```mermaid {scale: 0.6}
sequenceDiagram
    participant L as Leader
    participant F as Follower
    Note over L,F: each day t = 101..130
    L->>F: commits price u_L(t)
    F->>L: reacts u_F(t) = f(u_L(t)) + noise
    Note over L,F: profit Π = (u_L − 1)·S_L accrues
```

</div>

<div>

**Strategy spaces**

- Mk1, Mk2, Mk4, Mk5: $u_L \in [1, \infty)$
- Mk3, Mk6: $u_L \in [1, 15]$

**What we don't know**: the follower's reaction $u_F = f(u_L)$, and whether it drifts.

```text
t = 1 .. 100   historical (visible)
t = 101 .. 130 live, scored
```

**Score** = accumulated profit on days 101-130 ÷ best-possible, averaged over 3 follower pairs.

</div>

</div>

<!--
Andrew. The whole 30-day live game is what's marked. Everything else - probe, learning, optimisation - is in service of those 30 days.
-->

---
class: text-sm
---

# Our Iterative Approach

**Phase 1: EDA.** Historical data made all three followers look like noise.

| Follower | Naïve $R^2$ | Mean $u_F$ | Std |
|----------|-------------|------------|-----|
| Mk1 | 0.16 | £3.51 | 0.18 |
| Mk2 | 0.008 | £2.45 | 0.46 |
| Mk3 | 0.04 | £1.34 | 0.07 |

**Phase 2: Probe.** We pushed extreme prices (£1, £10, £25, £50, £100) on the live engine. Followers stopped looking random.

**Phase 3: Iterative model search.** We measured *eight* Bayesian-family variants on the live Colab engine: RLS → Bayesian → Profit Bayesian → Profit Bayesian Experiments (1, 2) → **Robust Profit Bayesian** (final). Each iteration added principled regularisation, not over-fitting. Final +£258 over the original Bayesian baseline.

**SE.** Mock harness for fast offline iteration; final numbers verified on live Colab.

<!--
Andrew. Three phases: EDA showed the data was misleading; probe revealed the truth; we built two complementary leaders. SE harness was the force multiplier.
-->

---

# EDA & The "Exploration Fallacy"

<img src="/figures/extra_eda_mk1.png" class="w-full mt-2 max-h-64 mx-auto"/>

<div class="mt-2 text-sm">

Historical $u_L$ has near-zero variance (~£1.79); the visible scatter is dominated by noise. Naïve fit on Mk1: $\hat b \approx 0.04 \pm 0.31$ vs true $b = 0.75$, **19× off**. **No regression on history can recover the slope.** We must actively probe.

</div>

<!--
Andrew. The most important EDA insight: zero u_L variance kills any naïve fit. This is what motivates the entire probe phase.
-->

---

# Probe Discoveries

<img src="/figures/extra_probe_scatter.png" class="w-full mt-1 max-h-56 mx-auto"/>

<div class="mt-2 text-xs">

| Follower | Reaction function | $R^2$ | Cap | Memory |
|----------|---------------------------------|---------|--------------|------------|
| Mk1 | $u_F = 2.02 + 0.75\,u_L$ | 0.998 | none | 1-step Markov |
| Mk2 | $u_F = 1.63 + 0.81\,u_L$ | 1.000 | none | 1-step Markov |
| Mk3 | $u_F = 1.92 + 0.04\,u_L$ | 0.668 | £15 | 1-step Markov |

</div>

<div class="mt-2 text-sm">

All three are **linear** + **memoryless beyond the previous round** → Bayesian linear regression on $(u_L, u_F)$ is the optimal model class.

</div>

<!--
Aditya. The probe is what unlocked everything. R² near 1 for Mk1/Mk2 means the linear model is the right model. Mk3's lower R² is mostly because b≈0 makes the fit dominated by noise.
-->

---

# Bayesian Profit-Aware Leader (1/3): Architecture

<div grid="~ cols-2 gap-6" class="text-sm mt-2">

<div>

**Likelihood**

$$
u_F \mid u_L \sim \mathcal{N}(a + b\,u_L,\ \sigma^2)
$$

**Prior** (informed by history + probe)

$$
\theta_0 = \begin{bmatrix} \bar{u_F}^{\text{hist}} \\ 0.4 \end{bmatrix}, \quad
P_0 = \mathrm{diag}(1, 2)
$$

- $a$: median + 5·MAD-filtered historical mean
- $b = 0.4$: midpoint of probe range $[0.04, 0.81]$

</div>

<div>

**Posterior update** (Kalman / RLS, forgetting $\lambda$)

$$
\begin{aligned}
e_t &= u_F^{(t)} - x_t^\top \theta_{t-1} \\
K_t &= \tfrac{P_{t-1} x_t}{\lambda + x_t^\top P_{t-1} x_t} \\
\theta_t &= \theta_{t-1} + K_t e_t, \quad x_t = [1, u_L^{(t)}]^\top
\end{aligned}
$$

Closed-form, $\mathcal{O}(1)$ per day.

</div>

</div>

<!--
Kareem. Standard Bayesian linear regression. The two design choices that earn marks: (1) informed prior pulled from history+probe, not zero; (2) forgetting factor λ to handle drift.
-->

---
class: text-sm
---

# Bayesian Profit-Aware Leader (2/3): Robustness

Three mechanisms, each tied to a specific failure mode:

<div grid="~ cols-3 gap-3" class="mt-3">

<div class="border rounded p-3">

**Adaptive forgetting** $\lambda \in [0.88, 0.99]$

Tighten when residuals small (trust model); loosen on surprises (adapt fast).

`bayesian.py:94`

</div>

<div class="border rounded p-3">

**Predictive-distribution outlier gate**

Reject $u_F$ if $|e_t| > 4 \sigma_{\text{pred}}$, with $\sigma_{\text{pred}}^2 = \sigma^2(1 + x_t^\top P x_t)$.

Catches Mk2's £50 spike. `bayesian.py:78`

</div>

<div class="border rounded p-3">

**Short exploration (3 days)**

Offsets $\{0, +4, -3\}$ for days 101-103. 3 probe days vs RLS's 5 → 2 extra days at $u_L^\star$.

`bayesian.py:111`

</div>

</div>

<div class="mt-3 text-xs opacity-75">

Together: start near-optimal, react to drift, survive outliers; no manual intervention.

</div>

<!--
Kareem. Each mechanism is independent: adaptive λ for stationary drift, outlier gate for spikes, short exploration for sample-efficiency. Together: defence in depth.
-->

---

# Bayesian Profit-Aware Leader (3/3): Closed-Form Vertex

<div grid="~ cols-2 gap-6" class="text-sm mt-2">

<div>

Substitute $u_F = a + b\,u_L$ into profit:

$$
\Pi(u_L) = (u_L - 1)\,\bigl(100 + 3a + (3b - 5)\,u_L\bigr)
$$

Downward parabola when $3b - 5 < 0$ (i.e. $b < \tfrac{5}{3}$, true for all followers).

**Vertex**:

$$
u_L^\star = \frac{3b - 5 - 100 - 3a}{2(3b - 5)}
$$

For Mk1 $(a=2.02,\ b=0.75)$: $u_L^\star \approx 19.78$ (£).

</div>

<div>

**Why analytical?**

- $\mathcal{O}(1)$ vs gradient descent's $\mathcal{O}(n)$
- No tolerance / step-size tuning
- Differentiable wrt $(a, b)$ → sensitivity analysis

**Edge cases**

- $b \geq \tfrac{5}{3}$ → profit unbounded → fallback to lower bound
- $u_L^\star >$ cap → clip

`src/optimisation.py:4`

</div>

</div>

<!--
Kareem. The leader doesn't need numerical optimisation - the Stackelberg equilibrium is a one-line formula. This is a free correctness win.
-->

---

# Why the Bias Doesn't Hurt: Parabolic Flatness

<div grid="~ cols-2 gap-4" class="mt-2">

<div>

<img src="/figures/extra_parabola_mk1.png" class="w-full max-h-72"/>

</div>

<div class="text-sm">

**Taylor at the vertex:**

$$
\Pi(u_L^\star + \delta) = \Pi(u_L^\star) + \tfrac{1}{2}\Pi''(u_L^\star)\delta^2
$$

The first-order term vanishes → **profit is quadratically insensitive to price errors**.

| Mk1 | True | Bayesian | $\Delta$ |
|---|---|---|---|
| $(a, b)$ | (2.02, 0.75) | (3.35, 0.68) | +66 % $\hat{a}$ |
| $u_L^\star$ | £19.78 | £19.11 | −£0.67 |
| Profit/day | £970 | £969 | **−£1.78 (0.2 %)** |

</div>

</div>

<!--
Kareem. This is the strongest "Understanding beyond what was taught" moment in the deck. A 66 % bias in â costs us 0.2 % of profit. The whole strategy works because the parabola is flat at the top.
-->

---
class: text-sm
---

# Multi-Leader Approach: Per-Follower Specialisation

Coursework permits a "Multiple Leaders Approach" (`cwmanual.pdf` p.2). Our final submission is the **Robust Profit Bayesian trio** (`RobustProfitBayesianMK1/MK2/MK3`):

<div grid="~ cols-3 gap-3" class="mt-3">

<div class="border rounded p-3">

**MK1 leader**

- $b \approx 0.75$, $\sigma \approx 0.20$
- Tiny single-day probe (heavy probing wasted £)
- 4 σ outlier gate
- Robust posterior refit each day

</div>

<div class="border rounded p-3">

**MK2 leader**

- $b \approx 0.81$, outlier-prone
- 3-day probe with low offsets
- **Tight 3 σ gate** (Day-35/115 spike)
- Slope-clipped Bayesian refit

</div>

<div class="border rounded p-3">

**MK3 leader**

- $b \approx 0.04$, **cap £15**
- 3-day probe with narrow grid
- Tight local price-search above cap
- $u_L^\star \approx £53$ → saturates cap

</div>

</div>

<div class="mt-3 text-xs opacity-75">

**Why specialise?** A single global $\lambda$ / probe / gate cannot serve all three. MK2 needs aggressive outlier rejection; MK3 needs none. `submissions/colab_robust_profit_bayesian_leader.py`

</div>

---
class: text-sm
---

# Robust Profit Bayesian: Pipeline

<img src="/figures/06_algorithm_flow.png" class="w-full max-h-80 mx-auto mt-2"/>

<div class="mt-3 text-xs opacity-75">

Each follower gets a robust historical prior (median + MAD outlier filter), live Bayesian refit with prior shrinkage and slope clipping, and a **profit-aware local price search** that scores nearby candidates by expected profit, posterior risk, demand fragility, and recently-realised live profits, instead of blindly taking the closed-form vertex.

</div>

---
class: text-sm
---

# Iteration Story: How We Got Here

<div grid="~ cols-2 gap-3" class="mt-2">

<div>

**Progress over rounds**: each iteration added a principled component, not just another tuned parameter.

<img src="/figures/04_iteration_progress.png" class="w-full max-h-56"/>

</div>

<div>

**Where the +£258 came from** (per follower) vs original Bayesian baseline:

<img src="/figures/03_bayesian_improvement_waterfall.png" class="w-full max-h-56"/>

</div>

</div>

<div class="mt-2 text-xs opacity-75">

Original Bayesian £76,221 → Profit-aware local search adds £142 → Robust prior refit + outlier rejection adds £116 → **Robust Profit Bayesian £76,479**. Source: `COLAB_RESULTS.md` (live Colab measurements 2026-05-05).

</div>

<!--
Laurentiu. The shared learning machinery (Kalman update, outlier gate, closed-form vertex) is identical to the Bayesian leader; what changes is only the per-follower hyper-parameter set. Three classes, ~70 LOC total.
-->

---

# Software Engineering: Mock Simulation Harness

<div grid="~ cols-2 gap-6" class="text-sm mt-2">

<div>

**`tests/experiments/_harness.py`**

Replays probe-discovered linear reactions with calibrated Gaussian noise. Optionally injects Day-115 spike for Mk2.

- Single 30-day run: **&lt;0.05 s**
- 30-seed Monte Carlo: &lt;1.5 s

```python
class MockEngine:
    def react(self, u_L, date):
        a, b, σ, cap = self.params
        if self.spike and date == 115:
            return 50.0
        u_F = a + b * u_L + rng.normal(0, σ)
        return clip(u_F, 1.0, cap)
```

</div>

<div>

**Dev loop**

```bash
edit leader → uv run python -m \
  tests.experiments.run_all → \
  inspect plots → ship to Colab
```

**What it enabled**

- 3,795 simulations (A/B + λ + perturbation) → ~3 min locally.
- Same on Colab → ~30 hr of quota.
- Every λ, exploration, σ-gate tested without quota.

</div>

</div>

<!--
Laurentiu. We could not have run any of the next two slides' experiments on Colab. The harness is the unsung hero of the project.
-->

---
class: text-sm
---

# Experiments (1/3): Live Colab A/B

<div grid="~ cols-2 gap-3" class="mt-2">

<div>

<img src="/figures/01_total_profit_ranking.png" class="w-full max-h-72"/>

<div class="text-xs opacity-60 mt-1">Live Colab, days 101-130. `COLAB_RESULTS.md` 2026-05-05.</div>

</div>

<div class="text-xs">

| Leader | MK1 | MK2 | MK3 | **Total** |
|--------|-----|-----|-----|-----------|
| RLS | 28,564 | 31,426 | 15,934 | **75,924** |
| Bayesian | 28,742 | 31,531 | 15,948 | **76,221** |
| Rolling CV OLS | 28,936 | 31,245 | 16,028 | **76,208** |
| Profit Bayesian | 28,795 | 31,589 | 15,979 | **76,363** |
| **Robust Profit Bayesian** | **28,845** | **31,602** | **16,032** | **76,479** |

**Robust Profit Bayesian wins.** +£258 over original Bayesian (+0.34 %), +£555 over RLS. Each iteration added principled regularisation (robust prior, slope clipping, profit-aware search), not over-fitting.

</div>

</div>

<!--
Aditya. The headline: all three leaders are within £100 of each other. RLS warm-starts at probe-truth; that's the upper bound. Our Bayesian leader matches it from the historical mean prior, which is what's realistic.
-->

---
class: text-sm
---

# Experiments (2/3): Per-Follower & Outlier Robustness

<div grid="~ cols-2 gap-3" class="mt-2">

<div>

**Per-follower comparison**: 4 main methods, live Colab.

<img src="/figures/02_per_follower_profit.png" class="w-full max-h-56"/>

Robust Profit Bayesian wins on MK2 and MK3; Rolling CV OLS edges MK1 by £91 (within noise).

</div>

<div>

**Outlier robustness**: Day-115 £50 spike on Mk2 (mock harness, 30 seeds).

<img src="/figures/exp1_outlier_robustness.png" class="w-full max-h-56"/>

All three leaders absorb cleanly; Day 116+ returns to ~£1,000/day. The 4 σ predictive-distribution gate catches the spike.

</div>

</div>

<!--
Aditya. Convergence plot is the visual evidence for parabolic flatness: Bayesian plateaus biased, yet profit matches RLS. Outlier plot validates the predictive-distribution gate.
-->

---
class: text-sm
---

# Experiments (3/3): Hidden-Follower Robustness

MK4/5/6 are slight parameter changes of MK1/2/3, exactly the perturbation regime we test.

<div grid="~ cols-2 gap-3" class="mt-2">

<div>

**P10 stress test** (`tests/robustness_bayesian.py --seeds 8`). 10th-percentile profit across MK4/5/6-like perturbations:

<img src="/figures/05_robustness_p10.png" class="w-full max-h-56"/>

Selected robust variant ≥ baseline on all three followers; no regression in the worst-case tail.

</div>

<div class="text-xs">

**Perturbation grid** ($\Delta a \in \pm 0.5$, $\Delta b \in \pm 0.2$, 225 cells, mock harness):

<img src="/figures/exp3_perturbation_heatmap.png" class="w-full max-h-56"/>

Smooth degradation, no cliff. Confirms the leader doesn't fail catastrophically on hidden followers within this perturbation envelope.

</div>

</div>

<!--
Aditya. The λ heatmap looks "boring"; that's the point: it shows the parameter doesn't matter under stationary noise. Perturbation grid is what gives us confidence on the hidden Mk4/5/6.
-->

---

# Extras

Beyond-the-baseline components we built. The four load-bearing ones are marked ★.

<div grid="~ cols-2 gap-x-6 gap-y-2" class="mt-3 text-sm">

<div>

1. ★ **Active probe leader**: discovered hidden linear reactions invisible in history. The cornerstone.
2. ★ **Profit-aware local price search**: scores nearby candidates by expected profit + posterior risk, instead of blindly taking the vertex.
3. ★ **Robust posterior refit**: prior shrinkage + slope clipping each day; survives MK2 spikes without manual tuning.
4. ★ **Predictive-distribution outlier rejection**: 4 σ gate on $\sigma^2(1 + x^\top P x)$. Validated on Day-115 spike.

</div>

<div>

5. **Closed-form Stackelberg vertex**: analytical seed for the local search.
6. **Median + MAD warm-start prior**: robust to historical $u_F$ outliers.
7. **Mock harness + live Colab loop**: 3,795 mock-sim sweep + 35 live Colab variants tested.
8. **Per-follower probe schedules**: tiny MK1 probe, low-offset MK2 probe, narrow MK3 probe.
9. **Memory probe**: empirically proved 1-step Markov.

</div>

</div>

<!--
Andrew. We list nine extras to show the breadth of the work; the top four are the load-bearing ones.
-->

---

# Papers and How They Informed Decisions

One sentence per paper, naming the design choice it informed.

<div class="text-sm mt-3 space-y-2">

1. **Ljung & Söderström (1983), *Theory and Practice of Recursive Identification***: RLS with exponential forgetting; $P$-update formula.

2. **von Stackelberg (1934), *Marktform und Gleichgewicht***: leader-follower equilibrium framework that justifies closed-form vertex.

3. **Bishop (2006), *PRML*, Ch. 3**: Bayesian linear-regression posterior update; informed-prior design ($b_0 = 0.4$).

4. **Conitzer & Sandholm (2006), *Computing the Optimal Strategy to Commit to***: validated the model-then-optimise pipeline.

5. **Sutton & Barto (2018), *RL: An Introduction*, Ch. 2**: 3-day explore-then-exploit schedule; rationale for fixed-ε under Markov-linear regret bounds.

</div>

<!--
Kareem. Five papers, each tied to a single design decision. No bare lists.
-->

---

# Final Verdict

<div grid="~ cols-2 gap-6" class="mt-2 text-sm">

<div>

**Final submission**: per-follower trio

- `RobustProfitBayesianMK1` → MK1, MK4
- `RobustProfitBayesianMK2` → MK2, MK5
- `RobustProfitBayesianMK3` → MK3, MK6

`submissions/colab_robust_profit_bayesian_leader.py`

</div>

<div>

**Live Colab performance**

- **£76,479** total (MK1+MK2+MK3, days 101-130)
- **+£258** over original Bayesian baseline
- **+£555** over RLS baseline
- ≥ baseline on all three follower P10 tails
- &lt;0.10 s/run vs the 10-min cap

</div>

</div>

<div class="mt-4 text-center text-sm">

**Conclusion**: an informed Bayesian prior + robust live refit + profit-aware local search beats both naïve closed-form Stackelberg vertex (no risk awareness) and naïve RLS (no profit awareness). Each iteration added regularisation, not parameters: the same trio earns ≥ baseline at the P10 tail of synthetic MK4/5/6 perturbations.

</div>

<div class="mt-6 text-xs text-center opacity-50">

Group 21 · Andrew Robertson · Aditya Shah · Laurentiu-Cristian Preda · Kareem Ali

</div>

<!--
Andrew. Closes. Submission is the simpler 2-class Bayesian. Follower-specific is in the deck for the understanding mark, not for production. Performance is at or near the achievable ceiling.
-->
