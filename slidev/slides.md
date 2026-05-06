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

**Phase 2: Probe.** We pushed extreme prices on the live engine — up to £100 for MK1/MK2 (unbounded), capped at £15 for MK3 (strategy-space limit). Followers stopped looking random.

**Phase 3: Iterative model search.** We measured *eight* Bayesian-family variants on the live Colab engine: RLS → Bayesian → Profit Bayesian → Profit Bayesian Experiments (1, 2) → **Robust Profit Bayesian** (final). Each iteration added principled regularisation, not over-fitting. Final +£258 over the original Bayesian baseline.

**Software engineering.** Custom mock harness for fast offline iteration; final numbers verified on live Colab.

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
| Mk3 | $u_F = 1.14 + 0.14\,u_L$ | 0.745 | £15 | 1-step Markov |

</div>

<div class="mt-2 text-sm">

All three are **linear** + **memoryless beyond the previous round** → Bayesian linear regression on $(u_L, u_F)$ is the optimal model class.

</div>

<!--
Kareem. The probe is what unlocked everything and feeds straight into the Bayesian model class. R² near 1 for Mk1/Mk2 means the linear model is the right model. Mk3's R²=0.745 is real signal — slope is small (b≈0.14) and noise is higher (σ≈0.42), but the linear fit holds inside the legal £1–£15 range.
-->

---

# Bayesian Profit-Aware Leader

<div grid="~ cols-2 gap-5" class="text-xs mt-2">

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

$a$ = median + 5·MAD-filtered historical mean. $b_0 = 0.4$ = midpoint of probe range.

**Posterior update** (Kalman / RLS, forgetting $\lambda$)

$$
\begin{aligned}
e_t &= u_F^{(t)} - x_t^\top \theta_{t-1}, \quad x_t = [1, u_L^{(t)}]^\top \\
K_t &= \tfrac{P_{t-1} x_t}{\lambda + x_t^\top P_{t-1} x_t}, \quad \theta_t = \theta_{t-1} + K_t e_t
\end{aligned}
$$

Closed-form, $\mathcal{O}(1)$ per day.

</div>

<div>

**Three robustness mechanisms** (each tied to a failure mode):

<div class="border rounded p-2 mt-1">

**Adaptive $\lambda \in [0.88, 0.99]$** — tighten on small residuals, loosen on surprises. `bayesian.py:94`

</div>

<div class="border rounded p-2 mt-2">

**Predictive-distribution outlier gate** — reject if $|e_t| > 4 \sigma_{\text{pred}}$, $\sigma_{\text{pred}}^2 = \sigma^2(1 + x_t^\top P x_t)$. Catches the £50 Mk2 spike. `bayesian.py:78`

</div>

<div class="border rounded p-2 mt-2">

**Short 3-day exploration** with offsets $\{0, +4, -3\}$ — 2 extra days at $u_L^\star$ vs RLS's 5-day probe. `bayesian.py:111`

</div>

</div>

</div>

<!--
Kareem. Standard Bayesian linear regression with three robustness layers: informed prior (history+probe), forgetting factor for drift, outlier gate for spikes. Defence in depth.
-->

---

# Closed-Form Stackelberg Vertex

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

- $b \approx 0.14$, $\sigma \approx 0.42$, **strategy-space cap £15**
- 3-day probe with narrow grid (all probes within cap)
- Tight local price-search around vertex
- $u_L^\star \approx £11.81$ — naturally inside cap

</div>

</div>

<div class="mt-3 text-xs opacity-75">

**Why specialise?** A single global $\lambda$ / probe / gate cannot serve all three. MK2 needs aggressive outlier rejection; MK3 needs none. `submissions/colab_robust_profit_bayesian_leader.py`

</div>

---
class: text-sm
---

# How We Got Here: Pipeline & Iteration

<div grid="~ cols-2 gap-3" class="text-xs mt-2">

<div>

**Progress over rounds** — each iteration added a principled component, not just a tuned parameter:

<img src="/figures/04_iteration_progress.png" class="w-full max-h-44"/>

**Where the +£258 came from**:

<img src="/figures/03_bayesian_improvement_waterfall.png" class="w-full max-h-40"/>

</div>

<div>

**Pipeline** (per-follower, daily):

<img src="/figures/06_algorithm_flow.png" class="w-full max-h-44"/>

**Mock harness** (`tests/experiments/_harness.py`) — replays probe-discovered linear reactions with calibrated noise. **30-day run &lt;0.05 s**, 30-seed MC &lt;1.5 s. Enabled the **3,795-simulation** A/B + λ-sweep + perturbation grid in ~3 min locally — equivalent to ~30 hr of Colab quota.

</div>

</div>

<div class="mt-1 text-xs opacity-75">

£76,221 (Bayesian) → +£142 profit-aware local search → +£116 robust prior refit + outlier rejection → **£76,479** (Robust Profit Bayesian). Live Colab, `COLAB_RESULTS.md` 2026-05-05.

</div>

<!--
Laurentiu. The harness was the unsung hero — without it we could not have iterated through 8 variants on Colab's 10-min budget. The pipeline diagram shows what every variant shares: prior → Bayesian update → profit-aware local search → price.
-->

---
class: text-sm
---

# Experiments (1/2): Live Colab A/B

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
Laurentiu. The headline: all three leaders are within £100 of each other. RLS warm-starts at probe-truth; that's the upper bound. Our Bayesian leader matches it from the historical mean prior, which is what's realistic.
-->

---
class: text-sm
---

# Experiments (2/2): Robustness

<div grid="~ cols-3 gap-2" class="mt-2 text-xs">

<div>

**Per-follower** (live Colab):

<img src="/figures/02_per_follower_profit.png" class="w-full max-h-40"/>

Robust Profit Bayesian wins MK2 and MK3.

</div>

<div>

**Outlier**: Day-115 £50 Mk2 spike (mock, 30 seeds):

<img src="/figures/exp1_outlier_robustness.png" class="w-full max-h-40"/>

4 σ predictive gate absorbs the spike — Day 116+ returns to ~£1,000/day.

</div>

<div>

**Hidden followers** ($\Delta a \in \pm 0.5$, $\Delta b \in \pm 0.2$, 225 cells):

<img src="/figures/exp3_perturbation_heatmap.png" class="w-full max-h-40"/>

Smooth degradation, no cliff. MK4/5/6 won't surprise us.

</div>

</div>

<div class="mt-2 text-xs opacity-75">

P10 stress test: selected robust variant ≥ baseline on every follower (`tests/robustness_bayesian.py`). MK4/5/6 are defined as slight parameter changes of MK1/2/3 — exactly the perturbation regime above.

</div>

<!--
Laurentiu. Per-follower confirms the leader generalises; outlier plot validates the σ-gate; perturbation grid is the insurance policy on the hidden Mk4/5/6.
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
Aditya. We list nine extras to show the breadth of the work; the top four are the load-bearing ones.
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
Aditya. Five papers, each tied to a single design decision. No bare lists.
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
Aditya. Closes. Submission is the Robust Profit Bayesian trio. Performance is at or near the achievable ceiling, with smooth degradation across the perturbation envelope.
-->
