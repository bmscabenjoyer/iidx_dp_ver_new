# Segmented Common Difficulty & Per-Gauge Prediction System Design

Status: **Implemented & 3-seed CV + untouched `val` verified on `exp/dp-difficulty`** (built on `exp/dp-segmentation`, `Run 9` Stage 2 `DPFusionModel` + `iidx_dp/dp_segmentation.py`). The `test` split remains strictly sealed throughout design, feature caching, cross-validation, lock-in `val` evaluation, and HTML diagnostics. See [EXPERIMENTS.md](EXPERIMENTS.md) for full 7-variant 5-fold CV and untouched `val` results.

## 1. System Goal & Confirmed Design Decisions

Predict clear/survival difficulty across four IIDX DP12 gauges (`EC`, `NC/Zasa`, `HC`, `EXH`) by separating the problem into two interpretable stages:

1. **Segment-local common difficulty scorer:** consumes per-chart segmentation (`ChartSegment` + `AtomicUnit` boundaries) and outputs a single scalar intrinsic difficulty $d$ on the Ereter ability scale—at sub-unit resolution to prevent short-burst dilution, rolled up to segment summaries (`mean`, `peak`, `p90`) for human inspection.
2. **Differentiable critical-skill gauge simulator:** aggregates the ordered sub-unit difficulty sequence $\{d_t\}$ together with explicit physical metadata (judged note count, duration, HCN exposure, rest flags, chart total notes) and a lightweight stamina/fatigue state into gauge-specific critical skill thresholds $s^*_g$, followed by anchored monotone scale calibration.

### Locked Decisions

| Axis | Decision | Rationale |
| --- | --- | --- |
| **Target gauges & scope** | Start with **IIDX DP12 only** (`train`: 494 charts / 491 full 4-gauge; `val`: 128 charts): Ereter `EC`, `HC`, `EXH` + `Zasa` (Normal). | Cleanest 4-gauge coverage first; design leaves DP10–11 (`Zasa` only, missing-label masked) and `BMS δ` as controlled future ablations. |
| **Common difficulty interface** | Single scalar $d_t$ per sub-unit + explicit physical metadata $m_t$ (`n_judged`, `duration_s`, `hcn_lane_s`, `is_rest`, `chart_total_judged`). | Keeps "segment difficulty" directly human-readable while exposing gauge-specific physical quantities (`HCN` vs. `CN`, note count) cleanly to the simulator. |
| **Granularity (anti-dilution)** | Score **sub-units inside each `ChartSegment`** (1-bar `AtomicUnit`, subdivided if $> 2.5\text{ s}$), roll up to segment $(d_k^{\text{mean}}, d_k^{\text{peak}})$, pass full sub-unit sequence to the gauge simulator. | Prevents 4–8 bar (`6–11 s`) averaging from diluting `1–2 s` `HARD`/`EXH` choke points (`GOALS.md` peak-dilution lesson). |
| **Backbone & representation** | **Frozen Stage 1 (`H3`) + Stage 2 (`DPFusionModel`)** with **side-aware `1P`/`2P` features** + explicit difficulty-specific physical features (`CN`/`HCN` separated, local soflan, scratch/muri, handedness). | Avoids overfitting `1.56M` params on 491 charts; preserves handedness asymmetry and `CN` vs. `HCN` that the mirror-invariant retrieval readout strips. |
| **Context locality & stamina** | Scorer $f_\theta$ is **strictly segment-local** (no global chart position); cumulative fatigue is modeled as a skill-independent state variable $F_t \ge 0$ inside the gauge simulator. | Keeps $d_t$ intrinsic to the pattern (reusable for passage search/inspection) and prevents position leakage (e.g., memorizing "ending = hard" for `EC`). |
| **Handedness / FLIP** | Single-pass **regular charted `1P`/`2P`** evaluation first. | Simple and directly estimates net population handedness bias; chart-level `softmin(regular, FLIP)` is deferred to a clean follow-up ablation. |
| **Gauge aggregation** | **Differentiable Critical-Skill Gauge Simulator** with learnable gauge physics parameters (`EC`/`NC` groove ≥ 80%, `HC` survival > 0% with 30% relief, `EXH` survival > 0% no relief). | Directly encodes IIDX gauge mechanics with very few parameters and makes cross-gauge differences inspectable via simulated trajectories $G_t^{(g)}(s^*_g)$. |
| **Scale alignment** | Anchor `HC` to identity ($\hat{y}_{\text{HC}} = s^*_{\text{HC}}$); allow tightly regularized affine calibration for `EC`/`EXH` on the shared Ereter skill axis; use a separate smooth monotone mapping for `Zasa` (`11.6–12.7`). | In DP12 `train`, Ereter `EC` (`0.75–12.23`), `HC` (`2.21–13.59`), and `EXH` (`7.42–14.22`) share one skill axis (`EC < HC < EXH` on `99.8%` of charts, `+3.1` per step), whereas `Zasa` is a separate 10-bin scale (`std = 0.21`). |
| **Validation protocol** | **Song-grouped 5-fold CV on `train` (494 charts)** × **3 seeds** for design/ablation selection; **`val` (128 charts)** reserved as untouched lock-in holdout; **`test` (143 charts) strictly sealed**. | Controls small-sample variance during iteration without overfitting `val`; tracks cross-gauge gap MAE (`HC - EC`, `EXH - HC`) alongside per-gauge MAE/Spearman. |

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    A["ChartEvents + Segmentation<br/>(ChartSegment[], AtomicUnit[])"] --> B["Stage A: Sub-Unit Feature Cache<br/>(Frozen H3 + DPFusion, Side-Aware 1P/2P<br/>+ Explicit Difficulty Features)"]
    B --> C["Stage B: Segment-Local Scorer f_θ<br/>(Intra-Segment Context → Scalar d_t)"]
    C --> D["Segment Rollup<br/>(d_k mean, peak, p90 per ChartSegment)"]
    C --> E["Stage C: Differentiable Gauge Simulator<br/>(Stamina F_t → IRT Miss p_t(s)<br/>→ EC/NC/HC/EXH Trajectories → IFT s*_g)"]
    B -->|"Physical Metadata m_t<br/>(n_judged, dur_s, hcn_s, rest)"| E
    E --> F["Anchored Scale Calibration<br/>(HC=id, EC/EXH reg. affine, Zasa monotone)"]
```

---

## 3. Data Contracts & Sub-Unit Construction

### 3.1 Sub-Unit Partitioning (`SubUnit`)

Each chart is first segmented with the adopted `segment_chart()` (`iidx_dp/dp_segmentation.py`), returning contiguous `ChartSegment` objects partitioning `AtomicUnit`s (`[unit_start, unit_end)`).

To eliminate intra-segment peak dilution while preserving exact segment membership:

- **Rest segments (`seg.is_rest == True`):** emit a single rest `SubUnit` spanning `[seg.start_ms, seg.end_ms)` with `n_judged = 0`, `hcn_lane_s = 0.0`, `is_rest = True`. Rests still advance the stamina decay state $F_t$.
- **Active segments (`seg.is_rest == False`):** iterate over the segment's constituent `AtomicUnit`s (`units[seg.unit_start : seg.unit_end]`):
  - If `unit.duration_ms <= max_subunit_ms` (`2500.0 ms`, ~1 bar at 96+ BPM): emit 1 `SubUnit` covering `[unit.start_ms, unit.end_ms)`.
  - If `unit.duration_ms > max_subunit_ms` (slow BPM / soflan): split evenly in physical time into $r = \lceil \text{duration\_ms} / 2500.0 \rceil$ contiguous sub-units so every active sub-unit is $\le 2.5\text{ s}$.
- Every `SubUnit` carries its parent `segment_index`, `start_ms`, `end_ms`, `start_beat`, `end_beat`, and exact physical metadata `m_t`.

### 3.2 Stage A: Frozen Side-Aware Feature Extraction & Explicit Difficulty Features

All Stage A tensors depend only on the frozen `H3` + `DPFusionModel` (`coord_layer="final"`) checkpoint and `ChartEvents`, so they are precomputed **once per chart** and cached offline (strictly `allow_test=False`, storing corpus fingerprint and checkpoint SHA-256).

#### Learned Backbone Features (Segment-Encoded, Side-Aware)

For each active `ChartSegment` (`duration_ms <= 16_000 ms`, using overlapped `extract_full_chart_sequences` fallback only for rare `> 16 s` indivisible segments):

1. Run frozen `DPFusionModel` once over the segment window (`_safe_unmasked_dp`), yielding per-event `H3 mid` sequences `(hand_1p: (L1, 128), hand_2p: (L2, 128))` and `Stage 2 final` sequences `(coord_1p: (L1, 192), coord_2p: (L2, 192))` with their physical timestamps `(times_1p, times_2p)`.
2. For each active `SubUnit` `[t0, t1)` inside that segment, slice events falling in `[t0, t1)`:
   - Per-side mean pooled vectors: `h1_mean, h2_mean ∈ ℝ^{128}` and `d1_mean, d2_mean ∈ ℝ^{192}` (zeros if that side has 0 events in the sub-unit, accompanied by explicit `has_1p_events`, `has_2p_events` indicators).
   - Per-side local peak/variation summary: `d1_std, d2_std ∈ ℝ^{192}` (or `max_abs_dev` over events in the sub-unit; zero if `< 2` events) to capture within-sub-unit irregularity.
   - **Important:** Do *not* fold `1P` and `2P` into mirror-invariant `[0.5*(a+b), |a-b|]` in the cache; store `(1P, 2P)` separately so Stage B explicitly models both symmetric pattern burden and signed left-vs-right handedness (`1P - 2P`).

#### Explicit Difficulty-Specific Physical Features (`x_exp: (T, D_exp)`, `D_exp = 38`)

Computed strictly from raw `ChartEvents` inside `[t0, t1)` (plus the immediately preceding unit's effective BPM for local soflan shock only—never global chart position or future lookahead). Standardized using **train-fold statistics only**.

| Group | Dims | Features (explicit coordinate / unit conventions) |
| --- | ---: | --- |
| **Density & local burst** | 7 | `log1p(judged_per_s)` for `1P`, `2P`, `total`; `log1p(peak_1s_judged)` (max judged notes in any `1.0 s` sub-window inside `[t0, t1)`) for `1P`, `2P`, `total`; `log1p(onset_groups_per_s)`. |
| **Speed & local soflan** | 3 | `log(eff_bpm / 150.0)`; `local_bpm_log_jump` (`|log(bpm_cur / bpm_prev)|` from preceding unit, `0` at start); `intra_unit_bpm_log_span` (`log(bpm_max / bpm_min)` inside unit). |
| **Per-hand pattern pressure (`1P`, `2P`)** | 12 (6 × 2) | For each side in canonical hand coords: mean chord size; heavy-chord rate (`>= 3` simultaneous keys); same-key jack rate (`Δt <= 180 ms`); fast scratch-landing rate (`key ↔ scratch` transition `<= 150 ms`); muri-scratch rate (`S + canonical 4..7`); home-map conflict rate (`2+3` or `5+6+7`, excluding `5+6` per `DECISIONS.md`). |
| **Hold mechanics (CN ≠ HCN!) (`1P`, `2P`)** | 10 (5 × 2) | For each side: `CN` active time frac (`HOLD_KIND == 0`); **`HCN` active time frac & mean simultaneous HCN lanes (`HOLD_KIND == 1`)**; `BSS/MSS` active time frac (`HOLD_KIND ∈ {2, 3}`); `BSS/MSS` reversal junction rate; tap-while-holding-key ratio. |
| **Two-hand coordination & balance** | 6 | Simultaneous ratio (`|Δt| < 1 ms`); zure ratio (`1 <= |Δt| <= 18 ms`); async ratio (`|Δt| > 18 ms`); cross-hand hold overlap ratio (tapping while opposite hand holds); **signed** hand balance `(n_1p - n_2p) / max(n_1p + n_2p, 1)`; absolute imbalance `|n_1p - n_2p| / max(n_1p + n_2p, 1)`. |

#### Explicit Physical Metadata for the Gauge Simulator (`m_t`, unstandardized)

| Field | Dtype / Unit | Semantics |
| --- | --- | --- |
| `n_judged` | `float32` (count) | Gauge-affecting judged events in `[t0, t1)`: taps + scratches + `CN`/`BSS`/`MSS` starts and ends (including `MSS` junctions) + `HCN` starts/ends. |
| `duration_s` | `float32` (seconds) | `(end_ms - start_ms) / 1000.0` (strictly `> 0`). |
| `hcn_lane_s` | `float32` (lane·s) | Integrated active `HCN` (`HOLD_KIND == 1`) lane-seconds inside `[t0, t1)`. Drives continuous `HCN` drain in the gauge simulator. |
| `cn_lane_s` | `float32` (lane·s) | Integrated active `CN` (`HOLD_KIND == 0`) lane-seconds (diagnostic / optional mild miss-pair weight). |
| `is_rest` | `bool` | `True` iff `n_judged == 0` and `hcn_lane_s == 0` and `cn_lane_s == 0`. |
| `chart_total_judged` | `float32` (count) | Chart-level sum $\sum_t n_{\text{judged}, t}$, used solely for IIDX groove-gauge (`EC`/`NC`) total-note recovery scaling. |

---

## 4. Stage B: Segment-Local Common Difficulty Scorer ($f_\theta$)

Design priorities: **low parameter count** (`~25K–35K` trainable parameters to resist overfitting on `491` DP12 charts), **strict segment locality**, and **explicit separation of symmetric vs. handedness contributions**.

### 4.1 Per-Sub-Unit Input Projection

1. **Shared per-hand backbone bottlenecks** (weight-shared across `1P` and `2P`, applied to train-fold-centered backbone features):
   - $u_{1p}, u_{2p} = \text{LayerNorm}(W_h h_{\text{side}} + W_d d_{\text{side}}) \in \mathbb{R}^{32}$ (where $h_{\text{side}} \in \mathbb{R}^{128}$ is `H3 mid` mean and $d_{\text{side}} \in \mathbb{R}^{384}$ is `Stage 2 final` `[mean, std]`).
2. **Side-aware two-hand recombination:**
   - Symmetric aggregate: $z_{\text{sym}} = \tfrac{1}{2}(u_{1p} + u_{2p}) \in \mathbb{R}^{32}$
   - Unsigned imbalance: $z_{\text{abs}} = |u_{1p} - u_{2p}| \in \mathbb{R}^{32}$
   - **Signed handedness asymmetry:** $z_{\text{hand}} = \tfrac{1}{2}(u_{1p} - u_{2p}) \in \mathbb{R}^{32}$ (with slightly stronger weight decay on its projection so left/right asymmetry is learned only when supported by CV).
3. **Concatenate with standardized explicit features:**
   - $z_t = \text{Linear}([z_{\text{sym}}, z_{\text{abs}}, z_{\text{hand}}, x_{\text{exp}, t}]) \in \mathbb{R}^{64}$ with `LayerNorm + GELU + Dropout(0.20)`.

### 4.2 Strictly Intra-Segment Context Block

To allow neighboring `1-bar` sub-units inside the same `ChartSegment` to contextualize each other (e.g., repeated 1-bar phrasing vs. isolated spike) **without ever leaking global chart position**:

- Apply a single depthwise-separable / residual 1D Conv (kernel size `3`, **zero-padded strictly at `ChartSegment` boundaries**, masked so attention/convolution never crosses between segments) followed by a 2-layer residual MLP (`64 → 64 → 1`):
  $$d_t = \text{MLP}(\tilde{z}_t) \in \mathbb{R}$$
- Rest sub-units (`is_rest == True`) bypass the scorer and have zero active error (`n_judged = 0`, `hcn_lane_s = 0`).

### 4.3 Segment-Level Rollup (User-Facing Output Contract)

For each `ChartSegment` $k$ spanning sub-units $t \in \mathcal{I}_k$:

- If `seg.is_rest`: `d_mean = NaN`, `d_peak = NaN`, `d_p90 = NaN`, `is_rest = True`.
- Otherwise, with weights $w_t = \max(n_{\text{judged}, t}, 1)$:
  - $d_k^{\text{mean}} = \frac{\sum_{t \in \mathcal{I}_k} w_t d_t}{\sum_{t \in \mathcal{I}_k} w_t}$
  - $d_k^{\text{peak}} = \max_{t \in \mathcal{I}_k} d_t$
  - $d_k^{\text{p90}} = \text{weighted\_quantile}_{0.90}(\{d_t, w_t\}_{t \in \mathcal{I}_k})$

---

## 5. Stage C: Differentiable Critical-Skill Gauge Simulator

### 5.1 Skill-Independent Stamina / Fatigue State ($F_t \ge 0$)

Maintain a lightweight scalar fatigue state $F_t \ge 0$ (`F_0 = 0`) driven by sustained high-difficulty physical load and decaying exponentially during rests and easy sections:

$$\text{load}_t = \text{softplus}(d_t - d_{\text{fat}}) \cdot \frac{n_{\text{judged}, t}}{\max(\Delta\tau_t, 0.25)}$$

$$F_t = e^{-\Delta\tau_t / \tau_{\text{rec}}} F_{t-1} + \left(1 - e^{-\Delta\tau_t / \tau_{\text{rec}}}\right) \text{load}_t$$

$$d_t^{\text{eff}} = d_t + \gamma_F F_t, \qquad \gamma_F = \text{softplus}(\tilde{\gamma}_F) \ge 0, \quad \tau_{\text{rec}} = \text{softplus}(\tilde{\tau}_{\text{rec}}) + 2.0\text{ s}$$

- **Key monotonicity invariant:** Because $F_t$ does not depend on candidate player skill $s$, $d_t^{\text{eff}}$ is constant with respect to $s$. Therefore every gauge margin function below remains **strictly increasing in $s$**.
- Initialize $\gamma_F \approx 0.01$ and explicitly ablate $\gamma_F \equiv 0$ vs. learnable $\gamma_F \ge 0$ in 5-fold CV.

### 5.2 Skill-to-Error Response (IRT Logistic)

For a player of scalar ability $s \in \mathbb{R}$ playing sub-unit $t$:

$$p_t(s) = \sigma\!\left(\alpha (d_t^{\text{eff}} - s)\right), \qquad \alpha = \text{softplus}(\tilde{\alpha}) > 0$$

- Expected hits: $H_t(s) = n_{\text{judged}, t} (1 - p_t(s))$
- Expected misses: $M_t(s) = n_{\text{judged}, t} \, p_t(s)$
- Expected HCN interruption exposure: $U_t(s) = \text{hcn\_lane\_s}_t \cdot \sigma\!\left(\alpha (d_t^{\text{eff}} + \delta_{\text{hcn}} - s)\right)$

All three satisfy $\partial H_t / \partial s > 0$, $\partial M_t / \partial s < 0$, and $\partial U_t / \partial s \le 0$ strictly for active sub-units.

### 5.3 Per-Gauge Differentiable Dynamics ($G_t^{(g)}(s)$)

Let $\text{soft\_min}(x, c; \beta) = c - \beta^{-1}\log(1 + e^{\beta(c - x)})$ and $\text{soft\_max}(x, c; \beta) = c + \beta^{-1}\log(1 + e^{\beta(x - c)})$ (with sharp temperature $\beta = 2.0\text{ \%}^{-1}$). Both are $C^\infty$ smooth and have derivative in $(0, 1)$, strictly preserving monotonicity.

#### Groove Gauges: `EC` and `NC` (`Zasa`)

- Start at $G_0 = 22.0\%$, bounds $[2.0\%, 100.0\%]$, clear threshold $80.0\%$.
- Total-note recovery scaling (reflecting IIDX `TOTAL` mechanics, where denser songs recover less per note):
  $$r_g(N) = \frac{c_{\text{gain}, g}}{N + N_{0, g}}, \qquad c_{\text{gain}, g} > 0, \quad N_{0, g} > 0$$
- Per-step net update $\Delta_t^{(g)}(s) = r_g(N) H_t(s) - l_g M_t(s) - h_g U_t(s)$ with learnable positive parameters constrained to preserve physical ordering ($l_{\text{EC}} < l_{\text{NC}}$, initialized from community IIDX ratios: `NC` gain $\approx 260 / (N + 100)$, `NC` loss $\approx 4.5\%$, `EC` gain $\approx 1.2\times$, `EC` loss $\approx 0.75\times$).
- Recurrence:
  $$G_t^{(g)}(s) = \text{soft\_clamp}_{[2, 100]}\!\left(G_{t-1}^{(g)}(s) + \Delta_t^{(g)}(s)\right)$$
- Clear margin:
  $$m_g(s) = G_T^{(g)}(s) - 80.0$$

#### Survival Gauges: `HC` and `EXH`

- Start at $G_0 = 100.0\%$, upper ceiling $100.0\%$, survival threshold $0.0\%$.
- Per-step raw change:
  $$\Delta_t^{(g)}(s) = r_g H_t(s) - l_g M_t(s) - h_g U_t(s)$$
  Initialized from community IIDX DP constants (`DOMAIN.md`):
  - `HC`: $r_{\text{HC}} \approx 0.16$, $l_{\text{HC}} \approx 7.0$ (midpoint of `-5/-9` BAD/POOR), $h_{\text{HC}} > 0$.
  - `EXH`: $r_{\text{EXH}} \approx 0.16$, $l_{\text{EXH}} = l_{\text{HC}} + \text{softplus}(\tilde{\Delta l}_{\text{EXH}})$ (init $\approx 14.0$), $h_{\text{EXH}} = h_{\text{HC}} + \text{softplus}(\tilde{\Delta h}_{\text{EXH}})$ (init $\approx 2 \times h_{\text{HC}}$).
- **Exact Monotone 30% Low-Life Relief for `HC`:**
  Instead of a naive Euler factor $\rho(G_{t-1}) \cdot \text{drain}$ (which can become non-monotone in $G_{t-1}$ during large single-step drops), integrate piecewise-exactly across the $30\%$ boundary with relief ratio $\rho_{\text{low}} \in (0, 1)$ (initialized at `0.5`, learnable in `(0.2, 0.9)`):
  - For any $\Delta < 0$ starting from $G$: let $d_{30} = \text{softplus}(G - 30)$ be the cushion above $30\%$, and $e_{30} = \text{softplus}(-\Delta - d_{30})$ be the excess drain spent below $30\%$. Then the effective drop is:
    $$\Delta_{\text{eff}} = \Delta + (1 - \rho_{\text{low}}) \, e_{30}$$
  - Check exact monotonicity:
    - $\partial (G + \Delta_{\text{eff}}) / \partial G = 1 - (1 - \rho_{\text{low}}) \sigma'(-\Delta - d_{30}) \sigma(G - 30) \in [\rho_{\text{low}}, 1] > 0$ everywhere!
    - $\partial (G + \Delta_{\text{eff}}) / \partial \Delta = 1 - (1 - \rho_{\text{low}}) \sigma(-\Delta - d_{30}) \in [\rho_{\text{low}}, 1] > 0$ everywhere!
  - For `EXH`, $\rho_{\text{low}} \equiv 1.0$ (no low-life relief: $\Delta_{\text{eff}} = \Delta$).
- Upper ceiling only during trajectory roll-out (allowing $G_t < 0$ strictly below $s^*$ so margins remain smooth and strictly monotone without flat-zero dead zones; at $s = s^*$, $\min_t G_t(s^*) = 0 \implies G_t(s^*) \ge 0\ \forall t$):
  $$G_t^{(g)}(s) = \text{soft\_min}\!\left(G_{t-1}^{(g)}(s) + \Delta_{\text{eff}, t}^{(g)}(s),\ 100.0\right)$$
- Survival margin (smooth minimum over all active steps $t = 1 \dots T$ with $\tau_{\text{min}} = 1.5\%$):
  $$m_g(s) = -\tau_{\text{min}} \log\!\left(\frac{1}{T} \sum_{t=1}^T \exp\!\left(-\frac{G_t^{(g)}(s)}{\tau_{\text{min}}}\right)\right)$$
  (Note: subtracting $-\tau_{\text{min}} \log(1/T)$ or keeping plain negative LogSumExp $-\tau_{\text{min}} \log \sum_t \exp(-G_t/\tau_{\text{min}})$ ensures $m_g(s) \le \min_t G_t(s)$ and automatically penalizes *multiple* near-lethal choke points slightly more than a single isolated dip—which also matches real survival probability across repeated peaks!)

### 5.4 Differentiable Critical Skill $s^*_g$ via Batched Bisection + Implicit Function Theorem

Because $m_g(s; \theta)$ is continuous and strictly increasing in $s$ with $m_g(s_{\text{lo}}) < 0 < m_g(s_{\text{hi}})$ (bracket $[s_{\text{lo}}, s_{\text{hi}}] = [-15.0, 35.0]$):

1. **Forward pass (`torch.no_grad()`):** run $K = 24$ vectorized bisection steps over the whole batch simultaneously (`precision ≈ 3.0e-6`, zero intermediate autograd tape).
2. **Backward pass (1-step Implicit Function Theorem):**
   At the detached root $\hat{s}^* = \text{detach}(s^*_g)$, run **one** differentiable forward evaluation of $m = m_g(\hat{s}^*; \theta)$ and compute $\partial m / \partial s$ via `torch.autograd.grad(m.sum(), s_var)`:
   $$s^*_g = \hat{s}^* - \frac{m - \text{detach}(m)}{\max(\text{detach}(\partial m / \partial s),\ \epsilon)}$$
   This returns the exact forward value $\hat{s}^*$ and exact implicit gradient $\partial s^*_g / \partial \theta = -(\partial m / \partial \theta) / (\partial m / \partial s)$ in $O(1)$ memory with respect to bisection depth.

### 5.5 Anchored Per-Gauge Scale Calibration

| Gauge | Mapping from $s^*_g$ | Regularization / Constraint |
| --- | --- | --- |
| **`HC`** | $\hat{y}_{\text{HC}} = s^*_{\text{HC}}$ | **Exact identity anchor** — uniquely identifies the scale of both $s^*$ and segment difficulty $d_t$ in Ereter DP12 units. |
| **`EC`** | $\hat{y}_{\text{EC}} = a_{\text{EC}} s^*_{\text{EC}} + b_{\text{EC}}$ | $a_{\text{EC}} = \exp(\tilde{a}_{\text{EC}}) > 0$; L2 penalty $\lambda_{\text{cal}} \left[(a_{\text{EC}} - 1)^2 + b_{\text{EC}}^2\right]$ so gauge physics explains the bulk of `HC - EC`. |
| **`EXH`** | $\hat{y}_{\text{EXH}} = a_{\text{EXH}} s^*_{\text{EXH}} + b_{\text{EXH}}$ | $a_{\text{EXH}} = \exp(\tilde{a}_{\text{EXH}}) > 0$; L2 penalty $\lambda_{\text{cal}} \left[(a_{\text{EXH}} - 1)^2 + b_{\text{EXH}}^2\right]$. |
| **`NC (Zasa)`** | $\hat{y}_{\text{Zasa}} = \psi_{\text{Zasa}}(s^*_{\text{NC}})$ | Strictly monotone 4-knot piecewise-linear spline (`softplus` knot slopes) mapping Ereter-scale $s^*_{\text{NC}}$ onto Zasa's `11.6–12.7` scale. |

---

## 6. Loss Function & Optimization Recipe

### 6.1 Multi-Gauge Loss (Scale-Balanced + Missing-Label Masked)

For each gauge $g \in \{\text{EC}, \text{HC}, \text{EXH}, \text{Zasa}\}$ with mask $v_{i,g} \in \{0, 1\}$ (ready for future DP10–11 `Zasa`-only expansion) and train-fold target standard deviation $\sigma_g$:

$$\mathcal{L}_{\text{reg}} = \sum_{g} w_g \cdot \frac{\sum_i v_{i,g} \, \text{Huber}_{\delta_g}\!\left(\frac{\hat{y}_{i,g} - y_{i,g}}{\sigma_g}\right)}{\max(\sum_i v_{i,g}, 1)}$$

- Default gauge weights: $w_{\text{EC}} = 1.0,\ w_{\text{HC}} = 1.0,\ w_{\text{EXH}} = 1.0,\ w_{\text{Zasa}} = 0.5$ (lower weight on `Zasa` because it has only 10 discrete 0.1-step bins vs. ~490 unique continuous values per Ereter gauge).
- Huber delta: $\delta_g = 0.5$ in standardized units (`~1.0` Ereter point, `~0.10` Zasa point), protecting against noisy outlier community ratings.
- **Cross-gauge gap auxiliary loss (Ereter pairs):**
  $$\mathcal{L}_{\text{gap}} = \lambda_{\text{gap}} \left[ \text{Huber}\!\left(\frac{(\hat{y}_{\text{HC}} - \hat{y}_{\text{EC}}) - (y_{\text{HC}} - y_{\text{EC}})}{\sigma_{\text{HC}-\text{EC}}}\right) + \text{Huber}\!\left(\frac{(\hat{y}_{\text{EXH}} - \hat{y}_{\text{HC}}) - (y_{\text{EXH}} - y_{\text{HC}})}{\sigma_{\text{EXH}-\text{HC}}}\right) \right]$$
  Directly supervises the gauge-mechanics residual (choke-point vs. ending/recovery spread, default $\lambda_{\text{gap}} = 0.25$).
- **Calibration anchor regularization:** $\mathcal{L}_{\text{cal}} = \lambda_{\text{cal}} \sum_{g \in \{\text{EC}, \text{EXH}\}} \left[(a_g - 1)^2 + b_g^2\right]$ (default $\lambda_{\text{cal}} = 0.05$).
- **Total loss:** $\mathcal{L} = \mathcal{L}_{\text{reg}} + \mathcal{L}_{\text{gap}} + \mathcal{L}_{\text{cal}}$.

### 6.2 Training & Regularization

- Optimizer: `AdamW`, scorer `lr = 1e-3`, `weight_decay = 2e-2` (higher decay `5e-2` on signed handedness projection); gauge physics parameters `lr = 5e-3`, `weight_decay = 0.0` (kept within physically valid domains via smooth transforms).
- Batching: mini-batches of 32 charts (padded over sub-units with explicit `valid_mask`), `~80–120` epochs with cosine LR schedule and early stopping on fold validation loss.
- Compute: Because Stage A features are cached once per chart (~`25 MB` for 622 non-test DP12 charts), a full `5-fold × 3-seed` run trains **locally in ~1–2 minutes** without requiring remote GPU jobs.

---

## 7. Evaluation Protocol, Baselines & Ablation Plan

All evidence types remain strictly separated (`AGENTS.md`): synthetic unit checks, 5-fold CV on `train`, untouched `val` lock-in, and human qualitative inspection of segment curves. **`test` (143 DP12 charts) is never read or touched.**

### 7.1 Splits & Metrics

- **Inner selection:** Song-grouped 5-fold CV (`GroupKFold` on `song_group_id`) over `train` DP12 (`494` charts), repeated across **3 seeds** (`42, 43, 44`). Feature scalers (`x_exp`, backbone means) are fitted strictly inside each training fold.
- **Outer lock-in:** Once architecture and hyperparameters are frozen, train 3-seed models on full `train` (`494` charts, or 5-fold CV ensemble evaluated cleanly) and evaluate once on untouched `val` (`128` DP12 charts).
- **Reported metrics (per gauge + cross-gauge):**
  - Per-gauge **MAE**, **RMSE**, **Spearman $\rho$** on `EC`, `HC`, `EXH`, `Zasa` (in original rating units!).
  - **Cross-gauge gap MAE & Spearman $\rho$** on `HC - EC` and `EXH - HC` (proves the simulator predicts gauge-specific choke-point vs. ending mechanics rather than a constant offset).
  - **Monotonicity violation rate:** fraction of charts violating $\hat{y}_{\text{EC}} < \hat{y}_{\text{HC}} < \hat{y}_{\text{EXH}}$.

### 7.2 Controlled Baselines & Ablation Ladder

Change one variable at a time against matched 5-fold CV / 3-seed controls:

| Model | Purpose |
| --- | --- |
| **B0 — Tempo/Density Ridge** | Chart-level BPM + note density + peak 1s density + HCN fraction → linear/Ridge per gauge. Mandatory tempo-controlled floor (`GOALS.md`). |
| **B1 — Explicit-Only + Gauge Simulator** | Same Stage C simulator + Stage B MLP using **only `x_exp`** (no frozen Stage 1/2 backbone). Isolates the value of the pretrained `H3 + DPFusion` backbone. |
| **B2 — Backbone + Explicit + Non-Simulator Pooling** | Same frozen Stage 1/2 + `x_exp` features, replacing Stage C simulator with structured analytical pooling (global mean + multi-temp LSE peaks + ending mean + HCN peak → per-gauge head). Isolates the value of stateful gauge simulation. |
| **M0 — Full System (`γ_F = 0`, no stamina)** | Side-aware frozen Stage 1/2 + `x_exp` → sub-unit $d_t$ → Differentiable Gauge Simulator (`γ_F = 0`) → anchored calibration. |
| **M1 — Full System + Stamina State (`γ_F ≥ 0`)** | Adds skill-independent stamina state $F_t$ inside Stage C. |
| **Ablation A1 — Segment 1:1 vs. Sub-Unit Granularity** | Pool directly to `ChartSegment` level before Stage B/C (`1 d_k` per segment) vs. sub-unit $d_t$ rollup. Quantifies peak-dilution gain on `HC`/`EXH`. |
| **Ablation A2 — Mirror-Invariant vs. Side-Aware (`1P - 2P`)** | Drop signed `1P - 2P` features to verify handedness signal on `HC`/`EXH`/`EC`. |
| **Ablation A3 — Future Follow-ups (separate `exp/*`)** | (1) Chart-level `softmin(regular, FLIP)`; (2) Adding DP10–11 `Zasa`-only charts (`+1,235` train charts); (3) Multi-seed backbone ensemble (`seed 42/43/44` Run 9 checkpoints). |

---

## 8. Interactive Diagnostic HTML Viewer Design

To inspect whether learned common difficulties $d_t / d_k$ and simulated gauge curves match real IIDX DP play-feel (strictly on non-test `train` OOF / `val` charts, saved under gitignored `runs/`):

- **Chart selector & summary header:** Title, difficulty, actual vs. predicted `(EC, Zasa, HC, EXH)` ratings, actual vs. predicted gaps `(HC - EC, EXH - HC)`, and split provenance (`val` or `train-OOF`).
- **Synchronized multi-track timeline (horizontal physical seconds + bar markers + `ChartSegment` alternating shading with `split_reason` labels):**
  1. **Common Difficulty Track:** stepped sub-unit $d_t$ curve, overlaid with `ChartSegment` horizontal bars ($d_k^{\text{mean}}$ and $d_k^{\text{peak}}$ markers) and effective difficulty $d_t^{\text{eff}} = d_t + \gamma_F F_t$ shading.
  2. **Physical Load & HCN Track:** note density (`notes/s`) + highlighted `HCN` (red) vs. `CN` (blue) vs. `soflan` (amber) bands.
  3. **Simulated Gauge Trajectories Track ($0–100\%$):** four curves $G_t^{(g)}(s^*_g)$ evaluated at each gauge's predicted critical skill (`EC` green, `NC` blue, `HC` orange with 30% relief line, `EXH` red), explicitly marking the `HC`/`EXH` choke-point $\arg\min_t G_t$ and `EC`/`NC` final 80% crossing.
- **Click-to-inspect SVG excerpt:** clicking any `ChartSegment` renders its existing physical-`ms` 16-lane DP chart strip (reusing `iidx_dp/render_chart.py`) alongside the segment's $d_k^{\text{mean}}$, $d_k^{\text{peak}}$, and top physical contributors.

---

## 9. Proposed Module & Test Layout (`exp/dp-difficulty`)

Keep modules flat under `iidx_dp/` with one clear responsibility each:

| File | Responsibility |
| --- | --- |
| `iidx_dp/difficulty_features.py` | `SubUnit` builder from `ChartSegment`/`AtomicUnit`, frozen Stage 1/2 side-aware extraction, 38-dim explicit difficulty features (`CN` vs. `HCN` separated), physical metadata `m_t`, and `.npz` feature cache with `allow_test=False` and corpus/checkpoint SHA guards. |
| `iidx_dp/gauge_sim.py` | Pure PyTorch differentiable stamina integrator $F_t$, IRT response, exact monotone `EC`/`NC`/`HC`/`EXH` trajectories, batched bisection + IFT `s*_g` solver, and anchored monotone calibration heads. |
| `iidx_dp/difficulty_model.py` | Stage B segment-local scorer $f_\theta$ (`SubUnit` → $d_t$ + `ChartSegment` rollup) composed with `gauge_sim.py` and multi-gauge loss (`Huber + gap + cal`). |
| `iidx_dp/train_difficulty.py` | Song-grouped 5-fold CV trainer (`train`), baselines (`B0`/`B1`/`B2`), multi-seed aggregation, and untouched `val` lock-in evaluator. |
| `iidx_dp/render_difficulty_report.py` | Self-contained HTML diagnostic viewer for per-chart segment difficulty curves, gauge trajectories, and SVG segment inspection (`test` sealed). |
| `tests/test_gauge_sim.py` | Offline synthetic tests: strict monotonicity of $m_g(s)$ in $s$ across 30% HC relief & large drains; bisection root accuracy (`|m(s*)| < 1e-4`); **finite-difference `gradcheck` of IFT backward pass**; synthetic gauge physics invariants (early peak hurts `HC`/`EXH` more than `EC`; late peak hurts `EC`/`NC`; `HCN` hurts `HC`/`EXH` disproportionately; rest between two peaks lowers `HC` difficulty; `EXH` > `HC` on short spikes). |
| `tests/test_difficulty_features.py` | Offline synthetic tests: sub-unit splitting on slow `> 2.5 s` bars, holds spanning sub-unit/segment boundaries, `CN` vs. `HCN` separation, `1P`/`2P` signed asymmetry sign-flip under `1P↔2P` swap, strict segment locality (mutating segment $k+2$ leaves segment $k$ features & $d_k$ bit-identical), and `SealedSplitError` enforcement on `test`. |
