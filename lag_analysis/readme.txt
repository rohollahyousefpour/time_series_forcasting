
 3. Methods

To characterize how flow signals propagate from upstream to downstream, three complementary approaches were employed:
 3.1 Prewhitened Cross-Correlation Function (CCF)

The Cross-Correlation Function (CCF) is a statistical tool that measures the correlation between two time series $X_t$ (upstream) and $Y_t$ (downstream) across a range of time shifts (lags). For hydrological applications, it indicates the time delay at which upstream changes are most strongly reflected downstream.

Mathematical Basis:

$$
\rho_{XY}(k) = \frac{\text{Cov}(X_t, Y_{t+k})}{\sigma_X \sigma_Y}
$$

where $k$ is the lag in time steps, $\sigma$ are standard deviations, and Cov denotes covariance.

Problem of Autocorrelation:
Hydrological time series are highly autocorrelated (i.e., today’s flow depends on yesterday’s flow). This autocorrelation can dominate the CCF and give misleading results.

Prewhitening Solution:
Each series is first transformed to remove its AR(1) component using the Yule–Walker method. This step “whitens” the series by removing slow trends and leaving residual variations. CCF is then computed on these residuals.

Interpretation:

* A statistically significant positive peak at lag $k$ indicates that downstream responds to upstream after $k$ time steps.
* In this study, 15-minute intervals correspond to 0.25 hours per step.

---

 3.2 Event-Based Lag Distribution

Concept:
Instead of global statistics, this method focuses on individual flow “events” (e.g., rising limbs after rainfall). It measures lag for each event separately, building a distribution of delays.

Steps:

1. Event detection:

   * Upstream events are identified by sharp increases in flow rate.
   * A first-difference series is computed, standardized as a z-score.
   * Events are flagged when $z > 1.0$, representing significant rises.

2. Matching downstream responses:

   * For each upstream event, the nearest significant rise in the downstream series is identified.
   * The difference in timestamps gives the event lag.

3. Distribution analysis:

   * Collect all event lags across the dataset.
   * Build a histogram and compute summary statistics (median, interquartile range, tails).

Advantages:

* Provides insight into variability across different hydrological conditions.
* Reveals whether travel time is stable or dependent on event size/magnitude.

---

 3.3 ARX (AutoRegressive with eXogenous input) Impulse Response

Concept:
The ARX model explicitly models the downstream flow as a function of both:

* its own autoregressive history (internal persistence), and
* lagged upstream input (exogenous driver).

Model Formulation:

$$
Y_t = \sum_{i=1}^p a_i Y_{t-i} + \sum_{j=0}^q b_j X_{t-j} + \epsilon_t
$$

where:

* $Y_t$: downstream flow at time $t$,
* $X_t$: upstream flow,
* $a_i$: autoregressive coefficients,
* $b_j$: exogenous input weights,
* $\epsilon_t$: error term.

Impulse Response:
Once fitted, the model can be “shocked” with a unit impulse at the upstream input (i.e., a sudden increase of 1 unit at $t=0$). The Impulse Response Function (IRF) shows how this disturbance propagates downstream over subsequent time steps.

Interpretation:

* A sharp spike at lag 0 → immediate effect.
* A gradual distributed response → diffused, delayed propagation.
* Peak lag of IRF ≈ effective travel time.


1. Prewhitened CCF (U→D)

The peak correlation in the U→D plot is small (≈ 0.08), but it occurs at positive lags of around 2 hours (≈ 8 steps × 15 min).

Interpretation: when upstream rises, the downstream shows a detectable but weakly correlated rise about 2 hours later.

2. Event-Based Lag Distribution (U→D)

Histogram shows:

Many events clustered at 30–90 minutes,

A long tail stretching to 5–10 hours.

Median lag: ~2 hours.

Interpretation: for typical events, the U→D delay is ~2 hours, but in some events (likely high storage or low gradient conditions), the lag extends much longer.

3. ARX Impulse Response (U→D)

The impulse response is diffuse, with oscillatory contributions spread across 1–6 hours.

The “best lag” reported by ARX fitting is also about 2 hours.

Interpretation: upstream has no sharp single-time impact, but its effect is distributed across several hours, centered around 2.