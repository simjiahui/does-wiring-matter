# Mathematical and evaluation conventions

## Recurrent dynamics

We use float64 column states and `W[target, source]`. The recurrence is

    x[t] = (1−α)x[t−1] + α tanh(W x[t−1] + Win u[t] + b).

At α=1 this is the paper's non-leaky update. Initial state is zero for fitting.
Topology rules, edge counts and source disagreements are listed in
[the implementation audit](IMPLEMENTATION_AUDIT.md). Graph degree counts include
self-loops once in each directed in/out degree. Matrix entries, not the network
name, determine direction and boundary behavior.

Paper mode fixes deterministic magnitude=0.1, input magnitude=0.01,
π fractional digit signs (odd negative, even positive), column-major traversal,
bias=1, α=1 and CJ stride=3. Paper random mode uses zero bias, independent
uniform nonzero weights, Bernoulli connection probability and scaled spectral
radius; inputs connect balanced contiguous node blocks to separate channels.
Exploratory mode uses shared adjustable leak, bias and input magnitude; random
inputs are dense uniform, deterministic inputs retain π signs. Seeds control
random weights, data noise and diagnostic subsampling. Deterministic matrices
ignore seeds. Seeded results may differ by floating-point roundoff across BLAS
implementations; exact bitwise equality across hardware is not promised.

No deterministic matrix is spectrally normalized. DL and FC have zero spectral
radius even at large weights. Random normalization refuses positive-radius
scaling of a zero-radius draw. Radius zero explicitly returns a zero matrix.
A radius below one alone does **not** universally imply the echo state property.

## Readout

Rows of X are states, rows of Y are one-step targets. Ridge minimizes
`||XB−Y||²_F + β||B||²_F`. With `X=U diag(s) Vᵀ`, coefficients are
`B=V diag(s/(s²+β)) UᵀY`. At β=0, use the SVD pseudoinverse with a
machine-precision rank threshold. No state bias, input concatenation or
nonlinear feature augmentation is silently appended. This follows Eq. 2 and
differs from the published code's PaddedStates/NLAT2 configuration.

## Temporal alignment and data isolation

For T observations, a=floor(0.6T), b=floor(0.8T):

| Partition | Input indices | Target indices | Purpose |
|---|---|---|---|
| Train | 0…a−2 | 1…a−1 | Fit scaler on y[:a], fit ridge after washout |
| Validation | a−1…b−2 | a…b−1 | Select β only |
| Test | b−1…T−2 | b…T−1 | Report held-out errors |

The standardizer is fit only on training observations. State evolution moves
forward across boundaries, without fitting on validation or test. The readout
is not retrained on validation after selection. Teacher-forced test predicts
from real past observations; autonomous test starts from y[b−1] once, then
uses only predictions as inputs. Both start from the same state after consuming
through y[b−2], so the first prediction targets y[b]. Training washout defaults
to 50, independent of each generator's physical transient discard.

Exploratory β candidates are {10⁻⁸,10⁻⁶,10⁻⁴}; paper mode uses Table I's
10⁻¹…10⁻¹⁷ for deterministic reservoirs, and {0,10⁻¹…10⁻¹⁰} for random.
Selection minimizes teacher-forced validation NRMSE. This is **not** the paper's
four-fold, attractor-focused optimization on 7,000 training and 2,500 test
samples across 91 systems. Interactive defaults prioritize fast demonstrations.

RMSE and MAE aggregate all channels in original physical units. NRMSE is the
root mean square of errors divided by each channel's training standard deviation.
As in StandardScaler, constant training channels have unit scale for numerical
processing. The standalone metric returns NaN for explicitly zero scales.
A singular ridge design is handled by SVD. Nonfinite input and excessive
numerical rollout magnitude are rejected with an actionable app message.

## Data generators

* Noisy sine: sin(0.06t)+0.3sin(0.017t)+iid N(0,0.03²), Δt=1.
* NARMA10: iid U(0,0.5) driving input, standard 10-step recurrence, 300-step burn.
  The app forecasts the output series autoregressively. It cannot observe future
  stochastic driving input. This is explicitly **not** the conventional
  exogenous-input NARMA10 task, so scores should not be compared to that literature.
* Mackey–Glass: β=0.2, γ=0.1, delay=17, exponent=10, history=1.2.
  Fixed h=0.1 method of steps with RK4 stages and linearly interpolated delayed
  history. Outputs every 1 time unit after 300 time units of transient. The
  interpolation limits global order; this is not the Julia paper's ODE solver.
* Lorenz: (σ,ρ,β)=(10,28,8/3), initial (1,1,1), transient 30, Δt=0.02.
* Rössler: (a,b,c)=(0.2,0.2,5.7), initial (1,1,1), transient 100, Δt=0.1.

Both ODEs use SciPy DOP853, rtol=1e−9, atol=1e−11, evaluated on a uniform
time grid. Solver success and shape are checked. These are representative
systems; no adaptation of the paper's supplementary dataset is claimed.

## Geometry, memory and forgetting

Center reservoir states before computing covariance `C=XcᵀXc/(T−1)` and SVD.
Participation ratio is `(tr C)² / tr(C²)`; zero covariance is defined as zero.
It measures state-space variance distribution, not graph complexity or fractal
dimension. Reservoir spectra are not spectra of the physical attractor.

Linear memory capacity uses iid U(−1,1), length 2,400, delay targets k=1…20,
first 60% for readout fitting, last 40% for evaluation, washout=100, β=10⁻⁶.
For each k, compute squared held-out Pearson correlation with u[t−k]. Constant
predictions yield score zero. The sum has finite-sample chance bias and depends
on delay range, ridge, drive amplitude and reservoir size. It is not training R².

Empirical forgetting compares identical drive from ±0.5 initial states. Distance
is Euclidean. A plotting floor of 10⁻¹⁶ makes exact zeros visible on a log axis;
the saved arrays retain true zeros. Finite-drive forgetting cannot prove ESP.

Attractor diagnostics include mean and standard-deviation differences, marginal
Wasserstein distance, symmetric nearest-neighbor cloud distance, and lag-one
correlation error. All spatial errors use training-channel scales. Cloud distance
uses at most 600 seeded samples, in a common coordinate frame, without fitting
on test data. These estimates depend on sample length, time step and optional
rollout transient discard. Constant trajectories have undefined lag correlation.
No correlation dimension or Lyapunov estimator is provided. Neither low pointwise
error nor one favorable cloud metric proves faithful attractor reconstruction.

## Explainer study and matched comparisons

`fair.py` and `examples/run_explainer_study.py` produce `data/explainer.json`.
Each wiring is rescaled to the same spectral radius ("feedback strength"). DL and
FC are nilpotent, so they use that value as their connection weight instead, which
equals the weight of a simple cycle at the same radius. Leak is 1 throughout.

Memory: N=60, input magnitude 0.1, zero bias, delays 1…40, 20 repeats, otherwise as
above. A wider check covers N={30,60,120}, radius {0.5,0.7,0.9,0.95} and input
magnitude {0.03,0.1,0.3}, with five repeats each.

Prediction: five signals (Mackey–Glass, Lorenz, Rössler, noisy sine, output-only
NARMA10), each with 20 windows of 2,000 samples: consecutive windows for the first three,
new random draws for the others. Only the first channel is observed. A separate
readout predicts z[t+h] directly for each h in {1,5,10,20}, with a chronological
60/20/20 split by target. Every wiring chooses by validation error among radius
{0.5,0.7,0.9}, input magnitude {0.1,0.3,1}, bias {0,0.5} and ridge 10⁻¹…10⁻⁹. The
readout includes an intercept, unlike the lab's. The linear baseline chooses among 5,
20 and 60 lags with the same ridge grid. Errors are divided by the training standard
deviation. The random reservoir and its input weights are redrawn for every repeat.
