# Stage 1: mathematical implementation audit

Reference: F. Martinuzzi (2025), Chaos 35, 091108, DOI 10.1063/5.0288751,
Section II B and Table I. The published PDF was read alongside `mesncd.jl`
commit `79160ecebf67c2e8101b7e0d0f8312d608c47cc9`, `src/training.jl`,
and its declared ReservoirComputing.jl v0.11.2 dependency, commit
`934acff15b2d0e174155595d61a69b4d40fec03e` (`src/esn/esn_inits.jl`, `src/esn/inits_components.jl`).

## Orientation and boundary rules

Below indices are **one-based** and `W[target, source]` defines source → target.
Every unlisted entry is zero. Assignments replace rather than sum duplicate
edges. Out-of-range indices are omitted; only explicitly cyclic entries wrap.
All listed weights equal 0.1 in paper mode. Exploratory mode changes their
common positive magnitude, without spectral normalization.

| Architecture | Nonzero matrix entries | Count for N ≥ 3 |
|---|---|---|
| DL | W[i+1,i], i=1…N−1 | N−1 |
| DLB | DL plus W[i,i+1], i=1…N−1 | 2(N−1) |
| SC | DL plus W[1,N] | N |
| CJ | SC plus W[i,i+δ] and W[i+δ,i], i=1,1+δ,…≤N−δ | N+2 floor((N−1)/δ), for 2≤δ≤N−2 |
| SLC | SC plus W[i,i], all i | 2N |
| SLFB | SC plus W[i,i], odd i; W[i,i+1], even i<N | N+ceil(N/2)+floor((N−1)/2) |
| SLDB | DL plus W[i+2,i], i≤N−2; all diagonal entries | 3N−3 |
| SLFC | W[i+2,i], i≤N−2; all diagonal entries | 2N−2 |
| FC | W[i+2,i], i≤N−2 only | N−2 |
| DC | SC plus W[i,i+1], i<N, and W[N,1] | 2N |

Counts describe distinct entries; CJ δ=1 or δ=N−1 overlaps existing cycle edges, and
N=1 or 2 creates further overlaps. The implementation handles these as sets.
DL and FC are strictly lower triangular and nilpotent: their spectral radius
is zero for every finite magnitude. FC is two disconnected parity chains.
SLFC has no immediate-neighbor path. SLDB's second subdiagonal remains below
the diagonal despite the architecture's name.

## Resolved ambiguities and source disagreements

* The PDF leaves CJ jump placement and δ unspecified. v0.11.2 `add_jumps!`
  uses i=1:δ:N−δ with no closing jump, default δ=3. We adopt this convention.
* The PDF explicitly gives SLDB W[i+2,i]. The library calls
  `backward_connection!`, which writes W[i,i+2]. We prioritize the PDF.
* The PDF explicitly gives SLFB W[i,i+1] for even i. The library instead
  writes W[i−1,i] for even i. We prioritize the PDF's even target index.
* π signs: v0.11.2 removes the decimal point and defaults `start=1`, so
  its first sampled digit is the first fractional digit (1). Odd → negative,
  even → positive, columns traversed first. We compute enough digits with
  an isolated arbitrary-precision context rather than float64 π.
* N=1/2 and nondivisible input blocks are extensions: omit unavailable edges,
  merge duplicate edges, and split random input rows into balanced contiguous
  blocks. No undocumented wrap links are added.

## Dynamics and readout

x[t]=(1−α)x[t−1]+α tanh(Wx[t−1]+Win u[t]+b).
Paper mode resolves α=1, all deterministic edge magnitudes=0.1,
Win=±0.01 and b=1; random mode uses zero bias and input magnitude bound 0.1.
N remains adjustable: only N=300 matches the paper's reservoir size.
The random baseline uses independent uniform weights with Bernoulli occupancy
(self-links allowed), then spectral scaling. Zero-radius normalization to a
positive target raises a useful error, never inserts artificial edges.

The readout is state-only ridge, computed by SVD. The paper's Eq. 3 has a
state-matrix orientation inconsistency; we solve min_B ||XB−Y||²+β||B||²
for row-sample X. At β=0 use the numerical Moore–Penrose solution.
The published training code additionally uses `PaddedStates` and `NLAT2`;
this release implements the paper's Eq. 2 state-only readout and documents
that distinction. We do **not** claim exact reproduction of published results.

## Verification

Literal six-node matrix-entry oracles cover all ten architectures; boundary
checks cover N=1,2,3,5,10. Separate tests check π traversal, random seeds,
zero-radius handling, an analytic scalar recurrence, full-leak recurrence,
and ridge coefficients against scikit-learn and independent least squares.
Run `python -m pytest -q` to execute them.

No spectral-radius threshold alone is claimed to guarantee the echo state
property. Empirical forgetting experiments are finite-input observations.
