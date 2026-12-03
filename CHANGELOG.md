# Changelog

## 2026-12-02 — Closure residuals propagated; latent predictor back to the catalogue prediction

- **Closure propagation** (`scripts/closure_propagation.py`,
  `montecarlo.mc_kappa_raw(amp_scale=)`): every foreground galaxy's
  convergence is scaled by the one-halo closure ratio A_1h of its lens
  bin (4 BOSS×KiDS + 5 DESI bins), interpolated in lens redshift or in
  stellar mass, and each sight line re-evaluated with common random
  numbers. Joint amplitudes, catalogue prediction → closure-scaled:
  weighted 0.881 → 0.872–0.889; latent 1.247 → 1.232–1.261 (classical),
  0.880 → 0.879–0.887 (Berkson). So the closure residuals move the
  amplitude by ≤ 1%; they partly cancel (A_1h 0.94–0.98 below z = 0.3,
  1.16–1.18 at z = 0.5–0.6). A uniform +10% on the galaxy tier moves it
  by 1–4% (the cluster tier carries much of the leverage). The DESI LRG
  z = 0.6–0.8 bin (A_1h = 1.43 ± 0.03, HSC only), not previously quoted
  in the paper, changes nothing at the third decimal.
- **The halo-chain term (0.10 at A = 0.79, 13%) is therefore
  conservative** and is kept; it is now supported by a propagation
  rather than asserted.
- **Latent predictor reverted to the catalogue κ_ext**
  (`prep_arrays(predictor="catalog")`, the default). The conditional-mean
  correction adopted earlier today raised the galaxy tier by 6% in slope
  on a halo-posterior argument, but stacked lensing IS the conditional
  mean, and the closure ratios at z < 0.4 (0.94–1.03) do not show that
  excess. `predictor="conditional_mean"` is kept as a recorded variant
  (latent 1.165 / 0.854, weighted 0.845): a 3–7% difference that sits
  inside the halo-chain term. The posterior-based Berkson variance, the
  posterior-width error and the recovery test are unchanged in kind.
- **Results:** joint latent 1.25 ± 0.32 (stat) ± 0.30 (sys) with the
  cluster scatter classical, 0.88 ± 0.19 ± 0.26 with it Berkson (under
  which the latent fit returns the weighted amplitude). DES / Union3.1 /
  Pantheon+: 1.50 ± 0.40 / 0.65 ± 0.69 / 0.81 ± 0.88 and 0.90 ± 0.24 /
  0.83 ± 0.37 / 0.84 ± 0.61. All noise as classical: 1.73. Recovery on
  the new design: A = 1 → 0.99, 0.95, 1.08; coverage 66–71% (1σ),
  94–96% (2σ); estimator term 7.8%.
- The diffuse-mass bias reverts to (−0.08 ± 0.10) A (the mock's
  A_mock = 1.08 ± 0.10 against the catalogue prediction).

## 2026-12-02 — Latent amplitude bracketed over the cluster mass-error model; selection sign

- **Cluster richness–mass scatter read two ways**
  (`latent_fit.prep_arrays(cluster_scatter=)`). The noise model called it
  classical (the catalogue mass is a noisy measurement), while the cluster
  prediction is marginalized over it as if the catalogue mass were the mean
  true mass at that richness, which is the Berkson assumption. The data
  cannot choose and the latent amplitude depends on it:
  - classical: joint 1.17 ± 0.30 (stat) ± 0.29 (sys); DES / Union3.1 /
    Pantheon+ 1.33 ± 0.39 / 0.71 ± 0.63 / 0.78 ± 0.84;
  - Berkson: joint 0.85 ± 0.19 (stat) ± 0.26 (sys); 0.86 ± 0.23 /
    0.83 ± 0.36 / 0.82 ± 0.59.
  The weighted fit against the same predictor is 0.85 ± 0.18, so the
  latent correction above it is almost entirely the cluster term. Both
  are reported; neither is "the" measurement. λ_mock and the mock-corrected
  1.30 ± 0.33 assume the classical reading (the mock's noise is classical
  by construction). Other splits tried: zero-point variance dropped from
  the classical term, no change; half of the classical variance moved to
  Berkson, 1.06; half of Berkson moved to classical, 1.46.
- **Selection near the flux limit attenuates the slope; it does not mimic
  a signal.** Detection selects on brightness, the regression's response,
  and truncating the response shallows a real slope and cannot create
  one. The manuscript and the notes in `referee_tests.py` said the
  opposite. The redshift-complete refit (0.94 ± 0.27 against 0.88 ± 0.19;
  +0.06 ± 0.19) moves the way attenuation predicts, without significance.
- Checks run for the same review, no change to results: a third
  permutation null that shuffles standardized residuals with errors and κ
  in place gives 0 of 10⁶ and a null width of 5.1σ (within-cell
  corr(κ, MUERR) = −0.03); fitting κ jointly with x₁, c and p_high moves
  the Union3.1 slope by +0.010 ± 0.096.

## 2026-12-02 — Latent regression: posterior noise model, calibrated error

Prompted by the review of the Union3.1 draft: the latent fit is now
specified, validated, and uses a noise model consistent with the halo
model. The weighted fits and the κ catalogues are unchanged.

- **Halo-posterior Monte Carlo** (`scripts/berkson_calibration.py`,
  `montecarlo.mc_kappa_raw(smhm_draw=)`): per sight line, the mean and
  variance of the galaxy-tier convergence over the full posterior
  P(log M_h | log M*) plus concentration scatter, against the point
  prediction, with common random numbers. The posterior is 0.1 dex wide
  at log M* = 10 and 0.4–0.5 dex above 11; the noise Monte Carlo drew a
  fixed 0.18 dex.
  - The point prediction (NFW at the posterior-mean log M_h) is below
    the conditional mean: galaxy-tier slope ×1.057 ± 0.036 (DES 1.05,
    Union3.1 1.09, Pantheon+ 1.09).
  - The galaxy-tier Berkson variance is 2.4× larger with the posterior.
- **Latent fit** (`latent_fit.prep_arrays`): predictor = κ_ext +
  (posterior mean − point value); galaxy Berkson variance from the
  posterior draws. Amplitude grid widened to [−4, 6] (the old [−1, 3]
  clipped the Union3.1 and Pantheon+ posteriors by 0.01–0.02).
- **Error** (`snkappa/latent.py`): the posterior standard deviation.
  The earlier posterior (+) bootstrap double-counted (83–88% coverage in
  simulation). Multiplied by the block/independent bootstrap ratio where
  that exceeds one: 0.92–1.03 over five seeds of 1000 resamples for the
  joint fit, i.e. no measurable shared-noise inflation (1.01 in the
  tracked run; 400 resamples are too few to see this).
- **Recovery test** (`scripts/latent_recovery.py`, simulations on the
  real design): A = 0 recovered within 0.02; A = 1 recovered as 0.995,
  0.959 and 1.081 (each ± 0.011) for Gaussian, reshuffled-empirical and
  sight-line-matched latent distributions; posterior coverage 65–71%
  (1σ), 92–97% (2σ). The 8.1% offset enters the systematic budget
  (`referee_tests.budget`): 16% → 18% multiplicative.

**Results**
- Joint latent A = 1.17 ± 0.30 (stat) ± 0.29 (sys) (was 1.28 ± 0.45 ±
  0.29). DES / Union3.1 / Pantheon+: 1.33 ± 0.39 / 0.71 ± 0.63 /
  0.78 ± 0.84.
- Weighted fit against the conditional-mean predictor: 0.85 ± 0.18
  (0.88 ± 0.19 against the catalogue prediction, unchanged).
- All noise treated as classical: joint 1.63 (+40%), DES 1.90.
- The mock's A_mock = 1.08 ± 0.10 is measured against the point
  prediction; ~4% of it is the conditional-mean term, leaving a
  diffuse-mass correction of −0.04 ± 0.11 on A.
- Exact vs. linear prediction: −3.4% = −2.1% (κ²) − 0.6% (shear) − 0.8%
  (cross term from zero-pointing the magnitude of the raw sums); the
  earlier "1.4% shear" was the last two together.

**Caveat:** the conditional-mean correction uses the wide-field mass
estimator everywhere and is approximate in the deep-NIR fields.

**Permutation null with weights carried** (`permutation_slopes(paired=
True)`, `joint_fit.py`): the published null shuffles residuals while the
weights stay in place, which widens it where errors differ within a
cell. Shuffling κ against fixed (residual, error) pairs, the exact test,
gives 0 of 10⁶ beyond the data (p < 10⁻⁶) and a null width of 5.0σ,
against 10 of 10⁶ (4.3σ) for the published null. The paper keeps the
conservative 4.3σ and reports both.

## 2026-12-02 — Cell fixed effects in every fit; Union3.1 adopted

Two changes to the analysis, made together so the published numbers move
once. The manuscript update is a separate Overleaf commit.

**1. Free intercept per source-redshift cell.** The Hubble residuals are
de-meaned within (compilation, Δz_s = 0.05) cells, but κ_ext was not, so
every slope kept the between-cell variance of κ in its denominator (κ is
zero-pointed on random sight lines, not on the SN sample) and was
attenuated. Every fit now projects κ onto the same cells.
- `snkappa/fitting.py`: `cells=` on `weighted_slope`, `bootstrap_slope`,
  `two_component_slopes`, `gls_slope`; new `demean_cells`, `fe_coeffs`,
  `permutation_slopes` (vectorised within-cell shuffle; residuals move,
  weights stay, as before).
- `snkappa/latent.py`: intercept free per bin, shrinkage toward the bin
  mean.
- Drivers and `mock_calibration.py`: `--stats-only` refits from an
  existing catalogue; the κ catalogues are not recomputed by this change.
- The mock had the same one-sided de-meaning in much smaller
  (pixel, zbin) cells: A_mock(1.30′) 0.934 ± 0.081 → 1.081 ± 0.100;
  λ_mock is a ratio and is unchanged (0.678 ± 0.088).
- De-lensing scripts and the systematic budget read the measured
  amplitudes instead of hard-coding them. `referee_tests.py` S5b gains a
  paired bootstrap of the (cut − full) shift: +0.06 ± 0.19; the
  random-subsample scatter (0.11) is not the error on that shift.

**2. Union3.1.** `union3_prep.py` reads the Union3.1 light-curve fits and
host masses (Hoyt et al. 2026, ApJ, 1012, 151; UNITY repo
github.com/rubind/union3 @ 850dab2, see `data_union3/MANIFEST.txt`),
applies the UNITY 1.8 selection (reproduces the published 2085 SNe) and
uses its mass-step convention, p = Φ((log M − 10)/σ) with missing masses
imputed at 10.0 ± 1.0.
- Six SNe in the release carry RA in hours (2001gn, 2001go, 2001gq,
  2001gy, 2001hb, Mingus); corrected in the script.
- Tripp fit: α = 0.126, β = 2.58, mass step 0.049 mag (0.017 with the
  earlier, placeholder-heavy mass column), HD rms 0.201 mag.
- `union3_full.py --regions-file` fixes the region geometry and order;
  with `SNKAPPA_TAP_OFFLINE=1` a cache miss is an error. Regression: the
  previous input reproduces the previous catalogue to 1e-13. In the
  Union3.1 catalogue 1095 sight lines are bit-identical, 134 have revised
  redshifts (21 by > 0.005, all ESSENCE), one SN is new.
- Accounting: 1378 at z > 0.1 → 6 beyond the grid → 73 isolated at
  z < 0.2 → 69 fail coverage gates → 12 See-Change → 7 clipped → 1211.
- Latent noise table carried over by sight line, 22 rows fresh
  (`scripts/carry_latent_noise.py`).
- Mass-swap variants rerun on Union3.1.

**Results** (previous → now):
- DES-SN5YR slope −1.75 ± 0.48, A = 0.81 ± 0.22, permutation
  p = 2.3×10⁻⁴ (3.5σ). NOTE `paper_stats.json`, `delens_demo.json`,
  `desi_impact.json`, `latent_robustness.json` and `moments_test.json`
  had not been regenerated since 2026-08-01, i.e. before the deep-NIR
  catalogue became fiducial; on that catalogue the previous method gives
  −1.68 ± 0.45 (not the −1.71 ± 0.42 quoted), ΔΩ_M = −0.0003 (not
  −0.002) and a DES-leg ΔΔχ² of +0.30 (not +0.4).
- Union3.1 slope −2.17 ± 0.69 (N = 1211); Pantheon+ −2.60 ± 0.68, GLS
  −2.77 ± 0.82.
- JOINT (2917 sight lines) A = 0.881 ± 0.189 (was 0.824 ± 0.175);
  permutation 10 of 10⁶, p = 1.0×10⁻⁵, 4.3σ (was 4 of 10⁶, 4.4σ).
- Joint latent A = 1.28 ± 0.45 (stat) ± 0.29 (sys) (was 1.17 ± 0.44 ±
  0.27); DES / Union3.1 / Pantheon+ 1.54 / 0.69 / 0.90.
- z bins 0.98 ± 0.42 / 0.58 ± 0.29 / 1.21 ± 0.30 (χ² = 2.2 / 2,
  p = 0.33).
- Mass swaps, exact amplitude: FastSpecFit −0.003 / −0.052 / −0.027
  (DES / Union3.1 / Pantheon+); FrankenBlast on the deep-NIR fields
  +0.024 / −0.092 / −0.106.

**Not regenerated:** `output/union3/desi_leg.json` (no generating
script); `output/nir_video/improvement.json` (its pre-NIR inputs no
longer exist); the DES robustness variants were refit from their
existing catalogues; Pantheon+ distances are unchanged.

## 2026-09-24 — Editor pass on the accepted manuscript

Language, length and references; no new analysis, no changed results.
Overleaf commit `5c82334`. 8.8k → 6.4k words, 12 → 10 pages.
- **Cut** (superseded paths): the faint-envelope cut, its faint subset
  and the decomposition footnote (the redshift-completeness test and
  z-flatness remain); the kernel ladder and the matched-kernel
  λ = 0.47; Appendix A (now one sentence: floored stacked GLS
  −1.89 ± 0.37 vs −1.79 ± 0.38); the naive-SMHM-inversion failure; the
  shear-mean detail. The bias, caveat and earlier-work paragraphs were
  merged, and the budget rescaling is now stated once (§5.5).
- **Logic**: the z-bin amplitudes are no longer compared with unity,
  since they are attenuated weighted fits. The weighted A is "biased
  low", not a "lower bound". The Table 2 diffuse row cites the 2σ mock
  bound, A_mock < 1.09. **Prospector**: `fb_compare.json` gives
  FB − Prospector = −0.25 on 31 healthy fits, so our masses are about
  0.44 below Prospector. Table 1 (viii) had said 0.06–0.25 and now
  reads 0.06–0.19 (0.44 vs Prospector). Table 1 (iii) now points to
  the SN 2025wny work, where the blank-field test was done, not §3.4.
  The Summary says "two" mass substitutions, and the DESI DR2 "nudge"
  clause is removed.
- **Added** from the Linder reply: exact vs linear −3.5% in A (2.1%
  from κ², a third-moment effect, and 1.4% from shear); the empty-beam
  check (Linder 2008; no sight line violates it); the free intercept
  +0.003 ± 0.003 mag.
- **References**: Ménard & Dalal (2005) found *no* correlation for the
  Riess et al. (2004) sample, not a magnification of SDSS SNe. The KiDS
  entry had DR5 authors but the DOI of the redshift-calibration paper,
  and is now Wright et al. 2024, A&A 686, A170. DESI DR2 → PhRvD 112,
  083515. 22 entries added. All 69 are cited.
- **Open**: none of the six arXiv'd SN 2025wny focus-issue papers
  (2608.28413/15/16/27/30, 2609.18912) contains the environment/κ_ext
  analysis that Goobar et al. 2026 is cited for; that entry is
  unchanged.

## 2026-08-09 — Union3 sample accounting (post-acceptance clarification)

Found while answering "did we exclude some of the higher redshift
SNe Ia". The §2.2 sentence let a reader compute 1380 − 15 − 14 = 1351
against the 1213 used; the ~138 difference was unstated and is almost
entirely low-z attrition. Now spelled out as a chain: 1380 − 6 (above
the z_s = 1.58 Σ_crit grid limit) − 73 (isolated SNe below z = 0.2,
`build_regions` z_min_singleton) = 1301 − 69 (coverage / random-annulus
gates) = 1232 − 12 See-Change − 7 clipped = 1213. Excluded objects have
median z = 0.20 with only two above z = 1.

For the record, the high-redshift cuts are small: Union3 z < 1.58
(6 SNe, at 1.61–2.26), Pantheon+ SNAP z > 0.9 folded into
cluster_targeted (6 SNe, 1.01–1.42) plus 5 above 1.58, and DES
z_HD < 1.15, which removes nothing (highest retained 1.144).
No results change.

## 2026-08-09 — Referee round 4 (accept)

N1–N5 resolved; the referee withdrew N1 after verifying the
decomposition. Three sentence-level edits, no new analysis, no changed
results.
- **Summary significance conventions**: the per-compilation range was
  Gaussian while the joint value was the permutation one. Both are now
  labelled, matching §§5.1–5.3: permutation 2.5–3.6σ, Gaussian
  3.4–4.0σ (DES 3.6/4.1, Union3 2.51/3.4, Pantheon+ 2.95/3.9).
- **Completeness test quantified**: §6 now compares against the
  matched-size control rather than the (mostly shared) full sample —
  shift +0.097 ± 0.103, bounding selection-induced contributions at
  |ΔA| < 0.20 (95%). The referee independently reproduced the control
  width: σ_full √(1/f − 1) = 0.178 × 0.577 = 0.103.
- **§5.5 ordering**: the multiplicative rescaling now closes before
  the dust term is introduced, and the dust term is stated to be
  additive (from dc/dκ, independent of A) and therefore not rescaled.
- Layout confirmed in the compiled PDF: Table 1 portrait on p. 6,
  p. 7 no longer blank, 12 pages rather than 13.

## 2026-08-09 — Referee round 3 (accept subject to N1–N5)

Third report accepts R1–R7 and confines its objections to the
faint-envelope paragraph of §6. No result changes.
- **N1 — the decomposition closes; no bug.** The referee's two routes
  omitted, respectively, the between-centroid term of a pooled
  weighted fit and our error convention. `s5_magbias` now stores the
  exact identity A_all = w_b A_bright + w_f A_faint + w_c A_between,
  which reproduces 0.8238 to four digits with w = 0.756/0.242/0.0020
  and A_between = 60 (the cut separates the groups by 0.107 mag in
  mean residual but 8×10⁻⁴ in mean κ). Our quoted errors are
  nonparametric bootstrap, not fit covariance; with fit covariance
  σ_A = 0.174 (all), 0.200 (bright) and the faint subset's
  inverse-variance share, 24%, equals its leverage share 0.242.
- **N2 — A_faint reinterpreted, and a new test.** The 0.5 mag cut
  conditions on apparent magnitude, hence on the regression's own
  response, so both subset slopes are biased toward zero; the
  attenuation reading is withdrawn and A_faint is quoted for
  completeness only. New `s5b_zcomplete`: cut on redshift alone
  (z < 0.6 DES/Union3, z < 0.4 Pantheon+, from where <5% of a
  compilation lies within 0.5 mag of its faint envelope) gives
  **A = 0.924 ± 0.245 on 2191 sight lines**, against 0.827 ± 0.103 for
  random subsamples of matched size.
- **N3**: Table 2's summary sentence corrected — the two terms act in
  opposite directions and their net central effect (1.17+0.22−0.10 =
  1.29) *increases* the excess over unity.
- **N4**: root cause found. aastex701 auto-rotates any deluxetable
  measuring wider than 516 pt (cls l.11357) — nothing in our source
  requested landscape. Table 1's natural width is now 488.9 pt at
  \footnotesize, and `\centerwidetable` suppresses the rotation
  unconditionally. The blank p. 7 was the sidewaystable* float
  disrupting the queue and should go with it.
- **N5**: systematic components quoted unrounded (0.187 ⊕ 0.195 =
  0.270, not 0.19 ⊕ 0.20 = 0.28); ~50% halo-mass bound labelled as
  stat-only, 55–60% with systematics; λ_mock footprint caveat added.

## 2026-08-09 — Referee round 2 (accept subject to R1–R7)

Second report recommends acceptance with no further referee round. All
seven points adopted; report and reply are laptop-local in `notes/`.
- **New run**: cosmoDC2 with fiducial noise at the 1.30′ kernel
  (Perlmutter) — A_noisy(1.30′) = 0.442 ± 0.082, so λ(1.30′) =
  0.473 ± 0.097 against λ(0) = 0.684 ± 0.091.
- **R4 was our error.** The ladder given in the round-1 reply mixed
  the noisy zero-kernel run into an otherwise noiseless series, from
  which the referee correctly deduced an impossible 1.36. True
  noiseless ladder: 0.448/0.568/0.705/0.835/0.934. `referee_tests.py`
  now classifies each rung from its own stored args. §4 also now
  *derives* why λ and A_mock belong at different kernels: attenuation
  is a property of the predictor (λ = Var(κ̂)/[Var(κ̂)+Var(ε)],
  unsmoothed here), whereas A_mock needs the kernel because the mock
  truth is a resolution-limited map with no counterpart in real data.
- **R1/R3**: precision claims rebuilt on the unbiased amplitude
  (38%/44% in A, ~50% in halo mass, was ~20%/25%); the multiplicative
  budget rescaled 0.13 (at A = 0.79) → 0.19 (at A_latent) → **0.27**
  with dust. Unity tension 0.3σ.
- **R2**: dust in the budget (0.20); bound recast one-sided
  (ΔA < 0.55, 95%); new Table 2 of directional biases. Also separated
  the two dust effects the text had conflated — internal galaxy dust
  biases the *predictor* (bounded at ~1% by the mass-swap tests, since
  those SED codes fit dust jointly with mass), circumgalactic dust
  dims the *supernova* and no SED fit can address it.
- **R6**: σ_full = 0.178 < σ_bright = 0.183 (the referee's
  "impossible" was rounding); A_faint = **−0.20 ± 0.30** (N = 1005),
  3.4σ below the bright subset — the opposite sign to
  magnification-bias contamination.
- **R5/R7 + minors**: λ_mock line on the forest plot with a caption
  naming the attenuated rows; one-sided convention and the Poisson ±2
  on four counts; middle-bin clause; A_mock ≤ 1.01 direction; Table 1
  rotated → portrait with expanded entries and a float fix.
- σ(λ) now propagated: de-attenuated cross-check 1.20 ± 0.30 (was
  ±0.28).

## 2026-08-04 — Referee revision (accept after moderate revision)

Preliminary report recommended acceptance after moderate revision; the
referee independently reproduced most numbers and caught two real
arithmetic errors. All points addressed; `notes/` holds the report,
`referee_response.md` (Overleaf) is the point-by-point reply.
- **New tests** (`scripts/referee_tests.py` → tracked
  `output/referee/referee_tests.json`), all from existing artifacts:
  dust null dc/dκ = +0.32 ± 0.28 (|ΔA| < 0.61, 95%); source-redshift
  flatness χ² = 2.3/2 dof, p = 0.32; magnification-bias bright-cut
  A = 0.99 ± 0.18 (vs 0.82 ± 0.18); clipped-SN ⟨κ⟩ = +0.0005 vs field
  +0.0003; Union3 α = 0.122, β = 2.57, HD rms 0.199 mag; **103**
  three-way overlaps (3564 − 747 + 103 = 2920); λ_mock = 0.684 ± 0.091
  = A_fid/A_noiseless.
- **Two statistical points the tests forced**: SALT c/x1 must be
  de-meaned within (compilation, z-bin) exactly as the Hubble
  residuals are — κ grows with z, so an unconditioned regression
  measures light-curve selection and returned slopes disagreeing in
  sign between compilations; and the joint dust fit runs on the
  deduplicated 2920 sight lines, not 3564 stacked rows. (Also: CID
  must be read as str — the same 17-digit-id trap as ls_id.)
- **Headline change**: the unbiased latent amplitude
  A = 1.17 ± 0.44 (stat) ± 0.13 (sys) now leads; 0.82 ± 0.18 is
  labelled the attenuated raw slope; permutation nulls are primary
  everywhere. λ_mock (noise attenuation at fixed resolution) and
  A_mock (absolute closure at matched resolution) documented as
  orthogonal, not sequential.
- **Manuscript**: validation list → 10-row table; new dust and
  magnification-bias paragraphs; diffuse-structure claim argued from
  the cosmoDC2 closure; systematic quadrature 0.12 → 0.13; abstract
  350 → 248 words; 11 new references (Kronborg+10 and Smith+14 as the
  1–2σ antecedents, Ménard+10/+05, Wang+02, Marra+13, Quartin+14,
  Rigault+20, Moster+13, Kravtsov+18, Johnston+07, George+12).
  **Figure 5 (DESI trio) removed** per PI; content stated in text.
  Figures 1–2 restyled (P9/P10); z_s rows added to the forest.
- One referee point corrected rather than accepted: the 3.5σ clip is
  in the Union3 re-standardization, not DES (DES applies no HR clip).
- **Permutation significance now measured, not extrapolated**: the
  joint null used 2000 shuffles (smallest resolvable p = 5e-4,
  z = 3.3) while the paper quoted z = 4.4 from the null width. Rerun
  at 1e6 (`JOINT_N_PERM`, default raised): 4/1000000 shuffles beat the
  data → **p = 4 × 10⁻⁶**, with z = 4.47 (measured tail) and 4.34
  (null width) in agreement. joint_fit.json now records n_exceeding
  and p_is_upper_limit so the distinction cannot be lost again.

## 2026-08-04 — Deep-NIR masses adopted as fiducial; FrankenBlast 8-band campaign

The VIDEO/UltraVISTA `nir_direct_fsf` estimator is now the fiducial for
all three compilations (exact fallback outside the deep-NIR footprints,
so only the NIR fields change). Full driver reruns regenerated every
catalog and summary; latent noise tables carry the per-galaxy reduced
sigma in the NIR fields.
- **New headline**: JOINT A = 0.824 ± 0.175 (4.7σ; permutation
  z = 4.35), joint latent 1.173 ± 0.439; per-compilation slopes
  −1.73/−2.14/−2.47. The 5.0σ→4.7σ easing is the honest direction:
  the cleaner masses removed spurious prediction variance.
- **FrankenBlast 8-band campaign** (Perlmutter; scripts/frankenblast/):
  6,935/6,943 top-κ contributors fit with the redshift-conditioned SBI
  model (see 2026-08-03 entry and README for the zfix discovery, the
  unbounded z-free retry loop, and operational traps). Massive-end
  verdict: NirDirectFSF − FB = −0.19 dex, mass-INDEPENDENT (±0.05 over
  logM* 9–13; NMAD 0.07 at the top) — the 5-band +0.42 dex bias is
  cured; offset is inter-code zero-point territory (CIGALE −0.16,
  LePhare −0.06). Photo-z→mass response measured from 998 ±σ_z refits:
  σ_M(photz) median 0.085 dex, κ-weighted 0.103 (fb_masses.csv carries
  per-galaxy totals).
- **FB-mass variant** (`--fb-masses`, `BatchEngine logms_override`):
  swapping the independent FB masses into the κ prediction moves the
  NIR-field exact-Δμ amplitude 0.907→0.895 (~1%) and no slope by more
  than 0.4σ — the mass-scale systematic on A is directly bounded.

## 2026-08-03 — Deep-NIR mass upgrade: VIDEO DR5 + UltraVISTA (COSMOS2020)

The rest-1 µm estimator no longer interpolates across the 1.6 µm bump
where deep NIR photometry exists. Public data only, laptop-only run.
- **Data** (`nir_fetch.py` → gitignored `data_nir/`, audit tracked):
  VIDEO DR5 ZYJHKs (ESO TAP, AB — verified empirically) for XMM-LSS/
  CDFS/ES1 + COSMOS2020 Classic UltraVISTA YJHKs (VizieR). Footprints
  hold 52%/35%/32% of the DES/U3/P+ weighted signal; LS-foreground
  match completeness 97.7–98.1% (VIDEO), 93.9% (COSMOS; bright-star
  mask holes — hybrid fallback covers them).
- **Estimator** (`snkappa/stellar.py` `NirDirect`/`NirDirectFSF`,
  `snkappa/nir.py`, `mstar_method: nir_direct_fsf`): bracketing-band
  ladder z/Y/J/H/Ks/W1 at (1+z) µm; exact `nir1um_fsf` fallback
  without NIR; FSF mass scale transferred via a dedicated sigmoid
  recal (`snkappa/data/nir_direct_fsf_recal.json`, 19,430 DESI-overlap
  galaxies). 8 new unit tests (51 total).
- **Validation** (`nir_validate.py` → `output/nir_video/
  mstar_validation.json`): removes **0.095 dex of scatter in
  quadrature** vs independent CIGALE masses (0.118 vs COSMOS2020
  LePhare); foreground z 0.8–1.1 NMAD 0.48→0.38.
- **κ reruns** (`des_full.py --groups X,C,E --variant nir`,
  `union3_full.py --mstar-method/--regions`, new `frac_nir` column):
  DES X/C/E 1,334 SNe, U3 373, P+ 315; cross-pipeline DES3 corr
  0.99; out-of-footprint sightlines unchanged (corr 0.997).
- **Improvement** (`nir_improvement.py` → `improvement.json`):
  exact-Δμ amplitudes shift toward unity in all three samples
  (DES 0.889→0.907, U3 0.900→0.933, P+ 0.706→0.741); classical
  latent noise ×0.70 (×0.55 in-footprint); the old predictions carry
  excess mass-error variance b_new_on_old = 0.92/0.96/0.94 (galaxy
  tier alone 0.69/0.89/0.81) on fully-covered sightlines —
  correlated-error attenuation the independent-jitter MC cannot see,
  empirically corroborating the mock λ_mock = 0.68 < analytic 0.89.
  Gains are accuracy (smaller attenuation correction), not statistical
  precision (SN-scatter limited). Euclid Y/J/H extends this
  footprint-wide. Manuscript untouched pending PI review.

## 2026-08-02 — Unified ApJ analysis: joint amplitude across three compilations

New for the full-length ApJ paper (sn_lensing_apj.tex on Overleaf):
- **Joint fit** (`joint_fit.py`): 2,920 unique sightlines across
  DES-SN5YR/Union3/Pantheon+ (747 shared pairs, empirical residual
  correlations 0.70–0.88); maximal-independent WLS primary:
  **A = 0.83 ± 0.17 (5.0σ, permutation z = 4.5)**; exact-Δμ 0.80 ±
  0.16; two-tier A_gal = 0.85 ± 0.25 / A_cl = 0.82 ± 0.22. A naive
  stacked GLS with empirical pair covariance is documented as
  pathological (difference modes dominate at ρ~0.9); floored-covariance
  GLS kept as consistency (−1.89 vs −1.80).
- **Latent EIV everywhere** (`latent_fit.py --survey`, `joint_latent.py`):
  U3 0.65 ± 0.80, P+ 0.78 ± 0.80, and the joint attenuation-free
  **A_latent = 1.19 ± 0.40**.
- Stats parity (`compilation_stats.py`): block bootstraps (0.69 both)
  and drop-any-sample jackknives for U3/P+.
- `make_figs_apj.py`: F1–F7 + consolidated `paper_stats_apj.json`.

Public record of how the analysis evolved, connecting every number in the
manuscript to the commits and tracked artifacts that produced it. Code
comments of the form `(TODO n.m)` refer to the review-checklist item
numbers listed at the bottom of this file. NOTE: on 2026-08-02 the
repository history was rewritten to excise DESI-internal measured
DeltaSigma vectors inadvertently committed on 2026-07-10; commit hashes
from that date forward changed (references below are the current ones).

## 2026-08-02 — DESI DR1 comparison restored with permission (dual anchor)

S. Heydenreich / the DESI Lensing WG granted use of the v1.5 Lensing
Without Borders measurements ahead of their public release. Validation
(v) is now a two-tier closure: the fully public BOSS × KiDS-Legacy
anchor (below) PLUS the quantitative DESI DR1 comparison — fiducial
chain closes to 0–11% for BGS (z 0.1–0.4, extending the validated mass
range to median log M* = 10.4) and 12–21% for LRG (0.4–0.6; the
0.6–0.8 bin is high by 43%, satellite-dominated). Tracked artifact:
`desi_closure_summary.json` (amplitude ratios only — the raw measured
vectors remain untracked; permission to use and quote is not
redistribution). Generated by `scripts/desi_closure_summary.py` from
the local `notes/desi_internal/` copies of the 2026-07-10 NERSC runs.

## 2026-08-02 — Validation (v) re-anchored on a fully public closure

Measured ΔΣ for BOSS DR12 LOWZ/CMASS lenses with the public KiDS-Legacy
DR5 shear catalog (`boss_kids_measure.py`, dsigma recipe, 100-field
jackknife; little-h conventions converted explicitly) and closed the
halo chain over the identical lenses (`boss_closure.py`):
A_1h = 0.94 ± 0.04 / 1.07 ± 0.06 (LOWZ z 0.15–0.43) and 1.18 ± 0.05 /
1.16 ± 0.06 (CMASS z 0.43–0.70) for the fiducial chain; legacy constant
M*/L gives 1.9–2.1 (the mass-scale diagnosis now stands on public data
alone); naive SMHM inversion 0.55–0.62 (excluded). Matches the
DESI-internal LWB pattern; the manuscript's validation (v) now cites
only public, end-to-end reproducible inputs and the DESI
publication-policy dependency is removed.

## 2026-08-02 — History scrub: DESI-internal ΔΣ vectors removed

The closure JSONs had embedded the measured ds_meas/ds_err vectors of
the DESI Lensing Without Borders v1.5 internal data products alongside
our predictions — collaboration-internal data pending the DESI release.
Tracked files replaced by prediction-only `closure_pred*.json`; the
three original files removed from ALL history (git-filter-repo); cited
hashes remapped. The derived closure ratios quoted in the manuscript
remain subject to DESI publication-policy sign-off.

## 2026-08-02 — Pantheon+ capstone: GLS covariance, standardization test, DESI trio

Pantheon+ (Scolnic et al. 2022) run through the generalized survey
driver (`union3_full.py --hd/--outdir`; per-SN distances released, no
Tripp needed; 907 sightlines, one genuinely-uncovered low-b region
fails cleanly). Three capstone results:

- **Full-covariance GLS slope** (new `fitting.gls_slope`, released
  1701² stat+syst matrix): **−2.62 ± 0.79 (3.3σ)**, A = 1.21 ± 0.37 —
  confirms the diagonal fit (−2.40 ± 0.62); errors grow only ~27%.
  The "diagonal errors" caveat carried by all previous slopes retires:
  calibration covariances neither create nor destroy the signal.
- **Standardization independence at fixed κ**: 530 sightlines matched
  to Union3 (κ correlation 0.993); slopes agree (−2.48 ± 0.66 vs
  −2.76 ± 0.77) and the residual-difference regression is
  **+0.08 ± 0.31** — the lensing signal is independent of the SN
  standardization pipeline (SALT2/BBC vs Tripp-on-UNITY).
- **DESI DR2 trio complete**: de-lensing shifts the evolving-DE
  ΔΔχ² by +0.38 (DES leg, 4.19→4.24σ), +0.19 (Union3 leg,
  3.76→3.79σ), −0.10 (Pantheon+ leg, 2.82→2.81σ). Lensing selection
  does not materially modify the preference for ANY of the three SN
  compilations.

Standalone Pantheon+: slope −2.40 ± 0.63 (3.8σ), exact-prediction
A = 1.08 ± 0.29, A_gal = 1.05 ± 0.49 / A_cl = 1.14 ± 0.36,
permutation z = 2.86. Artifacts under `output/pantheon/` and
`output/union3/desi_leg.json`; data in gitignored `data_pantheon/`.

## 2026-08-02 — Union3 predicted-κ measurement (first pass)

Full survey-mode run on the Union3 compilation (Rubin et al. 2025, ApJ
986, 231 — the 3.8σ SN leg of DESI DR2), from the released UNITY inputs:
Tripp-standardized residuals (`union3_prep.py`; α = 0.122, β = 2.57,
per-sample σ_int), FoF survey regions (`snkappa/regions.py`; 212
processed, 3 masked-edge singletons failed cleanly), cluster tier from
the full local Wen & Han CDS table (VizieR-independent), z_src to 1.60.
Results (1,213 field SNe; See-Change cluster-targeted sample excluded
from fits by design):

- slope dΔμ/dκ = **−2.10 ± 0.63 (3.4σ)** — beats the 2.8σ audit
  forecast; exact-prediction fit A = 0.94 ± 0.29; two-component
  A_gal = 0.67 ± 0.40, A_cl = 1.14 ± 0.38; permutation z = 2.45.
  First predicted-κ lensing test of the PS1 (−3.83 ± 1.07, 3.6σ
  standalone), SDSS, SNLS, and ESSENCE sightlines.
- **Joint DES + Union3: A = 0.78 ± 0.17 (4.6σ)** (DES3 overlap removed
  from the Union3 side).
- **Cross-survey validation: κ correlation 0.994** on 109 DES3
  sightlines predicted independently by both pipelines (different
  catalogs fetches, z-grids, randoms).
- See-Change (cluster-targeted): ⟨κ_ext⟩ = +0.0015 vs field +0.0004 —
  elevated as selection predicts (modest because their targeting
  clusters sit near the SN plane where lensing efficiency vanishes).
Artifacts: `output/union3/` (hd, kappa catalog, regions, fit summary,
Tripp params). Data: `data_union3/` (gitignored; MANIFEST.txt).

## 2026-08-01 — Measurement-improvement sprint (shear, robustness, moments, de-lensing)

- **Shear + exact magnification**: tangential shear vector-summed
  (spin-2) over both tiers from the analytic BMO ΔΣ; ClusterField shear
  from the miscentering-convolved profile's own ΔΣ. New catalog columns
  `gamma`, `dmu_pred` (exact 2.5 log10[(1−κ)²−|γ|²], random-zero-pointed).
  ⟨|γ|⟩ = 0.0083 adds ~4% to the prediction dispersion; exact-prediction
  fit **A = 0.757 ± 0.192** (vs κ-only 0.786 ± 0.195); κ columns
  bit-identical; zero strong-lensing clips. Table 1 Δμ_pred now includes
  shear.
- **Latent-fit robustness** (`latent_fit.py --robustness`): jackknife
  [1.12–1.66], z<1 and de-lensed-weights rows stable; EIV permutation
  null z = 2.31 — the latent fit is the amplitude estimator, not the
  detection statistic (detection remains the WLS permutation, 3.7σ).
- **Moments channels** (`moments_test.py`): honest nulls with diagnosis —
  the variance channel is degenerate with the MUERR calibration (freeing
  it gives c0 = 0.86, i.e. DES errors over-cover ~14% in this subsample,
  and a = 0 ± 1.2 for the z-growing part); skew channels are noise-
  limited (predicted 0.01–0.03 vs ~0.2 noise per bin). LSST-scale
  samples needed for the moments channels.
- **Variant harmonization**: the 2026-07-11 variant sweep had used
  n_rand = 200 (vs 500 for the headline); all six variants rerun at 500
  with the new columns. Table-2-class slopes shift at the second decimal
  (e.g. excise −1.93 → −1.91, naive −1.25 → −1.23); the nospecz variant
  is X+S-restricted as published.
- **De-lensing demo** (`delens_demo.py`): ΔΩ_M = −0.002 (ΛCDM,
  negligible); diagonal SN-only wCDM shifts Δw = +0.09 — driven by the
  mean SN-vs-random overdensity (⟨κ_ext⟩_w = +0.0019 at z > 0.7, a
  +3.3 mmag coherent high-z correction); de-lensing raises the z > 0.7
  skewness by +0.17 (removal of the magnified bright tail). Differential,
  no-covariance statement only.

## 2026-08-01 — Latent-variable (errors-in-variables) regression

`snkappa/latent.py` + `scripts/latent_fit.py`: empirical-Bayes EIV fit of
the amplitude with per-SN Monte-Carlo noise variances for all 1450 sight
lines (`output/des_full/latent_noise.csv`), replacing the external
lambda correction. The prediction noise is split into a CLASSICAL part
(M* measurement error, richness-mass error, zero-point sampling — drives
the shrinkage) and a BERKSON part (photo-z p(z), SMHM/concentration
intrinsic scatter, miscentering — already marginalized by the prediction;
enters the residual only and does not attenuate). Misclassifying Berkson
variance as classical inflates A (1.78 vs 1.38 here) — unit-tested.
Result: **A = 1.38 ± 0.54** (single), A_gal = 1.55 ± 0.67 /
A_cl = 1.68 ± 0.85 (two-component) — consistent with unity and with the
mock-based de-attenuation of the naive fit (0.79/0.68 ≈ 1.2). Estimator
validated on synthetic latents at the observed kappa skewness (bias
+2 ± 2% at skew 4.8). Artifacts: `output/des_full/latent_fit.json`.

Also: two-component WLS amplitudes (2026-08-01, `0f7fac5`):
A_gal = 0.85 ± 0.32, A_cl = 0.76 ± 0.27, components uncorrelated
(r = 0.015); catalog gains kappa_gal_ext / kappa_cl_ext columns.

## 2026-07-11 — Post-review reruns; all gates passed (`01da651`)

All published numbers regenerated after the `b0f3998` fixes:

- Headline unchanged to quoted precision: slope dΔμ/dκ_ext = −1.71 ± 0.42,
  A = 0.786 ± 0.196 (the catalog-cut fix added only ~0.2% of galaxies per
  region).
- Cluster-inclusive host-plane excision: −1.93 ± 0.47 (no collapse — the
  cluster-plane confounder is excluded).
- New `no_cluster_at_sn_plane` row: −1.16 ± 0.50 (N=1273); the 177 dropped
  cluster-proximate SNe carry slope −3.82 ± 0.76, persisting under fully
  excised κ — i.e. real signal concentrated near clusters, not confounding.
- Permutation null rerun at 10^5 shuffles: p = 6×10⁻⁵ (3.7σ), no longer
  floored by the shuffle count.
- `output/des_full/attenuation.json` now tracked: λ_gal = 0.89; the paper
  adopts the mock-calibrated λ = 0.68 ± 0.09 → A_true ≈ 0.8–1.2.

## 2026-07-10 — Cluster-tier excision + catalog fixes (`b0f3998`)

- The `--excise-host` robustness variant now also drops clusters with
  |z_cl − z_src| < 0.1(1+z_src): cluster-catalog redshift errors could
  otherwise let the SN's own host cluster pass the foreground cut, and
  clusters dominate the κ_ext tail.
- Per-SN `cl_dz_min_2am` column (nearest-cluster plane proximity within
  2′) + the `no_cluster_at_sn_plane` robustness row.
- Catalog requires z + (W1 or g) instead of g unconditionally (the old cut
  dropped g-undetected massive red galaxies the rest-1μm estimator handles
  via z+W1).
- DESI spec-z crossmatch resolves fiber collisions by distance.

## 2026-07-10 — M*/L recalibration to the DESI mass scale (`da1ce3c`–`9eda5a9`)

- Galaxy–galaxy lensing closure test (`scripts/delta_sigma_closure.py`):
  predicted ΔΣ for DESI DR1 BGS/LRG lens bins vs DES/KiDS/HSC/SDSS
  sources showed the constant M*/L_1μm = 0.6 under-predicts by 1.6–2.0×
  at the massive end.
- Driver pinned by per-galaxy comparison with the public FastSpecFit VAC
  (500k DESI galaxies): rest-1μm masses run 0.2–0.25 dex low for massive
  red galaxies. New default estimator `nir1um_fsf` applies a sigmoid
  Δ(logM*, z) correction; recalibrated closure gives A_1h ≈ 0.96–1.08
  (BGS), 1.12–1.21 (LRG 0.4–0.6).
- Recalibrated DES headline: slope −1.71 ± 0.42, A = 0.79 ± 0.20 (stat)
  ± 0.12 (sys). Note the recalibration moved A *away* from unity
  (0.92 → 0.79): the mass scale was frozen on external lensing data, not
  tuned to the Hubble residuals.

## 2026-07-10 — cosmoDC2 end-to-end mock calibration (`e2586f1`–`ba9350c`)

Identical pipeline run on cosmoDC2 truth (1950 sightlines, 6 regions) with
DES-like forward-modeled noise: attenuation λ_mock = 0.68 ± 0.09;
debiased SMHM inversion worth +39% in recovered amplitude; smoothing the
prediction to the map resolution recovers A_mock = 0.93 ± 0.08 at a 1.3′
kernel (the DC2 absolute deficit is a HEALPix-shell resolution artifact).
Artifacts in `output/mock_dc2/`.

## 2026-07-10 — Review-driven overhaul (`17fa494`)

Full internal code + paper review; the fixes that changed published
numbers:

- Regression weighting: `np.polyfit` weight convention corrected
  (w = 1/σ, not 1/σ²) — shared `snkappa/fitting.py` + regression test.
- Cluster tier: centered lognormal mass scatter (E[M] = M_catalog; the
  uncentered draw silently boosted every cluster mass 18%), deterministic
  precomputed miscentering-convolved profiles (physical scale 0.2 r500),
  replacing per-sightline MC jitter.
- SMHM inversion: Eddington-debiased posterior ⟨M_h|M*⟩ with a
  Despali+16 halo-mass-function prior (naive inversion kept as a variant;
  it over-predicts the measured galaxy–galaxy lensing and is excluded).
- Concentration computed from the capped halo mass.
- Statistics: permutation null within z bins (preserves the κ spatial
  structure), 0.5° spatial block bootstrap, host-mass confounder tests,
  host-plane excision variant, spec-z on/off, W1-only, photo-z p(z)
  validation against DESI (coverage 65–66%, outliers 1%).
- Consistency: one cosmology (Ω_M = 0.352) for prediction and residuals,
  per-z-bin demeaning, κ interpolated to each SN's z_HD, 500 randoms per
  field with low-count guard, per-SN unmasked-area flags.
- Headline moved from −2.10 ± 0.47 (A = 0.96 ± 0.22) to −2.00 ± 0.49
  (A = 0.92 ± 0.23).

## 2026-07-08/09 — DES-SN5YR survey analysis + manuscript (`2b3a5e0`–`ed22e7e`)

X-field pilot, then all ten DES fields: predicted per-SN κ_ext vs
published DES-SN5YR Hubble residuals; first ApJL draft.

## 2026-07-02/03 — Single-sightline pipeline (`d464910`–`019338c`)

κ_ext estimator for strongly lensed SNe (SN 2025wny environment analysis;
SN 1997ff test case): Data Lab catalog chain, rest-1μm stellar masses,
truncated-NFW halos, random-sightline zero point, Monte Carlo P(κ_ext),
FrankenBlast hybrid-mass machinery (fitted, not adopted — see README),
cluster-halo tier.

---

## Review-checklist item numbers (referenced by code comments)

P0 (bugs affecting published numbers): 0.1 polyfit weight convention ·
0.2 cluster mass-scatter centering · 0.3 concentration from capped mass ·
0.4 randoms/area guards. P1 (robustness): 1.1 permutation null + block
bootstrap · 1.2 host-environment confounder tests (a: excision, b: κ vs
host mass, c: mass-step covariate) · 1.3 spec-z on/off · 1.4 photo-z p(z)
validation · 1.5 W1-fallback population. P2 (interpretation): 2.1
errors-in-variables attenuation · 2.2 Eddington-debiased SMHM inversion ·
2.3 systematic budget · 2.4 group-mass gap. P3 (consistency): 3.1
cosmology alignment + per-bin demeaning · 3.2 exact tail magnification ·
3.3 physical miscentering scale · 3.4 z_src interpolation · 3.5 500
randoms · 3.6 de-lensed weights · 3.7 z<1 row · 3.8 photo-z sampler tidy
· 3.9 batch-engine refactor. P5 (extensions): 5.1 cosmoDC2 mock
calibration · 5.2 mass-map cross-check (open) · 5.3 2-halo term (open) ·
5.4 SZ cross-check (open) · 5.5 deeper photometry (open).
