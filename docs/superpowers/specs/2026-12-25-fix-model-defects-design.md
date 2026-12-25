# Fix the model defects found in the docs update

Date: 2026-12-25. Base commit: `dfd0297a`. Status: approved 2026-12-25.

## Intent

The third docs pass compared the model pages with the code and found eleven
defects. Two more, found while reviewing the plan, were added on request (items
13 and 14). The pages now describe the wrong behaviour faithfully. This work
corrects the code and then the pages, so that each model follows one set of
equations in every protocol.

## Goals

- Every defect below is fixed at its root, in every protocol it reaches.
- Every fix has a regression test that fails on `dfd0297a`.
- Every fix edits its docs page(s) in the same commit, removing the text that
  describes the old behaviour, and adds a `CHANGELOG.md` `[Unreleased]` entry.
- Entries that change numerical results or an output's type say so.

## Non-goals

- A yield stress for the schematic ITT-MCT model (needs a new solver).
- Stress overshoot in ITT-MCT, an STZ ageing term or an STZ `chi_0` parameter.
- The Gaussian (`linear`) VLB extension divergence at rates of `k_d/2` and
  above, which is a property of that model.
- Bayesian inference for ITT-MCT, which stays unsupported.
- MIKH `eta` in the return mapping and flow curve (see item 2).
- Changes to shared Bayesian code in `rheojax/core`. Item 14 changes `fit()` there.
- The schematic ITT-MCT creep rate law, which does not scale with `Gamma` above 1.
- New parameters, new dependencies or unrelated refactoring.

## Anti-goals

- A solver failure or a truncated stress grid that passes silently.
- A test loosened to accept a wrong value.
- Reduced precision anywhere: float64 only.

## Approaches

| Question | Options | Chosen |
|---|---|---|
| MIKH `mu_p` | one law everywhere; or keep two laws and align `predict_startup` | one law (user) |
| SPP yield stresses | redefine; or rename only | redefine (user) |
| HL small strain | quiescent state for the fluid; or a pre-shear option | quiescent state, frozen glass (user) |
| ITT-MCT creep | nonlinear solver now; or a separate plan | now, as the last task (user) |
| Delivery | one task and commit per defect; or one per model family | one per defect, so each can be reviewed or reverted alone |

## Design

Items marked **[call]** were decided while writing this spec, not by the user.

### 1. DMT: `eta_inf` in the transients

File: `rheojax/models/dmt/local.py`. Only the elastic (Maxwell) variant changes.
The viscous variant and the nonlocal model already carry `eta_inf` in their
algebraic stress.

Law, the one SAOS already uses:

    sigma = sigma_M + eta_inf*gdot
    d(sigma_M)/dt = G(lam)*gdot - sigma_M/theta_1,   theta_1 = (eta - eta_inf)/G

- Applies to startup, relaxation, creep and LAOS, in the simulate, predict, fit
  and `model_function` paths, for both closures.
- The steady flow curve is unchanged. Startup gains an immediate `eta_inf*gdot`.
  With the Herschel-Bulkley closure the two agree only above about 1e-5 1/s:
  the transients regularize the yield stress there and the flow curve does not.
  That difference exists today and stays. **[call]**
- `eta - eta_inf` can reach 0 (`lam = 0`); `sigma_M` must then go to 0, with
  finite values and gradients.
- Relaxation: `sigma_init` is the stress just after flow stops, i.e.
  `sigma_M(0+)`. The `eta_inf*gdot` part has already vanished. **[call]**
- Creep: `gdot = (sigma_0 - sigma_M)/eta_inf`, with `sigma_M(0) = 0`. The strain
  starts at 0 and reaches the elastic strain over the retardation time, instead
  of jumping. The equation is
  stiff for small `eta_inf`, so an implicit adaptive ODE solver integrates
  stress, structure and strain together, for both closures and any sign of
  the load. Structure is driven by the total rate, as in startup. This replaces
  the present creep law, which tracks `sigma_0/G(lam)` separately and drives
  structure by the viscous rate. Creep fits get slower. **[call]**
- Consequence for the docs: with `c > 1` and small `eta_inf`, the fast initial
  strain itself breaks structure down (as `eta_inf^(1-c)`), just as a fast
  startup does.

Acceptance:
- Small-amplitude LAOS gives the same G' and G'' as SAOS within 1%.
- Startup at long time equals the flow curve within 0.1%.
- Creep at long time gives `sigma_0/eta(lam_ss)`.
- As `eta_inf` goes to 0 with `c <= 1` and small stress, creep after the fast
  transient approaches `J = 1/G`.

### 2. MIKH and MLIKH: `mu_p` in every protocol

Files: `rheojax/models/ikh/_kernels.py`, `mikh.py`, `ml_ikh.py`.

The return mapping (`predict`, `fit`, startup, LAOS, time-domain oscillation)
and the flow curve ignore `mu_p`; `predict_startup` uses it. At rate 1 with
`mu_p = 20` and `eta = 1e12`, `predict_startup` gives 563.4 Pa and the other two
give 543.4 Pa.

- Add `mu_p/dt` to the consistency condition only, never to the stress update.
  This backward-Euler Perzyna term matches the convention in
  `rheojax/models/fikh/_kernels.py` (lines 333-339 and 509-511).
- Flow curve: add `mu_p*|gdot|`.
- `eta` stays out of these protocols. **[call]** It also differs between the two
  paths, but at its default of 1e6 Pa.s it would remove the low-rate yield
  plateau: at 1e-4 1/s the flow curve would drop from about 560 to 100 Pa. The
  docs state this remaining difference: `predict_startup`, creep and relaxation
  include `eta`, and agree with `predict` when `eta*|gdot|` is far above yield.
- MLIKH: per-mode yield applies the term in each mode; the weighted-sum form has
  one yield surface and applies it once. **[call]** It has no `eta` parameter and
  gains none.
- Fitting **[call]**: `mu_p` is estimated from startup, LAOS and time-domain
  oscillation, which share one law. A
  flow-curve-only fit holds it at its current value and logs that, because the
  data determine only `mu_p + eta_inf`.
- Bayesian **[call]**: `mu_p` is sampled like any free parameter, with no change
  to core code. The docs warn that a flow curve determines only the sum, and show
  how to fix `mu_p`.
- Rename or narrow `_NOT_IN_RETURN_MAPPING` to `eta`, and correct the docstrings
  that call the `mu_p` difference intentional.

Acceptance: with `eta = 1e12` and `mu_p` in {1e-3, 20}, `predict_startup`,
`predict(startup)` at long time and the flow curve agree within 0.5%, and startup
curves agree within 1% on a fine grid. MLIKH with one mode equals MIKH at
`eta = 1e12`. Default flow curves change only by `mu_p*|gdot|`.

### 3. VLBVariant: FENE extension

File: `rheojax/models/vlb/variant.py`, `predict_uniaxial_extension`.

Use the relaxation the shear kernels already use, `k_d*(1 - f*mu)`, for both
breakage types:

    d(mu_11)/dt = k_d*(1 - f*mu_11) + 2*rate*mu_11
    d(mu_22)/dt = k_d*(1 - f*mu_22) - rate*mu_22

Solve for the steady state directly, or integrate and check that the solve
succeeded. A failure raises or logs; it is never returned as a number.

Acceptance: finite and increasing from `1e-3*k_d` to `1e3*k_d`; negative rates
(compression) stay regular with positive `mu`; trace of `mu`
stays below `L_max^2 + 3`; low rates give `3*eta*rate`; large `L_max` at low
rate matches the Gaussian result. The `linear` output is unchanged.

### 4. VLBNonlocal: FENE relaxation

Files: `rheojax/models/vlb/nonlocal_model.py` (right-hand sides near lines 306
and 587) and `rheojax/models/vlb/_kernels.py` (near line 1444).

Multiply `mu` by `f` in the relaxation terms when `stress_type` is `fene`.
Check the creep paths near lines 476 and 676 and use the FENE stress there if
they can be reached with it. Prefer one shared local right-hand side to three
corrected copies.

The solver raises `eta_s` to at least `0.01*G0/k_d_0` for stability. That floor
stays, and the docs mention it. **[call]** Compare the models with the same
`eta_s` in both, set above the floor.

Acceptance: under that condition a uniform nonlocal run equals VLBVariant FENE
within 1% (today 10050 against 3872 Pa, where the floor adds only 50 Pa).

### 5. VLBLocal: LAOS harmonics

File: `rheojax/models/vlb/local.py`.

- `extract_laos_harmonics` takes the frequency from the result it is given.
  `simulate_laos` records it. A result without one raises, instead of assuming a
  period of 1 or using the frequency of an earlier simulation. **[call]**
- Use the true sample spacing and a window of whole cycles.
- VLBVariant falls back to `omega = 1.0`; give it the same rule.

Acceptance: at `omega` 0.1, 1 and 7.3, linear VLB gives `I3/I1 < 1e-6` and a
first harmonic equal to |G*|·gamma_0 within 0.5%.

### 6. `vlb_dissipation`

File: `rheojax/models/vlb/_kernels.py`. No model or test calls it.

    D = (G0*k_d/2) * (tr(mu) + tr(mu^-1) - 6)

Add `mu_xy` to the signature and use the full tensor. The function is kept, not
deleted, because the docs present it. **[call]**

Acceptance: zero at equilibrium, non-negative for positive-definite `mu`, and
equal to `G0*gdot^2/k_d` in steady shear.

### 7. SPP metrics

Files: `rheojax/utils/spp_kernels.py`, `rheojax/transforms/spp_decomposer.py`,
`rheojax/cli/spp.py`, `rheojax/visualization/transform_plotter.py`.

| Output | New definition | Linear response |
|---|---|---|
| `sigma_sy` | peak \|stress\| in the cycle | \|G*\|·gamma_0 |
| `sigma_dy` | \|stress\| at flow reversal (rate = 0) | G'·gamma_0 |
| `G_cage` | d(stress)/d(strain) where stress = 0 | \|G*\|²/G' |

- Average each over the half cycles between flow reversals. The peak is the
  largest |stress|; the slope is taken at the first zero crossing along the flow. The peak must not be biased upward by
  noise: read it from a fit with a constant and all harmonics that stand out
  from the residual, because the existing reconstruction keeps odd harmonics
  only. Use the measured strain and rate when the data has them.
- A reversal is a change of sign of the rate, counted once, also when it falls
  on a sample, on a run of zeros or on the closing sample. A zero without a
  change of sign is not one. `dynamic_yield_stress` follows this too. **[call]**
- The harmonics follow the accumulated drive phase, since the numerical path
  accepts a frequency per sample. When it varies, each cycle is fitted on its
  own and the metrics are averaged. When it changes by more than 1% within a
  cycle, the yield stress at reversal and `G_cage` are undefined: NaN and a
  warning. **[call]**
- The fit uses at most one unknown per two samples, so that the noise can be
  measured on short records. **[call]**
- `G_cage` becomes a number. The old per-sample array is kept under the new key
  `G_apparent`, and the plotter uses that key. This is a breaking change to the
  output. **[call]**
- The CLI reports `G_cage` directly; `_cage_modulus_mean` is removed and the
  existing output field name is kept. **[call]**
- `G_cage` is NaN with a logged warning when the strain rate vanishes where
  stress = 0 (a purely viscous response has no finite slope).
- `yield_from_displacement_stress` is a separate set of criteria and does not
  change. The docs say how the two differ.
- `SPPYieldStress` has its own parameter `G_cage`, which means G' (its peak
  stress is `gamma_0*sqrt(G_cage^2 + (K_flow*omega)^2)`). It keeps that meaning.
  Because `sigma_dy` now tends to G'·gamma_0 and `sigma_sy` to |G*|·gamma_0, the
  low-amplitude estimate moves from the static to the dynamic fit; otherwise the
  viscous part is counted twice. A static-only fit leaves `G_cage` at its value
  and logs that. The wrong comment near line 326 is corrected, and the docs
  explain the two uses of the name. **[call]**
- In `rheojax/pipeline/workflows.py`, the amplitude sweep has both yield stresses
  and sets the model's `G_cage` from the dynamic one. Also check
  `rheojax/gui/services/transform_service.py`.

Acceptance: the linear column holds within 0.5%; the two yield stresses differ
whenever G'' is not 0; 1% noise shifts `sigma_sy` by less than 1%.

### 8. ITT-MCT schematic

Files: `rheojax/models/itt_mct/schematic.py`, `_kernels.py`,
`_kernels_diffrax.py`.

- LAOS must use the strain accumulated since each past time:
  `sigma(t) = integral of gdot(t')*h(gamma(t) - gamma(t'))^2*G(t - t') dt'`.
  This is a true memory integral, so the per-mode ODE is dropped. Move the
  isotropic model's integrator (`isotropic.py`, `_predict_laos`) into a shared
  function that takes the modes and the decorrelation function. Keep its
  resolution warnings. Note that the isotropic model uses `h`, not `h^2`.
- Remove `solve_laos_trajectory`, `f12_volterra_laos_rhs` and `laos_max_step`
  once nothing uses them, including the call in `precompile`.
- One helper returns the stress prefactor (`G_inf` or the microscopic value),
  and every protocol uses it, SAOS included. With the microscopic value, `G_inf`
  has no effect, so fits hold it. **[call]**

Acceptance: small-amplitude LAOS matches SAOS within 1%; a direct quadrature of
the integral agrees within 1% at strain amplitudes of 1 and 5 times `gamma_c`;
for both stress forms, startup at long time equals the flow curve within 2%, and
every protocol scales by the same factor.

### 9. ITT-MCT isotropic: stale S(k)

File: `rheojax/models/itt_mct/isotropic.py`.

Refresh the k-grid, S(k) and vertex when `phi`, `sigma_d`, the S(k) source or
the user's S(k) data differ from those used for the cached values. Check at the
point of use, so `set_value`, fits and direct writes are all covered. User S(k)
data are never replaced by Percus-Yevick.

Acceptance: after any change, every protocol equals a newly built model exactly
(today 0.1529 against 0.1462 for `phi`, and 0.0099 against 10.92 for
`sigma_d`). A fit that starts from a different `phi` recovers the true one from
synthetic data. An unchanged model does not recompute.

### 10. HL: grid, time step and resting state

Files: `rheojax/utils/hl_kernels.py`, `rheojax/models/hl/hebraud_lequeux.py`.

Startup error has two causes, both confirmed. The stress grid is too narrow
(half-width 5), and the needed width grows with rate. The time step also breaks
the diffusion limit `D*dt_sub/ds^2 <= 0.5`: at a scaled rate
`w = G0*gdot*tau/sigma_c` of 10, startup ends at 19.04 when that number is 0.6
and at 10.04 when it is 0.15 (flow curve 10.05).

- Width: the exact stationary tail decays over
  `nu = (sqrt(w^2 + 4d) + w)/2` in units of `sigma_c`, with `d <= alpha`. Use at
  least `sigma_c*(1 + 12*nu)`, following the creep rule (`creep_sigma_max`). LAOS
  uses the peak rate.
- Step: startup, relaxation, LAOS and creep keep `C + 3N <= 0.9`, where `C` is
  the Courant number and `N = D*dt_sub/ds^2`. Separate limits are not enough,
  and the tail flux below can double the exchange at a face. **[call]**
- SAOS raises when the step cap leaves fewer than 100 steps per period, because
  the moduli would be aliased. **[call]**
- Yield sink: apply transport first, then yielding as a separate stage that
  removes the exact fraction `1 - exp(-dt_sub/tau)` and reinjects it. The
  activity uses a matching factor, chosen so that the split step keeps the
  resting state. The explicit form is unstable for
  `dt_sub > tau`, whatever the grid. **[call]**
- Resolution: target `ds = sigma_c/20.5` with an odd bin count, so that a cell
  face lies at `sigma_c`. `ds = 0.1*sigma_c` misses the 1% target (up to 2.7%
  low). **[call]**
- Fit and Bayesian trial points move `alpha`, `tau` and `sigma_c` while the bin
  and step counts are fixed. The kernel therefore computes `ds` from the trial
  values, as the largest of the target, the width and the stability spacing. A
  trial point can be coarse but is never unstable or truncated. **[call]**
- After a fit, the schedule is rebuilt at the fitted values. If the fit used
  `ds` above `0.1*sigma_c`, it is repeated once from there, then warns. `predict`
  warns under the same condition and when more than 1e-3 of the reinjected
  probability came from the grid edge. Never truncate silently.
- Predict, fit and `model_function` use the same rule, applied to the times of
  each call. Only creep still stores a grid with the fit, because a stored
  schedule would end at the last fitted time. LAOS and SAOS keep at least 100
  steps per period. **[call]**
- Resting state, one helper for relaxation, startup, creep, LAOS and SAOS
  **[call]**:
  - `alpha > 0.5`: the exact quiescent solution. With `s = stress/sigma_c`,
    `r = (sqrt(4*alpha - 1) - 1)/2` and `d = r^2`, the density is proportional
    to `r + 1 - |s|` for `|s| <= 1` and to `r*exp(-(|s| - 1)/r)` beyond.
  - `alpha <= 0.5`: the present narrow, frozen state.
- The scheme must hold this state at zero drive. The tail beyond `sigma_c` is
  thinner than a cell when `alpha` is near 0.5, so the diffusive flux at and
  beyond `sigma_c` uses the exact exponential shape of the tail. Activity
  stays within 2% over 200 `tau` for `alpha` from 0.501 at the target spacing. Slow-flow stress also
  improves. **[call]**
- Consequence: the starting state jumps at `alpha = 0.5`, so transient fits that
  cross it see a kink. The docs say so. Reference data in `tests/models/hl` are
  regenerated only where this change explains the difference.

Acceptance: startup reaches the flow curve within 1% for `w` in {0.1, 2, 10} and
`alpha` in {0.3, 0.7}; for `alpha = 0.7` the resting state is stationary under
zero flow and a strain of 0.1 relaxes toward 0; for `alpha = 0.3` it stays
frozen; the existing fit-time test still passes.

### 11. STZ: NaN in startup

Files: `rheojax/models/stz/conventional.py`, `_kernels.py`, `_base.py`.

Cause: the solver works with stress in Pa (about 1e6) next to an STZ density as
small as `exp(-1/chi)`, and reaches its step limit. With `chi_inf = 0.05` and
times up to 1000 s, `predict` returns 2000 NaN; up to 10 s it returns none.
Raising the limit, a tighter root solve and rescaling stress alone did not clear
every case. Solving for `(stress/sigma_y, chi, ln Lambda)` gave no failure in the
minimal and standard variants for `chi_inf` from 0.01 to 1.0 and times up to
1e4 s. The full variant also loses digits in `tanh(stress/sigma_y) - m`, and its
LAOS is NaN today at `chi_inf` of 0.2 and 0.3.

- Use that state in every solve of `stz_ode_rhs`: startup, relaxation, creep,
  LAOS and the Bayesian path. Public outputs keep their units. Variants without
  a density state scale stress only.
- In the full variant, solve for `stress/sigma_y - atanh(m)` instead of the
  stress, which keeps those digits. **[call]**
- In the full variant the bias `m` follows the direction of the plastic flow,
  not the sign of the stress. Today it cannot change sign after a reversal, so
  steady reverse flow ends with a positive stress, against the documented
  steady state. LAOS and flow-reversal results change. **[call]**
- When the solver fails, log a warning naming the protocol and the reason. The
  values stay NaN so that fits can reject the point.

Acceptance: no NaN through `predict` for `chi_inf` in {0.01, 0.02, 0.05, 0.1,
0.3} and end times of 1, 100 and 1e4 s; results that worked before agree within
0.1%; gradients are finite.

### 12. ITT-MCT isotropic: nonlinear creep

File: `rheojax/models/itt_mct/isotropic.py`. Depends on items 8 and 9.

Solve for the strain that keeps the stress at `sigma_0`:

    sigma_0 = integral of h(gamma(t) - gamma(t'))*G(t - t') d(gamma(t'))

- The strain includes the elastic jump at t = 0, which satisfies
  `sigma_0 = G(0)*gamma_c*sqrt(pi)/2*erf(gamma_0/gamma_c)`.
- Return `J = gamma/sigma_0`, which is even in stress; at zero stress return the
  linear compliance. The limits below apply to `|sigma_0|`. The step grid must cover both the fastest mode and
  the requested times. The scheme is left to the builder.
- Stress limits at default parameters: static yield
  `G_inf*gamma_c*sqrt(pi)/2 = 0.0806 Pa`, and a maximum of
  `G(0)*gamma_c*sqrt(pi)/2 = 38.4 Pa`. At or above the maximum no solution
  exists, so raise `ValueError` stating the limit.
- During a fit such a trial point must not crash or distort the derivatives.
  The creep residual in `rheojax/models/itt_mct/_base.py` continues smoothly
  past the limit; the fitted result must be below it.
- The default `sigma_applied = 1.0 Pa` is above yield at default parameters, so
  default creep results change. This is a breaking change.

Acceptance: small stress matches the present linear J(t) within 1%; below yield
the strain levels off at the value given by `G_inf`; above yield the long-time
rate matches the inverted flow curve within 2%; inserting the solution into the
stress integral returns `sigma_0` within 1%.

### 13. ITT-MCT schematic: time units

Cause: the memory modes and several time grids are fixed in seconds, while the
equations hold time only as `Gamma*t`. SAOS is right only near `Gamma = 1`: at
`Gamma = 1000` the storage modulus is up to 50 times too large at low frequency.
The modes are shared, so relaxation and the flow curve are wrong too.

- Compute the modes and grids in units of `1/Gamma`. Results at `Gamma = 1` do
  not move. Fixing the shared modes changes relaxation, startup, the flow curve
  and LAOS as well as SAOS. **[call]**

Acceptance: SAOS, flow curve, startup and relaxation depend on `omega/Gamma`,
`rate/Gamma` and `Gamma*t` only, for `Gamma` from 1e-3 to 1e5.

### 14. Failed refits

Cause: `fit()` stores the new data, protocol and starting values before it runs,
so a refit that fails leaves them next to the old results, in every model.

- A fit that raises, or returns an unsuccessful result because the solve failed,
  leaves the model as it was before the call. A failed first fit leaves it
  unfitted. **[call]**

Acceptance: for every registered model, a forced failure changes no attribute
and no parameter.

## Docs and changelog

| Item | Pages under `docs/source/` |
|---|---|
| 1 | `models/dmt/dmt.rst` |
| 2 | `models/ikh/mikh.rst`, `ml_ikh.rst` |
| 3-6 | `models/vlb/`: `vlb_variant.rst`, `vlb_nonlocal.rst`, `vlb_protocols.rst`, `vlb.rst`, `vlb_advanced.rst` |
| 7 | `models/spp/`, `transforms/spp.rst`, `user_guide/03_advanced_topics/` (`spp_analysis.rst`, `thixotropy_yielding.rst`), `api/models.rst`, and the four notebooks that use these outputs |
| 8, 9, 12 | `models/itt_mct/` (schematic, isotropic, protocols) |
| 10 | `models/hl/hebraud_lequeux.rst` |
| 11 | `models/stz/stz_conventional.rst` |
| 13 | `models/itt_mct/itt_mct_schematic.rst` |
| 14 | `user_guide/04_practical_guides/modular_api.rst` |

Search all of `docs/source` and the docstrings for each old statement; this
table is a starting point. Sphinx must build without new warnings.

## Order and verification

- Order: 6, 5, 4, 3, 1, 2, 7, 11, 10, 8, 9, 12, 13, 14.
- For each item, list the existing tests that pin the old behaviour. Change one
  only when the new equation explains the new value, and say so in the commit.
- After each item, run that family's tests, `ruff` and `mypy`. At the end, run
  the full suite and the docs build.

## Left to the builder

Helper names, root-finding and quadrature schemes, internal step limits, and
whether a shared kernel lives in the model folder or `rheojax/utils`.
