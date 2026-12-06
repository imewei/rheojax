# Bayesian support sweep by model and protocol (2026-12-05)

Purpose: the physics/math/documentation audit asks that Bayesian support be checked per model and protocol at the public fit path before any universal claim is made. This page records the result of that check.

## Method

For each registered model class and each of the protocols `flow_curve`, `oscillation` and `relaxation` that the registry lists for it, a fresh instance with default parameters does the following: `predict`, 2 % multiplicative noise, public NLSQ `fit`, then public `fit_bayesian`. A cell is **completed** only if every stage ran and `fit_bayesian` returned diagnostics. This is a *smoke test of the code path*: 40 warmup and 40 samples on one chain say nothing about convergence, R-hat or ESS, and a completed cell does not show that the posterior is well identified. Transient protocols that need extra kwargs (`startup`, `creep`, `laos`) were not probed.

### Grids, noise and provenance

- `flow_curve` and `oscillation`: `x = np.logspace(-2, 2, 15)` (15 points, 1e-2 to 1e2). `relaxation`: `x = np.linspace(0.05, 5.0, 20)` (20 points). No protocol kwargs were passed, so a model that requires one (for example `gamma_dot` or `gamma0` for relaxation) is reported as not probed.
- Data: `predict(x, test_mode=protocol)` at default parameters, then `y *= 1 + 0.02 * rng.standard_normal(y.shape)` with `rng = np.random.default_rng(0)`. A non-finite default prediction stops the cell before noise is added.
- NLSQ: library defaults. Bayesian: `fit_bayesian(x, y, test_mode=protocol, num_warmup=40, num_samples=40, num_chains=1, seed=0)`.
- First pass: 127 jobs, 3 concurrent workers, 240 s limit per job. Retry: the 10 jobs that timed out were run again with 3 workers and a 900 s limit. Three completed (`fikh` relaxation 501.7 s, `fluidity_local` relaxation 318.4 s, `hvm` relaxation); seven timed out again. A retry result replaces the first-pass result for its cell.
- Environment: `JAX_PLATFORMS=cpu` and `OMP_NUM_THREADS=1` were set for every job. The machine was shared with other test jobs, so the times quoted above are the durations observed under that load, not measurements of the models alone.

## Summary

127 cells: 98 completed, 8 unavailable, 1 default prediction failed, 13 not probed, 7 timed out.

## Cells that are not completed

| Model | Protocol | Status | Reason |
|---|---|---|---|
| `dmt_nonlocal` | flow_curve | unavailable | NLSQ ok; Bayesian stage fails: class has no `model_function(X, params, test_mode)` |
| `fikh` | oscillation | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `fluidity_nonlocal` | relaxation | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `fmlikh` | oscillation | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `hebraud_lequeux` | flow_curve | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `hebraud_lequeux` | oscillation | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `hebraud_lequeux` | relaxation | not probed | probe omitted required `gamma0` for relaxation |
| `hvnm` | relaxation | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `itt_mct_isotropic` | flow_curve | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `itt_mct_isotropic` | oscillation | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `itt_mct_isotropic` | relaxation | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `itt_mct_schematic` | flow_curve | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `itt_mct_schematic` | oscillation | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `itt_mct_schematic` | relaxation | unavailable | `fit_bayesian` raises: Bayesian inference is explicitly unsupported |
| `lattice_epm` | flow_curve | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `lattice_epm` | oscillation | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `lattice_epm` | relaxation | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `mikh` | oscillation | not probed | oscillation needs a (time, strain) history, probe passed frequencies |
| `ml_ikh` | oscillation | not probed | oscillation needs a (time, strain) history, probe passed frequencies |
| `stz_conventional` | relaxation | default prediction failed | default `tau0` gives 0/20 finite predictions on the relaxation grid (20/20 finite at `tau0 = 1e-6`); NLSQ and Bayesian stages were never reached, so Bayesian support is not assessed |
| `tensorial_epm` | flow_curve | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `tensorial_epm` | oscillation | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `tensorial_epm` | relaxation | not probed | `predict` returns `RheoData` for array input; the probe could not read it |
| `tnt` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_cates` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_loop_bridge` | flow_curve | timed out | no result within 240 s in the first pass nor within 900 s on the retry (three jobs ran concurrently in both passes); unresolved, not shown to be a defect |
| `tnt_loop_bridge` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_multi_species` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `vlb_nonlocal` | flow_curve | unavailable | `predict` raises NotImplementedError (use `simulate_steady_shear`) |

## Full matrix

| Model | flow_curve | oscillation | relaxation |
|---|---|---|---|
| `bingham` | completed | - | - |
| `carreau` | completed | - | - |
| `carreau_yasuda` | completed | - | - |
| `cross` | completed | - | - |
| `dmt_local` | completed | completed | completed |
| `dmt_nonlocal` | unavailable | - | - |
| `fikh` | completed | timed out | completed |
| `fluidity_local` | completed | completed | completed |
| `fluidity_nonlocal` | completed | completed | timed out |
| `fluidity_saramito_local` | completed | completed | completed |
| `fluidity_saramito_nonlocal` | completed | - | - |
| `fmlikh` | completed | timed out | completed |
| `fractional_burgers` | - | completed | completed |
| `fractional_jeffreys` | completed | completed | completed |
| `fractional_kelvin_voigt` | - | completed | completed |
| `fractional_kv_zener` | - | completed | completed |
| `fractional_maxwell_gel` | - | completed | completed |
| `fractional_maxwell_liquid` | - | completed | completed |
| `fractional_maxwell_model` | - | completed | completed |
| `fractional_poynting_thomson` | - | completed | completed |
| `fractional_zener_ll` | - | completed | completed |
| `fractional_zener_sl` | - | completed | completed |
| `fractional_zener_ss` | - | completed | completed |
| `generalized_maxwell` | completed | completed | completed |
| `giesekus` | completed | completed | completed |
| `giesekus_multi` | completed | completed | - |
| `hebraud_lequeux` | timed out | timed out | not probed |
| `herschel_bulkley` | completed | - | - |
| `hvm` | completed | completed | completed |
| `hvnm` | completed | completed | timed out |
| `itt_mct_isotropic` | unavailable | unavailable | unavailable |
| `itt_mct_schematic` | unavailable | unavailable | unavailable |
| `lattice_epm` | not probed | not probed | not probed |
| `maxwell` | completed | completed | completed |
| `mikh` | completed | not probed | completed |
| `ml_ikh` | completed | not probed | completed |
| `power_law` | completed | - | - |
| `sgr_conventional` | completed | completed | completed |
| `sgr_generic` | completed | completed | completed |
| `spp_yield_stress` | completed | - | - |
| `springpot` | - | completed | completed |
| `stz_conventional` | completed | completed | default prediction failed |
| `tensorial_epm` | not probed | not probed | not probed |
| `tnt` | completed | completed | not probed |
| `tnt_cates` | completed | completed | not probed |
| `tnt_loop_bridge` | timed out | completed | not probed |
| `tnt_multi_species` | completed | completed | not probed |
| `tnt_sticky_rouse` | completed | completed | completed |
| `vlb` | completed | completed | completed |
| `vlb_multi_network` | completed | completed | completed |
| `vlb_nonlocal` | unavailable | - | - |
| `vlb_variant` | completed | completed | completed |
| `zener` | completed | completed | completed |

`-`: the registry does not list that protocol for the model. `not probed`: the probe was inadequate for that cell, so the cell says nothing about the model.

## Consequences for documentation

- Do not state that every model supports NLSQ-to-NUTS fitting. ITT-MCT (both variants) raises from `fit_bayesian`; `dmt_nonlocal` flow-curve Bayesian fitting fails for lack of `model_function`; `vlb_nonlocal` flow curve has no array `predict`.
- A completed cell is a code-path check only. Convergence claims need R-hat, ESS and BFMI from a production-length run.
- Historical at the sweep revision, fixed at the merge with main: DMT LAOS `model_function` ignored explicit `gamma_0`/`omega` keyword arguments on an unfitted instance. FIKH and FMLIKH relaxation now also require an explicit `sigma_0`, which this sweep did not pass; that changes a prerequisite and adds no Bayesian completion count.
- Reproduce one cell with `python docs/verification/bayesian_support_sweep_probe.py <model> <protocol>` (prints one `JSON {...}` line). The first-pass and retry logs were kept outside the repository.

