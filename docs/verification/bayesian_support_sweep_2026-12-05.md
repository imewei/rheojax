# Bayesian support sweep by model and protocol (2026-12-05)

Purpose: the physics/math/documentation audit asks that Bayesian support be checked per model and protocol at the public fit path before any universal claim is made. This page records the result of that check.

## Method

For each registered model class and each of the protocols `flow_curve`, `oscillation` and `relaxation` that the registry lists for it, a fresh instance (default parameters) does the following: `predict` at the defaults, 2 % multiplicative noise, public NLSQ `fit`, then public `fit_bayesian` with `num_warmup=40, num_samples=40, num_chains=1, seed=0`. A cell is **ok** only if every stage completed and returned diagnostics. This is a *smoke* test of the code path: the chains are far too short to say anything about convergence, R-hat or ESS, and a pass does not show that the posterior is well identified. Transient protocols that need extra kwargs (`startup`, `creep`, `laos`) were not probed. The first pass ran with a 240 s limit per job and 3 concurrent workers on a shared machine; every job that timed out was re-run alone with a 900 s limit.

## Summary

Cells: 127 (UNSUPPORTED 9, not probed 13, ok 98, slow 7).

## Cells that are not ok

| Model | Protocol | Status | Reason |
|---|---|---|---|
| `dmt_nonlocal` | flow_curve | UNSUPPORTED | NLSQ ok; Bayesian fails: class has no `model_function(X, params, test_mode)` |
| `fikh` | oscillation | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `fluidity_nonlocal` | relaxation | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `fmlikh` | oscillation | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `hebraud_lequeux` | flow_curve | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `hebraud_lequeux` | oscillation | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `hebraud_lequeux` | relaxation | not probed | probe omitted required `gamma0` for relaxation |
| `hvnm` | relaxation | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `itt_mct_isotropic` | flow_curve | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `itt_mct_isotropic` | oscillation | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `itt_mct_isotropic` | relaxation | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `itt_mct_schematic` | flow_curve | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `itt_mct_schematic` | oscillation | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `itt_mct_schematic` | relaxation | UNSUPPORTED | Bayesian inference explicitly unsupported (raises with a clear message) |
| `lattice_epm` | flow_curve | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `lattice_epm` | oscillation | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `lattice_epm` | relaxation | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `mikh` | oscillation | not probed | oscillation needs a (time, strain) history, probe passed frequencies |
| `ml_ikh` | oscillation | not probed | oscillation needs a (time, strain) history, probe passed frequencies |
| `stz_conventional` | relaxation | UNSUPPORTED | default-parameter prediction is non-finite |
| `tensorial_epm` | flow_curve | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `tensorial_epm` | oscillation | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `tensorial_epm` | relaxation | not probed | `predict` returns `RheoData` for array input, probe could not read it |
| `tnt` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_cates` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_loop_bridge` | flow_curve | slow (>900 s) | did not finish within the limit on a loaded shared machine; unresolved, not shown to be a defect (a re-run alone with a 900 s limit also timed out) |
| `tnt_loop_bridge` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `tnt_multi_species` | relaxation | not probed | probe omitted required `gamma_dot` for relaxation |
| `vlb_nonlocal` | flow_curve | UNSUPPORTED | `predict` raises NotImplementedError (use `simulate_steady_shear`) |

## Full matrix

| Model | flow_curve | oscillation | relaxation |
|---|---|---|---|
| `bingham` | ok | - | - |
| `carreau` | ok | - | - |
| `carreau_yasuda` | ok | - | - |
| `cross` | ok | - | - |
| `dmt_local` | ok | ok | ok |
| `dmt_nonlocal` | UNSUPPORTED | - | - |
| `fikh` | ok | slow (>900 s) | ok |
| `fluidity_local` | ok | ok | ok |
| `fluidity_nonlocal` | ok | ok | slow (>900 s) |
| `fluidity_saramito_local` | ok | ok | ok |
| `fluidity_saramito_nonlocal` | ok | - | - |
| `fmlikh` | ok | slow (>900 s) | ok |
| `fractional_burgers` | - | ok | ok |
| `fractional_jeffreys` | ok | ok | ok |
| `fractional_kelvin_voigt` | - | ok | ok |
| `fractional_kv_zener` | - | ok | ok |
| `fractional_maxwell_gel` | - | ok | ok |
| `fractional_maxwell_liquid` | - | ok | ok |
| `fractional_maxwell_model` | - | ok | ok |
| `fractional_poynting_thomson` | - | ok | ok |
| `fractional_zener_ll` | - | ok | ok |
| `fractional_zener_sl` | - | ok | ok |
| `fractional_zener_ss` | - | ok | ok |
| `generalized_maxwell` | ok | ok | ok |
| `giesekus` | ok | ok | ok |
| `giesekus_multi` | ok | ok | - |
| `hebraud_lequeux` | slow (>900 s) | slow (>900 s) | not probed |
| `herschel_bulkley` | ok | - | - |
| `hvm` | ok | ok | ok |
| `hvnm` | ok | ok | slow (>900 s) |
| `itt_mct_isotropic` | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED |
| `itt_mct_schematic` | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED |
| `lattice_epm` | not probed | not probed | not probed |
| `maxwell` | ok | ok | ok |
| `mikh` | ok | not probed | ok |
| `ml_ikh` | ok | not probed | ok |
| `power_law` | ok | - | - |
| `sgr_conventional` | ok | ok | ok |
| `sgr_generic` | ok | ok | ok |
| `spp_yield_stress` | ok | - | - |
| `springpot` | - | ok | ok |
| `stz_conventional` | ok | ok | UNSUPPORTED |
| `tensorial_epm` | not probed | not probed | not probed |
| `tnt` | ok | ok | not probed |
| `tnt_cates` | ok | ok | not probed |
| `tnt_loop_bridge` | slow (>900 s) | ok | not probed |
| `tnt_multi_species` | ok | ok | not probed |
| `tnt_sticky_rouse` | ok | ok | ok |
| `vlb` | ok | ok | ok |
| `vlb_multi_network` | ok | ok | ok |
| `vlb_nonlocal` | UNSUPPORTED | - | - |
| `vlb_variant` | ok | ok | ok |
| `zener` | ok | ok | ok |

`-` means the registry does not list that protocol for the model. `not probed` means the probe itself was inadequate for that cell (see the reason above), so it says nothing about the model.

## Consequences for documentation

- Do not state that every model supports NLSQ-to-NUTS fitting. ITT-MCT (both variants) raises an explicit error from `fit_bayesian`; `dmt_nonlocal` flow-curve Bayesian fitting fails for lack of `model_function`; `vlb_nonlocal` has no array `predict`.
- A pass here is a code-path check only. Convergence needs the diagnostics the audit requires (R-hat, ESS, BFMI) on a production-length run.
- DMT LAOS `model_function` ignores explicit `gamma_0`/`omega` keyword arguments on an unfitted instance (found in review, not changed).
- Reproduce a cell with the sweep driver described under Method; the per-job JSON records were kept in `/tmp/claude-1000/p/sweep_results.jsonl` (not committed).

