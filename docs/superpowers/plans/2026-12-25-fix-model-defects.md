# Model Defect Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the model defects found in the docs update, so that each model follows one set of equations in every protocol and its docs page states them.

**Architecture:** One task, one commit per defect: regression test, fix, docs page, changelog entry. Tasks are independent except that Task 12 uses the memory integral from Task 10 and the cache check from Task 11. Small, isolated fixes come first and the new solver comes last.

**Tech Stack:** Python 3.12+, JAX (float64), diffrax, SciPy, NumPyro, pytest, Sphinx, `uv`.

**Spec:** `docs/superpowers/specs/2026-12-25-fix-model-defects-design.md`. Read the matching numbered item before each task; its **Acceptance** paragraph is binding.

## Global Constraints

- float64 only. Import JAX with `safe_import_jax()`, never `import jax`.
- No new model parameters, no new dependencies, no change to shared Bayesian code in `rheojax/core`.
- A solver failure or a truncated stress grid must never pass silently.
- Never loosen a test to accept a wrong value. Change an existing expectation only when the new equation explains the new value, and say so in the commit body.
- **Tests are the contract; recipes are reference.** The equations, signatures, tolerances in tests, errors and warnings are required. Node counts, root-finder settings, sub-step counts, step-growth factors and noise thresholds are values that worked in a prototype. The spec leaves them to the builder, who may change them if every test in the task passes.
- **Keep return contracts.** A function used outside its own module, or by a test, keeps its arguments and return value unless the task says otherwise. Carry extra diagnostics through an internal helper. Before changing a signature, list the users with `grep -rnw NAME rheojax tests examples`.
- **Inputs every new code path must handle**: a single sample, times starting at 0 and after 0, zero drive, negative drive where today's code accepts it, both bounds of each parameter it reads, and traced `X` where `model_function` accepts it today.
- Every fix edits its docs in the same commit, removes the text that describes the old behaviour, and adds an entry under `## [Unreleased]` in `CHANGELOG.md`. Entries that change numerical results or an output's type say so.
- Commit subject at most 50 characters, conventional format, lowercase after the colon, no AI attribution. Stage files by name.

**Every task ends with the same closing steps**, called "Close the task" below:

1. Search for the old statement: `grep -rnE '<pattern given in the task>' docs/source rheojax examples`. Correct every hit that describes the old behaviour.
2. Run the family tests named in the task, then `uv run ruff check .` and `uv run mypy rheojax`. Expected: all pass, no new errors.
3. Run `uv run sphinx-build -q docs/source docs/_build`. Expected: no warning that is absent on `dfd0297a`.
4. Commit the test, code, docs and `CHANGELOG.md` together, with the subject given.

**Existing tests that state the old behaviour.** A sweep of `tests/` found these; any other failure is a regression until the new equation explains it.

| Task | Test | Change |
|---|---|---|
| 5 | `test_t0_stable_update.py:39,89-107`; `test_protocol_kwarg_consistency.py:22,32` | startup stress at `t = 0` is `eta_inf*gamma_dot`; LAOS loss gains `eta_inf*omega` |
| 5 | `test_dmt.py:403-461` | see Task 5 Step 4 |
| 7 | `tests/utils/test_spp_kernels.py:628` | static yield becomes the peak, `hypot(500, 250) = 559.017` for the linear case and the dense-grid maximum with the third harmonic; the reversal and `G_L` assertions stay |
| 7 | `tests/cli/test_spp.py:187-188` | delete with `_cage_modulus_mean`; the CSV column `G_cage_mean` and the printed "n/a" for NaN stay |
| 9 | `test_fit_check_context.py:197-207,247-256` | a stored startup grid no longer enters the context; use creep for the stored-grid cases |
| 9 | `test_hebraud_lequeux.py:371-380`, `test_grid_and_modulus_consistency.py:103`, `test_saos_kwarg_consistency.py:15`, `test_hl_creep_stress_control.py:126` | none: they call `_get_grid_params`, which stays |
| 10 | `test_kernels_diffrax_protocols.py`, `test_schematic.py` | cases for the removed LAOS solver |
| 12 | `test_isotropic.py:205,263,277,288,334,401` | see Task 12 Step 5 |

## Review Focus

The spec implies these inputs but its acceptance checks do not exercise them. Each has a test in the task named.

1. HL: a fit whose trial points move far from the starting `alpha` and `tau` must stay finite and end on a resolved grid (Task 9).
2. ITT-MCT creep: a stress just above yield flows very slowly; the solver must reach the last time or raise, not return a flat tail (Task 12).
3. MIKH: the first sample has `dt = 0`, where `mu_p/dt` is infinite; values and gradients must stay finite (Task 6).
4. ITT-MCT isotropic: the user edits their own S(k) array in place; the next prediction must not use the stale copy, or the stored data must be a copy (Task 11).
5. VLB: a LAOS result dictionary built by hand has no frequency; extraction must raise an error that says how to supply it (Task 2).

---

### Task 1: `vlb_dissipation` (spec item 6)

**Files:**
- Modify: `rheojax/models/vlb/_kernels.py:261-289`
- Test: `tests/models/vlb/test_vlb.py`
- Docs: `docs/source/models/vlb/vlb.rst`, `vlb_advanced.rst`

**Interfaces:**
- Produces: `vlb_dissipation(mu_xx, mu_yy, mu_zz, mu_xy, G0, k_d)`. No caller exists, so the argument order may change.

- [ ] **Step 1: Write the failing tests**

```python
def test_dissipation_is_zero_at_equilibrium_and_matches_steady_shear():
    G0, k_d, rate = 1000.0, 2.0, 3.0
    assert float(vlb_dissipation(1.0, 1.0, 1.0, 0.0, G0, k_d)) == pytest.approx(0.0, abs=1e-12)
    wi = rate / k_d
    d = vlb_dissipation(1 + 2 * wi**2, 1.0, 1.0, wi, G0, k_d)
    assert float(d) == pytest.approx(G0 * rate**2 / k_d, rel=1e-12)


def test_dissipation_is_non_negative_for_positive_definite_mu():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b, c = np.exp(rng.normal(size=3))
        off = rng.uniform(-0.99, 0.99) * np.sqrt(a * b)
        assert float(vlb_dissipation(a, b, c, off, 1.0, 1.0)) >= -1e-12
```

- [ ] **Step 2: Run** `uv run pytest tests/models/vlb/test_vlb.py -k dissipation -v`. Expected: FAIL (unexpected argument).
- [ ] **Step 3: Implement** `D = (G0*k_d/2)*(tr(mu) + tr(mu^-1) - 6)`, with `tr(mu^-1) = (mu_xx + mu_yy)/(mu_xx*mu_yy - mu_xy**2) + 1/mu_zz`.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Close the task.** Pattern: `dissipation`. Tests: `tests/models/vlb`. Subject: `fix(vlb): correct the dissipation function`.

---

### Task 2: LAOS harmonics period (spec item 5)

**Files:**
- Modify: `rheojax/models/vlb/local.py:700-781,852-908`, `rheojax/models/vlb/variant.py:1210-1256,1336-1400`
- Test: `tests/models/vlb/test_vlb.py`, `tests/models/vlb/test_vlb_variant.py`
- Docs: `docs/source/models/vlb/vlb_protocols.rst`, `vlb_variant.rst`

**Interfaces:**
- Produces: both `simulate_laos` result dictionaries gain the key `omega` (float). Both `extract_laos_harmonics` methods keep their signatures and return keys.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("omega", [0.1, 1.0, 7.3])
@pytest.mark.parametrize("endpoint", [True, False])
def test_laos_harmonics_follow_omega(omega, endpoint):
    model, gamma_0 = VLBLocal(), 0.1
    cycles = max(20, int(np.ceil(25 * omega / (2 * np.pi))))  # transient below 1e-6
    t = np.linspace(0, cycles * 2 * np.pi / omega, cycles * 256 + int(endpoint), endpoint=endpoint)
    h = model.extract_laos_harmonics(model.simulate_laos(t, gamma_0, omega))["sigma_harmonics"]
    gp, gpp = model.predict_saos(np.array([omega]))
    assert h[2] / h[0] < 1e-6  # entries are harmonics 1, 2, 3, ...
    assert h[0] == pytest.approx(np.hypot(gp[0], gpp[0]) * gamma_0, rel=5e-3)


def test_laos_harmonics_without_a_frequency_raise():
    t = np.linspace(0, 10, 512)
    zeros = np.zeros_like(t)
    model = VLBLocal()
    model.simulate_laos(t, 0.1, 7.3)  # must not lend its frequency
    result = {"time": t, "strain": zeros, "stress": zeros, "N1": zeros, "gamma_dot": zeros}
    with pytest.raises(ValueError, match="omega"):
        model.extract_laos_harmonics(result)
```

  Test the extraction alone as well: a hand-built dictionary with `omega = 7.3`, 200 samples per 2.7 s and `stress = 3*sin(wt) + 0.5*cos(3wt)` returns 3 and 0.5 within 1e-9. Add the same tests for `VLBVariant(breakage="constant", stress_type="linear")`, reading `I3_I1` and the first entry of `harmonics`.

- [ ] **Step 2: Run** `uv run pytest tests/models/vlb -k laos_harmonics -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Take `omega` only from the result dictionary, which must hold a finite positive value; otherwise raise `ValueError` naming the key `omega`. Do not fall back to `self._omega_laos`: it belongs to the last simulation, not to the record passed in. With `result=None`, `VLBVariant` uses the result of its own simulation, which has the key. Do not read `t[1]` before the rank check (test a one-sample record). Analyse a window ending at the last sample: two cycles for `VLBLocal`, one for `VLBVariant`, as today. A longer window would include the start-up transient. Obtain amplitudes from a least-squares fit of `sin(n*omega*t)` and `cos(n*omega*t)`, so a grid that does not divide the period leaves no leakage. Include a constant term and every order up to `2*n_harmonics - 1`, and keep today's output layout. `VLBLocal` returns consecutive orders 1 to `n_harmonics` for stress and `N1`, so it fits up to `n_harmonics` only. `VLBVariant` returns odd orders, so that `I3_I1` stays the third over the first. The synthetic test adds `0.2*sin(2wt)` to the stress and uses `N1 = 1 + 0.7*cos(2wt)`: Local gives 3, 0.2, 0.5 and an `N1` order 2 of 0.7; Variant gives `I3_I1 = 0.5/3`. Raise `ValueError` when times are not strictly increasing (test one duplicate in a long record) or when the least-squares matrix, with sine and cosine columns scaled by `sqrt(2)`, has a condition number above 10 (test phases 0, 0.05, 0.1 and `2*pi`: 4000; even samples give 1), which covers records that are too short, repeated times and aliased orders; test a four-sample record. Require a whole cycle as well: the span must reach one period (relative tolerance 1e-6), or the span plus one spacing when all spacings agree within 1e-6, so that uniform records without the closing sample pass. Test that ten gaps alternating between 0.08 and 0.102 periods raise. Eleven phases in a quarter period have full rank for five harmonics; test that they raise. Existing tests use 100 points per cycle and stay valid. When less than the window length is available but at least one cycle is, use what there is, as today.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Close the task.** Pattern: `extract_laos_harmonics|period of 1|omega = 1`. Tests: `tests/models/vlb`. Subject: `fix(vlb): use the true period in laos harmonics`.

---

### Task 3: VLBNonlocal FENE relaxation (spec item 4)

**Files:**
- Modify: `rheojax/models/vlb/nonlocal_model.py:306-309,587-590`, `rheojax/models/vlb/_kernels.py:1387-1450`
- Test: `tests/models/vlb/test_vlb_nonlocal.py`
- Docs: `docs/source/models/vlb/vlb_nonlocal.rst`

**Interfaces:**
- Consumes: `vlb_fene_factor(mu_xx, mu_yy, mu_zz, L_max)` in `_kernels.py`.
- Produces: `vlb_local_rhs(mu_xx, mu_yy, mu_zz, mu_xy, gamma_dot, k_d, f)` in `_kernels.py`, returning the four local derivatives without diffusion. All three right-hand sides call it, with `f = 1` for `linear`.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("breakage", ["constant", "bell"])
def test_uniform_fene_nonlocal_equals_variant(breakage):
    nl = VLBNonlocal(breakage=breakage, stress_type="fene", n_points=21)
    local = VLBVariant(breakage=breakage, stress_type="fene")
    for name in local.parameters.keys():
        nl.parameters.set_value(name, local.parameters.get_value(name))
    for m in (nl, local):
        m.parameters.set_value("L_max", 3.0)
        m.parameters.set_value("eta_s", 20.0)  # above the 0.01*G0/k_d_0 = 10 floor
    rate = 5.0
    out = nl.simulate_steady_shear(rate, t_end=30.0, dt=0.1, perturbation=0.0)
    expected = local.predict(np.array([rate]), test_mode="flow_curve")[0]
    assert np.asarray(out["stress"])[-1] == pytest.approx(expected, rel=1e-2)
```

- [ ] **Step 2: Run** `uv run pytest tests/models/vlb/test_vlb_nonlocal.py -k uniform_fene -v`. Expected: FAIL (nonlocal stress too high).
- [ ] **Step 3: Implement** the shared right-hand side with relaxation `k_d*(1 - f*mu_ii)` and `-k_d*f*mu_xy`. Lines 476 and 676 are the `linear` branches of code that already has a FENE branch; confirm that and leave them.
- [ ] **Step 4: Add** a creep test: with the same parameters, `simulate_creep` at the stress found above reaches an average rate of 5.0 within 2%. Run both. Expected: PASS.
- [ ] **Step 5: Close the task.** Mention the `eta_s` floor in the docs. Pattern: `FENE`. Tests: `tests/models/vlb`. Subject: `fix(vlb): apply fene relaxation in nonlocal model`.

---

### Task 4: VLBVariant FENE extension (spec item 3)

**Files:**
- Modify: `rheojax/models/vlb/variant.py:1258-1334`
- Test: `tests/models/vlb/test_vlb_variant.py`
- Docs: `docs/source/models/vlb/vlb_variant.rst`, `examples/vlb/09_vlb_fene_extensional.ipynb` (text cells only)

**Interfaces:**
- Produces: `predict_uniaxial_extension(eps_dot)` with an unchanged signature.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("breakage", ["constant", "bell"])
def test_fene_extension_is_finite_increasing_and_newtonian(breakage):
    m = VLBVariant(breakage=breakage, stress_type="fene")
    rate = np.logspace(-3, 3, 61)  # k_d_0 = 1
    s = np.asarray(m.predict_uniaxial_extension(rate))
    assert np.all(np.isfinite(s)) and np.all(np.diff(s) > 0)
    G0 = m.parameters.get_value("G0")
    assert s[0] == pytest.approx(3 * G0 * rate[0], rel=1e-2)


def test_fene_extension_tends_to_gaussian_for_large_l_max():
    fene = VLBVariant(breakage="constant", stress_type="fene")
    fene.parameters.set_value("L_max", 1e3)
    linear = VLBVariant(breakage="constant", stress_type="linear")
    rate = np.array([1e-3, 1e-2, 0.1])
    np.testing.assert_allclose(
        fene.predict_uniaxial_extension(rate), linear.predict_uniaxial_extension(rate), rtol=1e-3
    )
```

  Test compression too: at rates -1e-3, -1, -10 and -1e3 the stress is finite and negative, both conformation components are positive and the trace is below `L_max**2 + 3`; at -1e-3 the stress is `3*G0*rate/k_d_0` within 1%. Test `L_max = 1000` at rates 1e-3 to 1e3 of both signs with `constant` breakage and with Bell at `nu` of 0 and 20: every value is finite, and `constant` equals Bell at `nu = 0` within 1e-10. Return `f` with the conformation and use it in the stress: `variant.py:1325` recomputes it from the rounded trace, which loses 1e-7 when `delta` is 5e-4. Pin the public steady stress at `L_max = 1000`, `k_d_0 = 1e-6`, `nu = 0`, `G0 = 1` and rate 1000 to 2000005998999999.0 (`rtol=1e-9`). In extension take `mu_11` from the trace, `tr - 2*mu_22`: `1/(f - 2*w)` is 40% off here. Repeat with `k_d_0` at 1e-6 and 1e6, the parameter bounds; a prototype over these corners kept the scaled residual below 2e-10 and both components positive. Record the 60-digit stress for `constant` at rate 1e3 as a reference (`rtol=1e-10`). A prototype was finite and monotone in both directions for `L_max` from 1.5 to 1000 and `nu` from 0 to 20, with relative residuals below 3e-8.

  Also pin the `linear` output: record `predict_uniaxial_extension(np.logspace(-3, -0.5, 6))` on `dfd0297a` and assert equality at `rtol=1e-10`.

- [ ] **Step 2: Run** `uv run pytest tests/models/vlb/test_vlb_variant.py -k extension -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** For FENE, solve the steady state in one unknown. Use the distance below the ceiling, `delta = L_max**2 + 3 - tr(mu)`, as the unknown, so that `f = L_max**2/delta` stays exact when the root sits 5e-4 below a trace of 1e6. Bracket it in `(0, L_max^2 + 3)` and use a fixed-count bisection (200 steps, `vmap` over rates) on the residual `tr(mu) - (mu_11 + 2*mu_22)`, with `f` and `k_d` evaluated from the trial trace. Work with `w = rate/k_d`, computed as `(rate/k_d_0)*exp(-nu*(stretch - 1))`, so that `mu_11 = 1/(f - 2*w)` and `mu_22 = 1/(f + w)`: at the legal bounds `nu = 20`, `L_max = 1000`, `k_d` itself overflows at the first midpoint. Move the upper end of the `delta` bracket to the trial when either denominator is not positive, because `f` falls as `delta` grows: `f <= 2*w` for extension, `f <= -w` for compression. Signed rates are accepted today and must keep working. At `L_max = 1000`, `rate/k_d_0 = 1000` the root lies 2.5e-7 above the pole, so do not take the large component from its denominator: use the small one, and get the other from the trace. In extension `mu_22 = 1/(f + w)`, `mu_11 = tr - 2*mu_22`; in compression `mu_11 = 1/(f - 2*w)`, `mu_22 = (tr - mu_11)/2`. This matched 60-digit arithmetic within 4e-13. Check that both components are positive, the trace is below `L_max**2 + 3` and the scaled residual (`abs(f - 2*w - 1/mu_11)/f` or `abs(f + w - 1/mu_22)/f`) is below 1e-9, otherwise log a warning and return NaN.
- [ ] **Step 4: Add** a test that compares one rate per breakage type with a diffrax integration of the same two equations to steady state, `rtol=1e-4`. Run the Step 2 command. Expected: PASS.
- [ ] **Step 5: Close the task.** Pattern: `uniaxial|extension`. Tests: `tests/models/vlb`. Subject: `fix(vlb): use fene relaxation in extension`.

---

### Task 5: DMT `eta_inf` in the transients (spec item 1)

**Files:**
- Modify: `rheojax/models/dmt/local.py`: `_maxwell_exact_step` (92) and its callers (578, 759, 826, 1861, 1932, 2057); creep in `_simulate_creep_maxwell` (1004), `_fit_creep` (1123-1165), `_model_function_creep` (1940)
- Test: `tests/models/dmt/test_dmt.py`
- Docs: `docs/source/models/dmt/dmt.rst`

**Interfaces:**
- Produces: `_maxwell_exact_step(sigma_m, gamma_dot, G, eta_m, dt)`, where `eta_m = eta - eta_inf` and `theta_1 = eta_m/G`; callers add `eta_inf` times the instantaneous rate at the returned sample. In LAOS the Maxwell step uses the interval-average rate, so `_laos_scan` carries both: the average for the step and `gamma_0*omega*cos(omega*t)` for the solvent stress, `t = 0` included.
- Produces: `_solve_elastic_creep(t, sigma_0, lam_init, params, closure) -> (gamma, rate, lam, ok)`, used by all three creep paths.

- [ ] **Step 1: Write the failing tests**, for `closure` in `("exponential", "herschel_bulkley")` where the closure allows it

```python
@pytest.fixture
def solvent_dmt():
    m = DMTLocal(closure="exponential", include_elasticity=True)
    for name, value in dict(eta_0=1e3, eta_inf=10.0, G0=100.0, t_eq=100.0).items():
        m.parameters.set_value(name, value)
    return m


def test_small_amplitude_laos_equals_saos(solvent_dmt):
    g0, omega = 1e-4, 5.0
    out = solvent_dmt.simulate_laos(g0, omega, n_cycles=40, points_per_cycle=512)
    t, s = np.asarray(out["t"])[-512:], np.asarray(out["stress"])[-512:]
    basis = np.column_stack([np.sin(omega * t), np.cos(omega * t)])
    fitted = np.linalg.lstsq(basis, s, rcond=None)[0] / g0
    gp, gpp = solvent_dmt.predict_saos(np.array([omega]))
    np.testing.assert_allclose(fitted, [gp[0], gpp[0]], rtol=1e-2)


def test_startup_reaches_flow_curve_and_starts_at_solvent_stress(solvent_dmt):
    t, s, _ = solvent_dmt.simulate_startup(1.0, t_end=2000.0, dt=0.01)
    fc = solvent_dmt.predict(np.array([1.0]), test_mode="flow_curve")[0]
    assert s[-1] == pytest.approx(fc, rel=1e-3)
    assert s[0] == pytest.approx(10.0, rel=0.15)


def test_creep_elastic_window(solvent_dmt):
    solvent_dmt.parameters.set_value("eta_inf", 1e-3)
    t, gamma, _, lam = solvent_dmt.simulate_creep(1.0, t_end=0.1, dt=1e-4)
    eta = 1e-3 * (1e3 / 1e-3) ** lam[-1]
    assert (gamma[-1] - t[-1] / eta) * 100.0 == pytest.approx(1.0, rel=5e-3)
```

  Read the actual LAOS dictionary keys first. The window test follows a prototype: at `eta_inf/G << t << eta/G`, `J*G` minus the viscous part was 0.99999 for `eta_inf = 1e-3`; without the subtraction it is 1.011. Also add: for the Herschel-Bulkley closure, steady startup equals the flow curve within 0.1% at rates of 1e-5 and above, and at 1e-7 it is lower by the factor `1 - exp(-0.1)` in the yield term, because the transients regularize the yield stress (`m_reg = 1e6`) and the flow curve does not; both laws stay as they are; on an irregular LAOS grid that starts at 0, the stress at `eta_inf = 10` minus the stored `sigma_m` equals `10*gamma_0*omega*cos(omega*t)` at every point (`rtol=1e-10`); creep at long time gives a rate of `sigma_0/eta(lam_ss)` within 1%; with `c = 1.5` and `eta_inf = 1e-3` (its lower bound), `lam` after 1 s at 1 Pa agrees within 1e-4 between 100 and 10000 steps, and `1 - lam` grows as `eta_inf` falls from 1 to 1e-3; the same convergence at `eta_inf = 1e-4`, calling `_solve_elastic_creep` directly because the parameter bound excludes it; `eta_inf = eta_0` (so `eta_m = 0`) gives finite startup values and a finite `jax.grad` of a `model_function` sum.

- [ ] **Step 2: Run** `uv run pytest tests/models/dmt/test_dmt.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** In the exact Maxwell updates of startup, relaxation and LAOS, keep the amplitude `eta_m*rate` as it is and use the decay factor `jnp.where(eta_m > 0, jnp.exp(-G*dt/safe_eta_m), 0)`, with `safe_eta_m = 1` in the unused branch: a branch without viscosity holds no stress, however small `G` is. A step with `dt = 0` returns its input, so the first sample of a relaxation record at `t = 0` is `sigma_init`; test it. Test relaxation at `eta_0 = eta_inf = 100`, `lam_init = 0`, `m_G = 2`, `G0 = 1`, `t_eq = 1e4` and a nonzero `sigma_init`: the stress is 0 after the first step. A floored amplitude gives a zero derivative at `eta_0 = eta_inf`. Test there, with `lam = 1` held fixed: the startup stress has derivative `gamma_dot` in `eta_0`, forward and reverse (`rtol=1e-6`). Creep with elasticity becomes one ODE for both closures, solved from load at `min(t[0], 0)`, the origin `_step_sizes` documents, with `diffrax.Kvaerno5`, `PIDController(rtol=1e-6, atol=1e-9)`, `max_steps=4000`, `throw=False` and `saveat` at the requested times:

```python
rate = (sigma_0 - sigma_m) / eta_inf          # total strain rate, signed
d_sigma_m = G * rate - G * sigma_m / eta_m     # eta_m at |rate| and lam
d_lam = (1 - lam) / t_eq - a * lam * abs_rate**c / t_eq
d_gamma = rate
```

  Scale `sigma_m` by `max(|sigma_0|, 1e-3)` and `gamma` by that over `G0`. Use `sqrt(rate**2 + 1e-24)` for `abs_rate` and clip `lam` to `[1e-12, 1]` in the coefficients, so that zero and negative loads work with finite derivatives. Divide by `eta_m + 1e-9*eta_inf`, not by a floored `eta_m`: at the legal corner `eta_0 = eta_inf` the Maxwell branch then vanishes and the strain is that of a dashpot. Test that corner and `eta_0 = eta_inf*(1 + 1e-5)` at 100 Pa s, `G0 = 100`, `t_eq = a = c = 1`, 10 and -10 Pa: strain 0.5 and -0.5 at 5 s (`rtol=1e-4`), and equal derivatives in `eta_0` at both points (`rtol=1e-3`), which a floor sets to 0 at the corner. Pass `adjoint=diffrax.DirectAdjoint()`: the NLSQ creep fit needs forward mode and NUTS reverse mode, and the default adjoint rejects forward mode. When the solver does not succeed, `model_function` returns NaN, while `predict` and `simulate_creep` raise `RuntimeError`. A creep fit solves once at the initial values and once at the result, outside the penalty of the wrapper, and raises if either fails. It writes `_sigma_applied` and `_creep_lam_init` (`local.py:1109-1111`) only after that check, together with the parameters. Solve the result from the candidate values before `local.py:1231` assigns them, so a failure leaves the model at its previous parameters; test an optimizer stub that returns a failing point in a refit with another load and `lam_init`: the default creep prediction is as before. Test with `max_steps` patched to 5: both simulations and the fit raise; over 300 random sets across the bounds 7 ran out of steps. `simulate_creep` keeps its return values on success, and the viscous variant without elasticity keeps its present path.

  Tests, all of which pass in the prototype: strain and `lam` are the same on 10, 100 and 1000 points (`rtol=1e-6`), with `lam = 0.00101` at 1 s for `eta_0 = 1e3`, `eta_inf = 0.1`, `G0 = 100`, `t_eq = a = 1`, `c = 1.5`, 10 Pa; for the Herschel-Bulkley closure with frozen structure, `tau_y0 = 10`, `K0 = n_flow = 1`, `G0 = 100` and `eta_inf = 1`, the strain at 10 s is 0.06620, 0.27648, 2.7381 and 50.144 for 5, 9.8, 10.5 and 20 Pa (`rtol=1e-3`), and the final rate at 9.8 Pa with `eta_inf = 1e-3` is 3.912e-6 1/s; `-sigma_0` flips the strain and keeps `lam`; zero load gives zero strain; times `[-0.1, 0, 0.1]` give the same strain as `[0, 0.1, 0.2]`, and `[0]` and `[-0.1]` give the initial state, through `predict` and `model_function`; `jacfwd` and `grad` are finite and agree for `sigma_0` in {0, 10, -10} and `c` in {0.5, 1, 1.5} in both closures; a record whose only time is 0.3 retardation times returns the Jeffreys strain within 1%. `sigma_init` in relaxation is `sigma_m(0+)`, so relaxation adds no solvent term.

- [ ] **Step 4: Update the pinned tests.** In `test_t0_stable_update.py`, line 39 expects zero stress at `t = 0`: it is now `eta_inf*gamma_dot`. The LAOS reference (89-107) gains `eta_inf*omega` in `gpp_ref`, equal to `predict_saos`, and its docstring loses the note on a different constitutive form; tolerances stay. `test_creep_maxwell_initial_elastic_jump` and `test_creep_viscous_vs_maxwell_initial_strain` (403-461) assert an instant jump. Replace the first with two checks. On a grid of 200 points up to `5*t_r`, where `t_r = 1/(G/eta_inf + G/eta_m)` is the retardation time, the strain follows the constant-coefficient Jeffreys solution `rate_ss*t + (sigma_0/eta_inf - rate_ss)*t_r*(1 - exp(-t/t_r))` within 1%, with `a` at its lower bound and `t_eq` at its upper bound, so that structure barely moves. At `10*t_r` the strain minus `rate_ss*t` equals `(sigma_0/G0)*(eta_m/(eta_m + eta_inf))**2` within 1%, which tends to `sigma_0/G0` for small `eta_inf` (test that limit at `eta_m = 1e4*eta_inf`). In the second, compare the Maxwell and viscous strains at `10*t_r` instead of at the first point. Run `uv run pytest tests/models/dmt`. Expected: PASS.
- [ ] **Step 5: Compare paths.** Add a test that `predict`, `simulate_*` and `model_function` agree within 1e-8 for startup, creep and LAOS on one grid. The startup, relaxation and creep branches of `model_function` (`local.py:1834`, 1903, 1943) read only the stored `lam_init`, while the predictions prefer the one in the call: use one resolver everywhere, and test each protocol with a call value that differs from the fitted one. Run. Expected: PASS.
- [ ] **Step 6: Close the task.** State the `c > 1` consequence in the docs. Pattern: `eta_inf|elastic jump|instantaneous`. Tests: `tests/models/dmt`. Subject: `fix(dmt): carry eta_inf through transients`. Changelog: startup, LAOS and creep values change.

---

### Task 6: MIKH and MLIKH `mu_p` (spec item 2)

**Files:**
- Modify: `rheojax/models/ikh/_kernels.py:786,832,984,1071,1170,1231,1303`, `mikh.py:54,225-287`, `ml_ikh.py:404` (flow-curve fit) and `ml_ikh.py:946` (return-map fit, which filters `mu_p` out)
- Test: `tests/models/ikh/test_ikh.py`, `test_ml_ikh.py`, `test_oscillation_domain.py`
- Docs: `docs/source/models/ikh/mikh.rst`, `ml_ikh.rst`

**Interfaces:**
- Produces: `_af_return_map(sigma_trial, alpha_n, sigma_y, G, C, gamma_dyn, m, visc=0.0)`, where `visc = mu_p/dt`. The quadratic becomes `(G + visc)*g*dp**2 + (G + visc + C - g*a - g*F)*dp - F = 0`, with `a = sign_xi*alpha_n` as today; the stress update stays `sigma_trial - G*dp`.
- Produces: `_NOT_IN_RETURN_MAPPING = ("eta",)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("mu_p", [1e-3, 20.0])
def test_mu_p_is_one_law_in_all_protocols(mu_p):
    m = MIKH()
    m.parameters.set_value("eta", 1e12)
    m.parameters.set_value("mu_p", mu_p)
    t = np.linspace(0, 20, 20001)[1:]
    ode = np.asarray(m.predict_startup(t, gamma_dot=1.0))
    mapped = np.asarray(m.predict(t, test_mode="startup", gamma_dot=1.0))
    fc = float(m.predict(np.array([1.0]), test_mode="flow_curve")[0])
    assert mapped[-1] == pytest.approx(fc, rel=5e-3)
    assert ode[-1] == pytest.approx(fc, rel=5e-3)
    np.testing.assert_allclose(mapped[10:], ode[10:], rtol=1e-2)


def test_first_sample_with_zero_dt_is_finite():
    m = MIKH()
    m.parameters.set_value("mu_p", 20.0)
    t = jnp.linspace(0.0, 1.0, 50)
    names = list(m.parameters.keys())
    p0 = jnp.array([m.parameters.get_value(k) for k in names])
    f = lambda p: jnp.sum(m.model_function(t, p, test_mode="startup", gamma_dot=1.0))
    assert jnp.isfinite(f(p0)) and jnp.all(jnp.isfinite(jax.grad(f)(p0)))
```

  A prototype gave 563.4333 Pa for the ODE, the mapping and the flow curve at `mu_p = 20`, with curves within 0.17%. Add: a one-mode `MLIKH` in each `yield_mode` equals `MIKH` at `eta = 1e12` in the flow curve and startup (`rtol=1e-3`; match the parameters that both have, including `m = 1`); the default flow curve minus the `dfd0297a` values equals `mu_p*rate` (`atol=1e-9`); a flow-curve fit leaves `mu_p` unchanged and logs a message containing `mu_p`; with the other parameters fixed, startup and LAOS fits recover `mu_p = 20` within 5%, for `MIKH` and for `MLIKH` in both yield modes. Test `_af_return_map` directly with `visc > 0`, `alpha_n` of both signs, `gamma_dyn` in {0.5, 5} and `m` in {1, 2}, loading and reversed: the consistency residual `abs(sigma_next - alpha_next) - sigma_y - visc*dp` is below 1e-9 times `sigma_y`.

- [ ] **Step 2: Run** `uv run pytest tests/models/ikh -k "mu_p or zero_dt" -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use `visc = mu_p/jnp.maximum(dt, 1e-12)`. The first sample has `d_gamma = 0`, so it is elastic, but guard the inactive branch so that its gradient is finite. Per-mode MLIKH passes `mu_p` into every mode, so its flow curve gains `n_modes*mu_p*|rate|`; the weighted-sum form applies it once. Pass `mu_p` through both adapters, `_predict_per_mode` and `_predict_weighted_sum` (`ml_ikh.py:367-399`), which build the kernel arguments and drop it today; test in each mode that `predict` and `model_function` for startup change with `mu_p`. Remove the `mu_p` filter from the MLIKH return-map fit, which startup, LAOS and time-domain oscillation share. Hold `mu_p` during a flow-curve fit through `_nlsq_subset`, unless the user has already fixed it.
- [ ] **Step 4: Update the pinned test.** `test_time_domain_fit_leaves_eta_mu_p_untouched` becomes `..._leaves_eta_untouched`: the time-domain path uses the return mapping, so `mu_p` is now estimated. Add its reason to the docstring. Run `uv run pytest tests/models/ikh tests/models/fikh`. Expected: PASS.
- [ ] **Step 5: Close the task.** Correct the docstrings that call the difference intentional; state that `eta` still differs, and that Bayesian flow-curve fits determine only the sum, with `model.parameters.fix("mu_p")` as the remedy. For per-mode MLIKH the sum is `n_modes*mu_p + eta_inf`. Pattern: `mu_p`. Tests: `tests/models/ikh`. Subject: `fix(ikh): apply mu_p in every protocol`.

---

### Task 7: SPP metrics (spec item 7)

**Files:**
- Modify: `rheojax/utils/spp_kernels.py:75-230`, `rheojax/transforms/spp_decomposer.py:519-610`, `rheojax/cli/spp.py:188,324-343,526`, `rheojax/visualization/transform_plotter.py:686`, `rheojax/models/spp/spp_yield_stress.py:261-338`, `rheojax/pipeline/workflows.py:1245-1325`
- Check, change only if needed: `rheojax/gui/services/transform_service.py:907`, `rheojax/gui/dialogs/bayesian_options.py:285`
- Test: `tests/utils/test_spp_kernels.py`, `tests/transforms/test_spp_decomposer.py`, `tests/cli/test_spp.py`, `tests/models/spp/test_spp_yield_stress.py`, `tests/pipeline/test_spp_pipeline_defaults.py`
- Docs: the pages in the spec table; notebooks `examples/advanced/10-spp-laos-tutorial.ipynb`, `examples/bayesian/08-spp-laos.ipynb`, `examples/bayesian/09-spp-rheojax-workflow.ipynb`, `examples/transforms/12-spp-decomposition.ipynb`

**Interfaces:**
- Produces: `static_yield_stress(stress, strain, strain_amplitude, tolerance=0.02)` returns the peak averaged over half cycles; `dynamic_yield_stress` keeps its signature, and counts each reversal once; new `cage_modulus(stress, strain, strain_rate) -> float`, NaN when the slope is undefined. Both kernels take the arrays as given: they split at sign changes of the strain increment (`cage_modulus`: of the rate), use only segments with a reversal at both ends, and use the whole array when there is no such segment, which includes a record with one reversal (test rates `[1, 1, -1, -1]`). The decomposer does the fitting and passes one period that starts and ends at the same reversal, both samples included.
- Produces: decomposer results `G_cage` (float), `G_apparent` (array, the old `G_cage`), `sigma_sy`, `sigma_dy`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("gp, gpp", [(100.0, 40.0), (40.0, 100.0)])
def test_linear_response_limits(gp, gpp):
    omega, g0 = 2.0, 0.1
    t = np.linspace(0, 4 * 2 * np.pi / omega, 4 * 512, endpoint=False)
    strain = g0 * np.sin(omega * t)
    stress = g0 * (gp * np.sin(omega * t) + gpp * np.cos(omega * t))
    r = decompose(t, strain, stress, omega, g0)
    assert r["sigma_sy"] == pytest.approx(np.hypot(gp, gpp) * g0, rel=5e-3)
    assert r["sigma_dy"] == pytest.approx(gp * g0, rel=5e-3)
    assert r["G_cage"] == pytest.approx((gp**2 + gpp**2) / gp, rel=5e-3)
    assert np.shape(r["G_apparent"]) == np.shape(stress)


def test_peak_is_not_biased_by_noise():
    clean = linear_result(gp=100.0, gpp=40.0)["sigma_sy"]
    noisy = [linear_result(gp=100.0, gpp=40.0, noise=0.01, seed=k)["sigma_sy"] for k in range(20)]
    assert abs(np.mean(noisy) / clean - 1) < 1e-2


def test_viscous_response_has_nan_cage_modulus(caplog):
    r = linear_result(gp=0.0, gpp=50.0)
    assert np.isnan(r["G_cage"]) and "G_cage" in caplog.text
```

  `decompose` is a local helper that builds the `RheoData` input the way existing tests in that file do and returns the results dictionary. `linear_result(gp, gpp, noise=0.0, seed=0)` builds the signal of the first test, adds Gaussian noise of `noise` times the peak stress, and calls `decompose`. Add an asymmetric waveform: the linear signal plus `0.2*g0*gp*cos(2*omega*t)`. Compute the two half-cycle peaks and slopes on a dense grid in the test, assert that the peaks differ by more than 5% (use `gp = 40`, `gpp = 100`, which gives 10%; 100 and 40 give under 4%), and require their averages within 0.5%. Add `stress = 2 + cos(omega*t)` with `strain = sin(omega*t)`: `sigma_sy = 2.5` for one endpoint-exclusive period started at phases 0, 1, `pi/2` and 4. Add `sin(omega*t) + 0.2*sin(41*omega*t)` at 512 points per cycle: peak 1.2. Add a measured strain `sin(omega*t + pi/2)` with stress `2*strain`: `sigma_sy` and `G_cage` are both 2. With 1% noise, the mean `G_cage` over 20 seeds stays within 2%. Add a stress offset: `stress = 2 + sin(omega*t)` with `strain = sin(omega*t)` gives `sigma_sy = 3`, because the peak lies on a reversal and so in both half cycles. Run each limit in both the Fourier and the numerical (`use_numerical_method=True`) paths.

- [ ] **Step 2: Run** `uv run pytest tests/transforms/test_spp_decomposer.py -k "linear_response or biased or viscous_response" -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `harmonic_reconstruction` keeps odd harmonics only and drops the mean, so it cannot show an asymmetric response. For these three metrics, fit the stress by least squares to a constant plus all orders, odd and even, up to the highest one that reconstruction keeps (77 at the default setting), below Nyquist, and with at most one unknown per two samples, but never without the constant and the fundamental: the code accepts four samples, which determine these three (test `sin(t) + 0.3*cos(t)` on four points). The harmonics are those of the accumulated phase, the cumulative trapezoid of `omega` over time, because the numerical path accepts one `omega` per sample; for constant `omega` nothing changes: one fit over all selected cycles. When `omega` varies by more than 1e-6 of its mean, the response can differ from cycle to cycle, so fit each complete phase cycle on its own and average the half-cycle metrics over all of them; samples after the last complete cycle are left out. A cycle is complete when the full record reaches its end (tolerance 1e-9 cycles). The last one also counts without its closing sample when the times are uniform, `omega` is constant within it (both within 1e-6), and one more phase increment would reach the end (tolerance 1e-6). A frequency ramp that stops at 1.97 cycles therefore has one complete cycle; test it. Test both conventions, and a record of 3.5 cycles, which uses three. Samples must also resolve the fit, not only reach full rank. With sine and cosine columns scaled by `sqrt(2)`, lower the highest order until the condition number of the design matrix is at most 10, and raise `ValueError` naming the cycle when the constant and the fundamental alone exceed it. Even samples give 1, a half cycle 4.2, and a cluster 0.1 rad wide 5000. A frequency that changes within a cycle also breaks the fit: a viscous stress `omega*cos(phase)` then has a false mean. When `omega` varies by more than 1% within any fitted cycle, `sigma_dy` and `G_cage` are NaN with a warning that names the variation; below that the false yield stress is under 0.1% of the peak. Test a viscous ramp of 10% per cycle (NaN and warning) and of 0.1% (`sigma_dy` below 1e-3 of the peak). Test samples at phases 0 and `pi` only, and a cluster of 20 samples within 0.1 rad. Test strain `sin(phase)` and stress `sin(phase) + omega*cos(phase)`: one cycle at 1 rad/s and three at 3 rad/s give `G_cage = 8` within 1% on 2000 samples (a pooled fit gives 5.0). Accumulate the phase over the full record, before the cycle selection at `spp_decomposer.py:407-415`, starting from `omega[0]*t[0]`: for constant `omega` it is then `omega*t`, and the nominal strain `gamma_0*sin(phase)` used when none was measured keeps its present origin (test an elastic record without strain that starts at `t = pi/(2*omega)`: `G_cage` is its modulus). Number cycles from the first sample by phase, `floor((phase - phase[0])/(2*pi) + 1e-9)`, and decide which are complete on the full record too. `_get_cycle_mask` builds its mask from these numbers, not from a fixed period (for one cycle at 1 rad/s followed by cycles at 3 rad/s, today's mask for cycle 1 holds three; test that it holds one); then mask `omega`, the phase and the cycle numbers with the other arrays and pass the numbers to the per-cycle fits. Test an array `omega` with `start_cycle=1`, `end_cycle=2` on a grid with no sample at either boundary (selected phases 1.09 to 1.99 periods): the cycle is used. Keep the highest order below `pi` over the largest phase step. Test two blocks of 2*pi seconds at 1 and 3 rad/s with 512 samples: peak 1 and slope 1 within 1%, where a fit in the mean frequency finds nothing. The limit on unknowns is there so that a residual remains to measure noise (order 38 for 155 samples; test that record with 1% noise: over 20 seeds the mean peak is within 1% and the mean slope within 5%); the reported odd-harmonic outputs do not change. So many orders make the slope noisy, so set to zero every order above 1 whose amplitude is below `4*s*sqrt(2/N)`, with `s` the standard deviation of the fit residual and `N` the number of samples. In a prototype with 1% noise and one cycle this cut the scatter of the slope from 19% to 1%, and kept a 41st harmonic of 0.2. Fit the strain and, when given, the strain rate in the same way (`spp_decomposer.py:380-395`); without them use the nominal drive, and without a rate use the derivative of the strain fit. The fits are periodic, so the start of the record does not matter. Evaluate them on 2048 points over one period; split them at every zero of the rate where it changes sign, joining the end of the period to its start. A sinusoidal drive gives two half cycles; `sin(t) + 0.5*sin(3t)` gives six, which the test checks. Average over all of them. `sigma_dy` in the decomposer is the mean of `|stress|` at the same reversals, each counted once; Use one helper for the reversals in both kernels. Skip samples with zero rate (`|rate| <= 1e-12*max`) and compare the signs of consecutive nonzero samples. A sign change between neighbours interpolates the stress to the crossing; one across a run of zeros takes the mean `|stress|` over the run. Both kernels take a keyword `closed=False`; the decomposer passes `True` for the periods it fits. When closed, drop the last sample, which repeats the first, and join the end to the start. Do not infer it from the values: a record of small amplitude would match any absolute tolerance. Test that scaling rate and stress by 1e-10 scales the result and changes no reversal, with `[1, 1, -1]` and `[1, 2, 3]`. `dynamic_yield_stress` uses it too, so its value changes for such records; without a reversal it still returns `min(|stress|)`. Keep it JIT-safe: carry the last nonzero index with `lax.cummax`. Tests through the kernel: rates `[0, -1, 0, 1, 0]` with stresses `[2, 1, -5, 1, 2]` and `closed=True` give 3.5; `[1, 0, 0, -1]` with `[1, 3, 3, 1]` gives 3; `[1, 0, 1, -1]` with `[1, 9, 1, 1]` gives 1, because the touch is no reversal; `cos(t) + 1.5*cos(3*t)` has six reversals on 400, 401 and 1000 points. The peak is `max(abs(stress))` over the closed half cycle. With `q = sign(rate)*stress`, `G_cage` is `(d stress/dt)/(d strain/dt)` at the first sign change of `q` in the half cycle, in either direction. For `strain = sin(t)` and `stress = -strain` it is -1. A crossing counts only where `|strain rate|` is at least `1e-6*omega*gamma_0`, so a stress zero at a reversal does not count; the cutoff also treats a response whose elastic part is below 1e-6 of the viscous part as purely viscous, far below what an experiment resolves. Average over the half cycles that have one. When none has, as in a purely viscous response, `G_cage` is NaN and a warning says that the stress does not cross zero during flow. `cli/spp.py:340` tests only for `None`: print `n/a` unless the value is finite, and test the command on a purely viscous record. The CLI prints the number, `_cage_modulus_mean` is deleted, and the field name stays. The plotter falls back to `G_apparent`.
- [ ] **Step 4: Move the model estimate.** In `SPPYieldStress._fit_oscillation`, set `G_cage` from low-amplitude `sigma_dy/gamma_0` in a dynamic fit only. A static-only fit keeps the value and logs it. In `workflows.py`, set the model's `G_cage` from the dynamic values whichever array is fitted, and hold it with `parameters.fix("G_cage")`: it is not in the likelihood, so NUTS would otherwise return its broad prior. Test the public sweep with `bayesian=True`: the samples of `G_cage` all equal the seeded value. Add one test for each: a dynamic fit of `sigma = 80*gamma_0` gives 80; a static fit leaves the default and logs; the amplitude sweep of a linear material with `G' = 100`, `G'' = 40` ends with `G_cage` within 2% of 100.
- [ ] **Step 5: Run** `uv run pytest tests/utils/test_spp_kernels.py tests/transforms/test_spp_decomposer.py tests/cli/test_spp.py tests/models/spp tests/pipeline/test_spp_pipeline_defaults.py tests/integration/test_spp_integration.py tests/integration/test_spp_integration_spp_yield.py tests/validation/test_protocol_validation.py`. Recompute pinned values that follow from the new definitions. Expected: PASS.
- [ ] **Step 6: Close the task.** Re-execute only notebook cells whose output changes, and leave all others untouched. Explain the two meanings of `G_cage`, and the difference from `yield_from_displacement_stress`. Pattern: `G_cage|sigma_sy|sigma_dy`. Subject: `fix(spp)!: redefine yield stresses and g_cage`. The changelog marks it as breaking: `G_cage` changes from an array to a number.

---

### Task 8: STZ solver state (spec item 11)

**Files:**
- Modify: `rheojax/models/stz/_kernels.py:254-420`, `rheojax/models/stz/conventional.py:52,325-471,700-815`, `_base.py:161,194` if the initial state is built there
- Test: `tests/models/stz/test_stiff_defaults.py`
- Docs: `docs/source/models/stz/stz_conventional.rst`

**Interfaces:**
- Produces, in `_kernels.py`: `to_solver_state(y, sigma_y, mode)`, `from_solver_state(u, sigma_y, mode)` and `scaled_rhs(rhs, sigma_y, mode)`. `rhs` is `stz_ode_rhs` or `stz_creep_ode_rhs`, both unchanged, and supplies every derivative except that of the density; `mode` is `"stress"` or `"creep"`. In stress mode `u = (stress/sigma_y, chi, ln Lambda[, m])`. In creep mode the first entry is strain and stays unscaled. For the `full` variant in stress mode the first entry is instead `x = stress/sigma_y - atanh(m)`.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("chi_inf", [0.01, 0.02, 0.05, 0.1, 0.3])
@pytest.mark.parametrize("t_end", [1.0, 100.0, 1e4])
@pytest.mark.parametrize("variant", ["minimal", "standard", "full"])
def test_startup_has_no_nan(chi_inf, t_end, variant):
    m = STZConventional(variant=variant)
    m.parameters.set_value("chi_inf", chi_inf)
    s = np.asarray(m.predict(np.linspace(t_end / 200, t_end, 200), test_mode="startup", gamma_dot=1.0))
    assert np.all(np.isfinite(s))
```

  Use `chi_inf` up to 1.0. Add: relaxation, creep and LAOS over the same `chi_inf` values at `t_end = 100`, for every variant (at `dfd0297a` the `full` variant's LAOS is also NaN at 0.2 and 0.3); `full` LAOS at `gamma_0 = 0.5`, `omega = 1` against SciPy Radau at `rtol=1e-8` on the plan's equations (`rtol=2e-3` of the peak; prototype 5e-4); a reference comparison (`rtol=1e-3`) against arrays recorded on `dfd0297a` for `chi_inf = 0.1`, `t_end = 10` in each protocol; a finite `jax.grad` through `model_function` at `chi_inf = 0.05`; finite values and Jacobian of `scaled_rhs` for `u2` in {-1000, -50, 0, 50}, `chi` in {1e-3, 0.1, 1} and scaled stress in {-1e3, 0, 1e3}; and a forced failure (monkeypatch `_MAX_STEPS = 4`) that returns NaN and logs a warning containing the protocol name and "step limit", for prediction and `simulate_laos`.

- [ ] **Step 2: Run** `uv run pytest tests/models/stz/test_stiff_defaults.py -v`. Expected: FAIL with NaN at `chi_inf <= 0.05`.
- [ ] **Step 3: Implement.** `du0 = d(stress)/sigma_y` and `du2 = expm1(min(-ez/chi - u2, 100))/tau_beta`, with `chi` guarded as in `stz_density`. Do not form `d(Lambda)/Lambda`: a rejected implicit trial such as `u2 = -1000` makes `Lambda` zero. The other rates use `_bound_lambda(exp(min(u2, 0)))`. Solve with `rtol = 1e-4` and `atol = 1e-6`, both now relative to scaled variables. The prototype ran all three variants in startup, relaxation, creep and LAOS for eight values of `chi_inf` from 0.01 to 1.0 without a failure, in at most 2870 steps.

  The `full` variant needs two more changes. (a) Its flow rate depends on `tanh(stress/sigma_y) - m`, about 1e-13 between terms of 0.1, so the digits are lost and the solver stalls; `ln Lambda` alone made relaxation at `chi_inf = 0.3` fail where today's code works. With `x`, compute the difference as `tanh(x)*(1 - m**2)/(1 + m*tanh(x))` and use `dx = d(stress)/sigma_y - dm/(1 - m**2)`; `m_inf <= 0.5` keeps `m` below 1, and a trial `m` is clipped to 0.999999. `scaled_rhs` therefore evaluates the plastic rate itself in this mode instead of calling `rhs`. Do not replace the root finder: a full Newton solve breaks startup at `chi_inf >= 0.2`. (b) In `m_evolution`, take the sign from the flow: `rate_m*(m_inf*gamma_dot_pl - abs(gamma_dot_pl)*m)`. Today it is `sign(stress)`, so `m` can never change sign after a flow reversal, and steady flow at -1 1/s after flow at +1 1/s ends at +1.0e5 Pa. Test that it ends at the negative of the forward stress (`rtol=1e-3`), and that startup from rest is unchanged by (b). The existing STZ tests pass with (b).
 Convert `sol.ys` back before any output, so public units and `_warn_if_nonfinite` are unchanged. The jitted solvers (465, 808) return only values, so return `sol.result` as well. The host wrappers for prediction and `simulate_laos` pass it to `_warn_if_nonfinite`, which adds the message of `diffrax.RESULTS[result]` when it is not `successful`; it names the step limit and the other failures. Test the forced step limit and one failure of another kind (a `dtmin` that is too large). The transient least-squares closure (307), the LAOS closure (694) and the Bayesian path take only the response. Test one startup fit and one LAOS fit through `fit()`.
- [ ] **Step 4: Run** `uv run pytest tests/models/stz`. Expected: PASS.
- [ ] **Step 5: Close the task.** Pattern: `NaN|stiff|max_steps`. Commit (b) first, on its own: `fix(stz): reverse the bias with the flow`, with its own changelog entry and the equation at `stz_conventional.rst:373`. Then `fix(stz): solve transients in scaled variables`.

---

### Task 9: HL grid, time step and resting state (spec item 10)

**Files:**
- Modify: `rheojax/utils/hl_kernels.py:224-233,417-960`, `rheojax/models/hl/hebraud_lequeux.py:223-328,590-1430`
- Test: `tests/utils/test_hl_kernels.py`, `tests/models/hl/test_grid_and_modulus_consistency.py`, new `tests/models/hl/test_transient_grid.py`
- Docs: `docs/source/models/hl/hebraud_lequeux.rst`

**Interfaces:**
- Produces, in `hl_kernels.py`:
  - `hl_half_width(w, alpha, sigma_c)` = `sigma_c*(1 + 6*(sqrt(w**2 + 4*alpha) + |w|))`
  - `hl_spacing(velocity, shift, alpha, tau, sigma_c, dt, n_bins, cells=20)`, traceable, with the target spacing `sigma_c/(cells + 0.5)`; `hl_schedule` takes and returns the same host integer `cells`, returns `ds`
  - `hl_schedule(t_max, velocity, shift, alpha, tau, sigma_c, max_steps, margin=1.0, period=None) -> (dt, n_steps, n_bins)`, host floats only
  - `resting_density(sigma, ds, alpha, sigma_c, shift=0.0)`
  - `_transient_scan(..., half_width=None) -> (time, stress, edge_fraction, ds)`, shared by the three kernels, which return only the first two. `half_width` overrides the rule and exists for the truncation test.
- Changes `_physics_step` to two conservative stages. Transport first: `P_t = P + dt*(dP_adv + dP_diff)`, then record and clear the edge cells. Yielding second, on `P_t`: `lost = mask_yield*P_t*(-expm1(-dt/tau))`, removed from its cells and added, with the edge loss, at the center. `Gamma` is the mass beyond `sigma_c` times `expm1(min(dt/tau, 1))/dt` in place of `1/tau`; for `dt < tau` this makes the resting state stationary under the split step. The target spacing keeps `dt_sub` below `0.0015*tau` for `alpha > 0.5`, so a larger step occurs only on a capped, coarse grid, where Step 6 already warns and the resting state is not promised. `HLState` gains the cumulative masses `yielded` and `edge_loss`, last and with default 0.0, because `test_exact_flow_curve.py:106` builds the state from five arguments.
- Adds `_diffusion_weights(D, dt, tau, sigma, sigma_c, ds) -> w`, one weight per cell face; the diffusive flux is `-D*w*(P[i+1] - P[i])`. Faces between two cells inside `sigma_c` keep `1/ds`. The others use the exact exponential tail, of length `r = sqrt(D*tau_e)` with `tau_e = dt/expm1(min(dt/tau, 1))`: `1/(ds/2 + r + r*expm1(-ds/r)*r/ds)` where a face separates an inside from an outside cell, and `1/(ds*(sinh(x)/x)**2)`, `x = min(ds/r, 50)/2`, between two outside cells. On a coarse trial grid `sigma_c` need not lie on a face; use the same weights there. Below `r = 1e-4*ds` use the limits `2/ds` and 0, with a safe `r` in the unused branch.
- `velocity` is `modulus*|gdot|`, or `modulus*|gamma0*omega|` for LAOS and SAOS. `shift` is `modulus*|gamma0|` for relaxation and 0 otherwise.
- `startup_kernel`, `relaxation_kernel` and `laos_kernel` keep their signatures, except that `sigma_max` becomes an optional lower bound on the half-width, default 0.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("alpha", [0.3, 0.7])
@pytest.mark.parametrize("w", [0.1, 2.0, 10.0])
def test_startup_reaches_flow_curve(alpha, w):
    m = make_hl(alpha=alpha, tau=1.0, sigma_c=1.0)
    t = np.linspace(0.05, 80.0 if w < 1 else 8.0, 100)
    s = m.predict(t, test_mode="startup", gdot=w)
    fc = m.predict(np.array([w]), test_mode="flow_curve")[0]
    assert s[-1] == pytest.approx(fc, rel=1e-2)


def test_resting_fluid_is_stationary_and_relaxes():
    t = np.linspace(0.1, 50.0, 60)
    fluid = make_hl(alpha=0.7).predict(t, test_mode="relaxation", gamma0=0.1)
    glass = make_hl(alpha=0.3).predict(t, test_mode="relaxation", gamma0=0.1)
    assert abs(fluid[-1]) < 1e-3
    np.testing.assert_allclose(glass, 1.0, rtol=1e-3)


@pytest.mark.parametrize("alpha, tau, sigma_c", [(0.95, 1, 1), (0.3, 0.1, 1), (0.3, 10, 1), (0.3, 1, 3), (0.9, 0.01, 1)])
def test_off_schedule_trial_points_stay_finite(alpha, tau, sigma_c):
    dt, n, nb = hl_schedule(10.0, 5.0, 0.0, 0.3, 1.0, 1.0, max_steps=2000, margin=1.5)
    _, s = startup_kernel(n, 5.0, alpha, tau, sigma_c, dt, 0.0, nb)
    assert jnp.all(jnp.isfinite(s)) and jnp.max(jnp.abs(s)) < 100 * sigma_c


@pytest.mark.parametrize("tau", [1e-6, 1e-3, 1.0])
def test_density_stays_positive_and_normalized(tau):
    # 200 outer steps at gdot = 1, alpha = 0.7, sigma_c = 1
    P, ds = evolve(tau=tau, dt=0.05, n_steps=200)
    assert float(P.min()) >= 0 and float(P.sum() * ds) == pytest.approx(1.0, abs=1e-9)
    assert max_renormalization_error(tau=tau, dt=0.05, n_steps=200) < 1e-9


@pytest.mark.parametrize("tau", [1e-6, 1.0])
def test_isolated_yielded_cell_stays_non_negative(tau):
    # alpha = 0.95, zero drift, all mass in one cell far above sigma_c
    lowest, mass = one_step_before_clipping(tau=tau, alpha=0.95, dt=0.05, n_bins=201)
    assert lowest >= 0 and mass == pytest.approx(1.0, abs=1e-9)
```

  `make_hl` is a local helper that sets the three parameters. `evolve` steps `step_hl` on the grid of `hl_spacing`; `max_renormalization_error` and `one_step_before_clipping` need the smallest cell and the total mass from before the clip, so move the two stages into `_transport_and_yield(P, ...) -> P_new`, which `_physics_step` clips and normalizes. Add: `resting_density` with `alpha` in {0.55, 0.7, 0.9} satisfies `alpha*(fraction with |s| > 1) = r**2` within 1%; the `alpha <= 0.5` density equals the old Gaussian `exp(-(s/sigma_c)**2/0.05)` for `sigma_c` in {1, 50}; `n_bins` is always odd; `predict` equals `model_function` for startup, relaxation and LAOS (`rtol=1e-6`) after a fit; a startup fit from `(alpha, tau)` = (0.3, 10) to synthetic data at (0.7, 1) recovers the flow-curve stress within 3%, and the schedule rebuilt at the fitted values has `ds <= 0.1*sigma_c`. Check refit warnings through `fit`.

- [ ] **Step 2: Run** `uv run pytest tests/models/hl/test_transient_grid.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the grid rule.** The kernel computes `ds` as the largest of three values, so a trial point can be coarse but never unstable or truncated:

```python
d = dt / N_SUB_FIXED
D = alpha * sigma_c**2 * jnp.expm1(jnp.minimum(d / tau, 1.0)) / d
C = 0.9  # bound on Courant + 3*D*d/ds**2; fitted face weights reach 2/ds
stable = (velocity * d + jnp.sqrt((velocity * d) ** 2 + 12 * C * D * d)) / (2 * C)
width = 2 * (shift + hl_half_width(velocity * tau / sigma_c, alpha, sigma_c)) / (n_bins - 1)
ds = jnp.maximum(jnp.maximum(sigma_c / (cells + 0.5), width), stable)
```

  The transport bound does not cover the yield sink: explicit at `dt_sub/tau = 2000`, it would remove 2000 times the mass present, and summing both changes from the old density can still go negative. The two stages each keep the density non-negative: transport because `C + 3N <= 0.9` (a search over all face patterns, densities, `C` and `dt/tau` found a smallest new density of 0.037 times the old; with `2N` it was -0.14), yielding because it removes at most what is there. The split prototype stayed within 0.6% in resolved cases, and lost no mass (1e-12) with no negative cell before clipping, for `tau` from 1e-6 to 1. At `tau = 1e-6`, `t_max = 100` and 2000 steps, `ds` is up to `1.5*sigma_c`: stable but coarse, and Step 6 warns.

  `hl_schedule` inverts this at `ds = sigma_c/20.5`: `n_bins = 2*ceil(margin*half_width/ds) + 1`, capped at 20001; `dt = 25*d`, where `d` solves the same bound, `velocity*d/ds + 3*D(d)*d/ds**2 = C/margin` with the `D(d)` above, by bisection on host floats, up to the time limits named next; when the largest allowed `d` already satisfies the bound, take it without bisecting (the diffusion term is capped, so at `alpha = 1e-4` and zero rate the equation has no root; test that relaxation), so that without a cap the kernel never enlarges `ds` (test zero rate and `margin = 1`: `ds = sigma_c/20.5`); also at most `t_max/200` and, for LAOS and SAOS, `period/100` as `hl_kernels.py:879` does today; `n_steps` capped at `max_steps`. When a cap binds, `dt` grows and the kernel coarsens `ds`. Prototype errors were at most 0.7% for `alpha` 0.3-0.95 and `w` 0.1-300.

- [ ] **Step 4: Implement the resting state** in every initial density, including `run_relaxation`'s value at `t = 0` and `_creep_scan`. With `r = (sqrt(4*alpha - 1) - 1)/2`, use the spec formula for `alpha > 0.5` and the present Gaussian otherwise. Fill cells with the mean of the density over the cell, from its antiderivative, not with the value at the center: at `alpha = 0.501` the tail is 0.001*sigma_c wide and center values miss it. With the weights of `_diffusion_weights` this state is stationary on the default grid. Test over 200 `tau` at zero rate for `alpha` in {0.501, 0.55, 0.7, 0.95}: the activity stays within 2% of `r**2/(alpha*tau)` and the L1 change of the density is below 0.5% (prototype: 1.1% and 0.11%; plain central differences lose all activity at 0.501). Test also: the stress at a scaled rate of 0.01 is within 1.5% of the flow curve for `alpha` in {0.3, 0.505, 0.7, 0.95} (prototype 0.7%, 11% before); a density with 1% of the mass in the center cell and 99% in a distant yielded cell stays non-negative before clipping at `alpha = 0.95`, `dt_sub = tau` and zero rate; random densities, rates and `dt/tau` from 1e-3 to 2000 on the spacing of `hl_spacing` keep the density above -1e-15 and the mass within 1e-12; the weights have equal, finite forward and reverse derivatives at `D` of 0, 1e-12, 1e-6 and 1. Guard the square root and `r` so that the unused branch has finite gradients.
  `test_linear_regime_saos_is_elastic_alpha_06` (`test_saos_kwarg_consistency.py:142`) assumes that nothing yields at `alpha = 0.6`, which the resting state ends. Move it to `alpha = 0.4`. Add a fluid test against linear response: the odd perturbation `p(s)` for `s > 0`, in units of `sigma_c` and `G0`, solves `i*w*p = r**2*p'' - theta(s - 1)*p - i*w*P0'(s)` with `p(0) = 0` and `w = omega*tau`, and `G* = 2*integral(s*p)`. Solve it in the test with `scipy.linalg.solve_banded` on 400 cells per `sigma_c`. It gives `0.94631 + 0.13162i` at `alpha = 0.6`, `w = 1` and `0.83794 + 0.38992i` at 0.9; public SAOS agrees within 1% of `|G*|` for `alpha` in {0.6, 0.7, 0.9} and `w` in {1, 5, 20} (prototype 0.5%).

- [ ] **Step 5: Use one schedule in the model class.** `_predict`, the four fits and `model_function` call `hl_schedule` with host values of the current parameters. All of them use `margin=1.5`. Only the step cap differs: 2000 for fits and `model_function` (relaxation keeps 500), `_max_scan_steps` for `predict`. Relaxation keeps its `sigma/G0` units; its grid now scales with the normalized `sigma_c` instead of the fixed half-width 5, for example 339-481 bins at `gamma0 = 0.01`. SAOS computes one schedule per frequency. For LAOS and SAOS round the steps per period up to an integer, so `dt` divides the period and the projection over the last period is exact; 100.5 steps give a false `G''/G'` of about 2e-4. Carry the steps per period and the total steps as integers: `int(period/dt)` gives 99 for exactly 100 steps today, which drops a sample. Tests: the projection of a pure sine on the schedule's own samples gives `|G''| < 1e-12*G'`, also when stability limits the step; a frozen glass (stress far below `sigma_c`) gives `|G''| < 2e-3*G'` through public SAOS, the remainder being the first-order time step of the kernel. When the cap leaves fewer than 100 steps per period, SAOS raises `ValueError` stating the largest `n_cycles` allowed, because the sampled phases alias and the moduli would be meaningless; test 2000 cycles through the public SAOS call and through `fit`. The fit checks this once before the optimizer starts, because its objective turns every exception into a cost of 1e6 (`hebraud_lequeux.py:1035`); assert that `fit` raises without evaluating the objective. For a record holding only `t = 0`, `hl_schedule` uses `t_max = max(t_max, min_dt)`: one step runs and interpolation returns the initial response. Test `[0.0]` through `predict` and `model_function` in startup (0), relaxation, creep (`1/G0`) and LAOS (0). Creep keeps its width rule, but its two separate limits allow `C + 3N = 1.85`. Lower the diffusion limit in `creep_stable_dt` from 0.45 to 0.13 and keep the rate cap at `C = 0.5`, which gives 0.89; in the kernel, raise `ds` to at least `sqrt(D*dt_sub/0.13)` for trial points. The step budget comes first: `n_steps` never exceeds the cap of the path (500 for fits and Bayesian creep, `_max_scan_steps` for `predict`), `dt = t_max/n_steps`, and the kernel widens `ds` for stability instead; `creep_stable_dt` alone would ask for 9e7 steps at `alpha = 0.95`, `tau = 1e-6`, 100 s. Test that case through public creep `fit` and `predict`: the scan stays within the cap and the warning for `ds > 0.1*sigma_c` appears. `predict` warns when the achieved stress differs from the target by more than 1%. Test a creep case that reaches the rate cap with `alpha = 0.95`: no negative cell before clipping, and the warning appears. Keep `_get_grid_params` and `_adaptive_dt`: creep and four test files use them. Remove `_cfl_dt`, `_cfl_dt_steps` and `cfl_outer_dt` where nothing uses them. The public attributes keep a meaning: `grid_sigma_factor*sigma_c` is a lower bound on the half-width, and a `grid_n_bins` other than its default 501 refines the target spacing to `sigma_c/(m + 0.5)`, with the smallest `m >= 20` that puts at least that many bins across the grid. Values in the call come first, then these attributes, then the schedule. Update `hebraud_lequeux.rst:814`, and test with 2001 bins that the `ds` the kernel uses is `sigma_c/(m + 0.5)` and that the resting state still holds within 2%. `m` is the `cells` argument of both functions. The prototype at 20, 40 and 80 cells keeps the resting activity within 0.6%, 0.2% and 0.1% and no density below zero; the flow-stress error falls by four per halving (0.44%, 0.11%, 0.03%). Steps grow by the same factor of four, so say in the docs that refinement is costly and that the step cap can undo it. Do not store a schedule: a stored one ends at the fit's last time and would hold later predictions constant. For startup, relaxation and LAOS, every path calls `hl_schedule` with the times and inputs of that call and the model's current host parameters, never traced ones; only `ds` is traced. `_fit_grid` and its stored grid then serve creep alone. `_sigma_max` and `_n_bins` stay as call values and context keys, with `_sigma_max` as the lower bound on the half-width, so `_fit_check_context` (458) returns them outside creep only when the caller gives them. In `test_fit_check_context.py`, change the assertions that expect a stored startup, relaxation or LAOS grid; the independent-override tests stay. Test after a fit that `predict`, `jax.jit(model_function)` and the fit check agree (`rtol=1e-6`) on the fitted times and on times 5 times longer, with records short enough that no cap binds. Repeat once after `fit_bayesian`. Here `jit` traces the parameters, and `X` is concrete, so the schedule comes from the requested times. A traced `X` (`jit_model_args`) keeps today's stored `t_max` (1318) and today's guard, `_fit_check_unavailable`, which reports a changed range; do not extend it. A grid in state saved by an older version is ignored outside creep.
- [ ] **Step 6: Report resolution.** After a fit, rebuild the schedule at the fitted values. If the grid used had `ds > 0.1*sigma_c`, refit once from there, then warn. `predict` warns when `ds > 0.1*sigma_c`, as in the spec, when the step cap leaves fewer than 100 steps per LAOS period (test 200 cycles at 2000 steps), or when `edge_fraction = edge_loss/(edge_loss + yielded)` exceeds 1e-3 (0 when both are 0). Creep reports the same number: an internal `_creep_history(...) -> (J, stress, edge_fraction)` holds the body of `run_creep`, which keeps returning only the compliance array. `predict` calls `_creep_history` and warns on it, because holding the mean stress at its target does not show that the grid was wide enough. Test it with `half_width = 2*sigma_c`: the stress meets the target within 1% and the warning still appears. Accumulate `edge_loss` before the outer cells are cleared: the returned density always has zero edge mass. Tests: `tau = 1e-6` with `t_max = 100` warns about resolution; so does `w = 300`, where the bin cap gives `ds = 0.36*sigma_c` with negligible edge loss; `_transient_scan` with `half_width = 2*sigma_c` at `w = 10` gives `edge_fraction > 1e-3`, and the normal rule gives less than 1e-3 for every case of Step 1.
- [ ] **Step 7: Measure fit cost.** Time one startup fit at `t_max/tau` = 10 and 100, before and after. The prototype Jacobian took 0.36 s against 1.12 s, and 11.2 s against 5.1 s without the 2000-step cap. If a fit takes more than three times as long as before, lower the fit cap and record the resulting error in the docs.
- [ ] **Step 8: Run** `uv run pytest tests/models/hl tests/utils/test_hl_kernels.py`. `test_transient_kernels_compile_once_across_parameter_values` must pass unchanged. Regenerate `tests/models/hl/data` only for protocols that the new grid or resting state changes, and list them in the commit body. Expected: PASS.
- [ ] **Step 9: Close the task.** Document the resting state, its jump at `alpha = 0.5` and the grid rule. Pattern: `half-width|sigma_max|grid|quiescent|relaxed state`. Subject: `fix(hl): resolve transient grids and rest state`.

---

### Task 10: ITT-MCT schematic LAOS and stress prefactor (spec item 8)

**Files:**
- Create: `rheojax/models/itt_mct/_memory_integral.py`
- Modify: `rheojax/models/itt_mct/schematic.py`, `isotropic.py:1095-1188`, `_kernels.py:603-720`, `_kernels_diffrax.py:1073`, `_base.py:406-755`
- Test: `tests/models/itt_mct/test_protocols.py`, `test_schematic.py:1319,1594`, `test_kernels_diffrax_protocols.py:21,183`
- Docs: `docs/source/models/itt_mct/itt_mct_schematic.rst`, `itt_mct_protocols.rst`

**Interfaces:**
- Produces, in `_memory_integral.py` (NumPy, host side), used by Task 12:
  - `cell_mean_modulus(lag_lo, lag_hi, g, tau, G_inf) -> np.ndarray`: the mean of `G(s) = G_inf + sum(g*exp(-s/tau))` over each lag cell
  - `memory_stress(t, gamma, g, tau, G_inf, H) -> np.ndarray`: stress at each `t` for piecewise-linear strain, where `H` is the antiderivative of the decorrelation function, `H(0) = 0`. A nonzero `gamma[0]` is a step strain at `t[0]`.
  - `decorrelation_antiderivative(gamma_c, form, squared) -> Callable`
- Produces, on `ITTMCTSchematic`: `_stress_prefactor() -> float`, returning `G_inf` or the stored scalar `self._microscopic_stress_prefactor` (`schematic.py:306`) according to the model's stress form. Test the microscopic flow curve with `use_diffrax` both `True` and `False`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("form", ["gaussian", "lorentzian"])
@pytest.mark.parametrize("epsilon", [-0.1, 0.05])
def test_small_amplitude_laos_equals_saos(form, epsilon):
    m, omega, g0 = ITTMCTSchematic(epsilon=epsilon, decorrelation_form=form), 1.0, 1e-4
    t = np.linspace(0, 8 * 2 * np.pi, 8 * 256 + 1)
    s = np.asarray(m.predict(t, test_mode="laos", gamma_0=g0, omega=omega))[-257:-1]
    ph = omega * t[-257:-1]
    got = 2 * np.array([np.mean(s * np.sin(ph)), np.mean(s * np.cos(ph))]) / g0
    ref = m.predict(np.array([omega]), test_mode="oscillation")[0]
    np.testing.assert_allclose(got, [ref.real, ref.imag], rtol=1e-2)
```

  Add three more tests:
  - **Independent quadrature** at `gamma_0` of 1 and 5 times `gamma_c`: evaluate `integral of gdot(t')*h(gamma(t) - gamma(t'))**2*G(t - t') dt'` with SciPy `quad` at 8 times in the last cycle. Interpolate `G` from the equilibrium correlator on a fine log grid, not from the Prony modes. Tolerance: 1% of the peak stress.
  - **Prefactor**: for both stress forms, startup at long time equals the flow curve within 2%; flow curve, startup, LAOS, SAOS and relaxation each scale by the same ratio between the two forms (`rtol=1e-6`), and creep compliance scales by its inverse in the linear limit.
  - **Isotropic LAOS does not move**: compare with an array recorded on `dfd0297a` for `phi = 0.55`, `gamma_0 = 0.1`, `omega = 1`, within 0.5% of the peak.

- [ ] **Step 2: Run** `uv run pytest tests/models/itt_mct/test_protocols.py -k "laos or prefactor" -v`. Expected: the schematic tests FAIL and the isotropic test passes.
- [ ] **Step 3: Implement the integral.** For cell `[t_j, t_{j+1}]` the contribution to `sigma(t_i)` is `Gbar_ij*(H(gamma_i - gamma_j) - H(gamma_i - gamma_{j+1}))`, plus `G(t_i - t_0)*(H(gamma_i) - H(gamma_i - gamma_0))` for the step. The antiderivatives, with `u = x/gamma_c`:

| Form | `h` | `h` squared |
|---|---|---|
| gaussian | `gamma_c*sqrt(pi)/2*erf(u)` | `gamma_c*sqrt(pi/8)*erf(sqrt(2)*u)` |
| lorentzian | `gamma_c*atan(u)` | `gamma_c/2*(u/(1 + u^2) + atan(u))` |

  The isotropic model uses `h`, the schematic model `h` squared. The quadrature and the grid helper are shared and take modes `(g, tau, G_inf)`; each model supplies its own. The isotropic model keeps `_relaxation_modulus_prony_modes()`, with its plateau. Test it at `gamma_0 = 1e-3*gamma_c` against `G_inf + sum(g*i*omega*tau/(1 + i*omega*tau))` from the same modes, within 0.5%, on both sides of the glass transition. For the schematic model the modes come from `fit_laos_stress_modes(t, phi_eq, G_inf, Gamma, omega)`; its zero-rate modes form `G_inf` in the integral. Start the correlator grid at `min(1e-4, 0.02/Gamma)` and keep 100 points per decade, at least 600: the mode fit cannot use times below the first lag. At `Gamma = 1e6` and `gamma_0 = 1e-3*gamma_c`, compare LAOS with a direct transform of the correlator (exact cell integrals, grid from `0.002/Gamma`) within 0.5%. Do not compare with SAOS there: its own grid starts at 1e-4 s and gives `G''` about 6% high (see Open questions). Keep both resolution warnings from `isotropic.py` in one shared grid helper. On a uniform grid, compute the lag means once.

  In LAOS the cell next to `t_i` needs the true sine: with linear strain there, a mode that decays within one cell puts 4.9% of its loss modulus into the storage part at 64 points per period. Integrate that cell mode by mode with 16 Gauss-Legendre nodes in `z = exp(-rate*s)`, using the exact strain and rate, and the cell means for the rest. In a prototype the error fell to 0.3% or less for every `rate*dt` from 0.03 to 1000. Test: at 64 points per period and `gamma_0 = 1e-3*gamma_c`, both moduli match the direct transform of the correlator within 0.5% of `|G*|`, for `Gamma` of 1 and 1e6.

- [ ] **Step 4: Remove the ODE path**: `solve_laos_trajectory`, `f12_volterra_laos_rhs`, `laos_max_step`, their imports, the fallback stub at `schematic.py:83`, the `precompile` call and their tests. `precompile(protocols="all")` still accepts `laos` and does nothing for it. Keep the `use_diffrax` argument of `_predict_laos` (`test_schematic.py:1275` checks the signature): it now selects the backend of the equilibrium correlator, with the same default and fallback as `_compute_equilibrium_correlator`. Call `_check_prony_cache()` and initialize missing modes at the start of the shared LAOS path, as the two old paths do (1528, 1593): both correlator backends reuse whatever modes are stored. Test that a model whose `v2` was changed after a prediction gives the LAOS stress of a fresh model, and that a LAOS fit recovers its parameters. Rewrite the two `test_schematic.py` monkeypatches to test that dispatch and fallback, and that both backends agree within 1e-3.
- [ ] **Step 5: Route the prefactor** through `_stress_prefactor()` in all six protocols, SAOS included. Remove the local `G_eff` copies. The microscopic prefactor does not depend on `G_inf`, so no microscopic data determine that parameter: hold it in all six fits (`_base.py:406-755`) through one helper `_fit_fixed_mask()`, which adds `G_inf` to `parameters.fixed_mask()` for that form only. Test that a microscopic fit returns `G_inf` unchanged and a schematic fit recovers it.
- [ ] **Step 6: Run** `uv run pytest tests/models/itt_mct`. Expected: PASS.
- [ ] **Step 7: Close the task.** Pattern: `stress_form|microscopic|LAOS`. Subject: `fix(itt-mct): integrate laos over strain history`. Changelog: schematic LAOS values change, and so do microscopic-stress results in the protocols that ignored that option.

---

### Task 11: ITT-MCT isotropic stale S(k) (spec item 9)

**Files:**
- Modify: `rheojax/models/itt_mct/isotropic.py:226-330` and every reader of the cached grid, S(k) or vertex, including the comment near 604
- Test: `tests/models/itt_mct/test_isotropic.py`
- Docs: `docs/source/models/itt_mct/itt_mct_isotropic.rst`

**Interfaces:**
- Produces: `_ensure_structure_factor() -> None`, called at the start of every public or protocol method that reads the cache. The documented attributes `k_grid`, `S_k` and `vertex` become read-only properties that call it and return a copy. Assigning to them now fails: say so in the changelog and on the model page, and name `update_structure_factor(k_data=..., sk_data=...)` as the way to install data; arrays the caller supplies are copied on input as well. Test that writing into a returned array changes neither the next read nor a prediction. Internal code refreshes once per prediction and then reads the private arrays, since the loops at 607, 615 and 1075-1088 would copy on every wave vector; test each right after `parameters.set_value("phi", ...)`.

- [ ] **Step 1: Write the failing tests**

```python
PROTOCOLS = {
    "oscillation": (np.logspace(-2, 2, 8), {}),
    "flow_curve": (np.logspace(-2, 2, 5), {}),
    "startup": (np.linspace(0.01, 1.0, 8), {"gamma_dot": 1.0}),
    "relaxation": (np.logspace(-3, 1, 8), {}),
    "laos": (np.linspace(0.01, 6.0, 40), {"gamma_0": 0.05, "omega": 1.0}),
    "creep": (np.logspace(-3, 1, 8), {"sigma_applied": 1e-3}),
}


@pytest.mark.parametrize("mode", PROTOCOLS)
@pytest.mark.parametrize("name, value", [("phi", 0.52), ("sigma_d", 2e-6)])
def test_changed_parameter_equals_new_model(mode, name, value):
    x, kw = PROTOCOLS[mode]
    used = ITTMCTIsotropic(phi=0.55, n_k=40)
    used.predict(x, test_mode=mode, **kw)
    used.parameters.set_value(name, value)
    fresh = ITTMCTIsotropic(phi=value if name == "phi" else 0.55, n_k=40)
    fresh.parameters.set_value(name, value)
    fresh.update_structure_factor()
    np.testing.assert_array_equal(
        used.predict(x, test_mode=mode, **kw), fresh.predict(x, test_mode=mode, **kw)
    )
```

  Add: a direct write (`parameters["phi"].value = 0.52`) and `get_glass_transition_info()` give the same result as a new model; an unchanged model calls `_compute_vertex` zero times across two predictions (count with `monkeypatch`); user S(k) data survive a change of `phi`; editing the caller's `sk_data` array in place after construction does not change predictions, because the model stores copies, while `update_structure_factor(k_data=..., sk_data=...)` does; an oscillation fit started at `phi = 0.50` on data made at 0.55 returns `phi` within 0.002.

- [ ] **Step 2: Run** `uv run pytest tests/models/itt_mct/test_isotropic.py -k "changed_parameter or structure" -v`. Expected: FAIL.
- [ ] **Step 3: Implement** a key `(phi, sigma_d, sk_source, user-data version)` stored with the cache, compared at the point of use. Validate the new pair and build its grid, S(k) and vertex in local variables, then install inputs, cache and version together, and `phi` with them, so that a rejected update (test: a new `phi` with duplicate `k_data`) leaves `phi` and the previous prediction unchanged. `update_structure_factor` and the constructor copy both arrays, and the version rises only when a new pair is installed. Any correlator or Prony cache that depends on S(k) uses the same key.
- [ ] **Step 4: Run** `uv run pytest tests/models/itt_mct`. Expected: PASS.
- [ ] **Step 5: Close the task.** Remove the docs advice to call `update_structure_factor` after changing `phi`. Pattern: `update_structure_factor|stale|cached`. Subject: `fix(itt-mct): refresh s(k) when inputs change`.

---

### Task 12: ITT-MCT isotropic nonlinear creep (spec item 12)

**Files:**
- Modify: `rheojax/models/itt_mct/isotropic.py:980-1030`, `rheojax/models/itt_mct/_memory_integral.py`, `rheojax/models/itt_mct/_base.py:600-628`
- Test: `tests/models/itt_mct/test_isotropic.py`
- Docs: `docs/source/models/itt_mct/itt_mct_isotropic.rst`, `itt_mct_protocols.rst`

**Interfaces:**
- Consumes: `cell_mean_modulus`, `memory_stress` and `decorrelation_antiderivative` (Task 10); `_ensure_structure_factor` (Task 11).
- Produces: `ITTMCTIsotropic._creep_stress_limits() -> (static_yield, maximum)` in Pa, and `solve_creep_strain(t_out, sigma_0, g, tau, G_inf, gamma_c) -> gamma`, for sorted, unique, non-negative `t_out`, and `class StressLimitError(ValueError)`, both in `_memory_integral.py`. `_predict_creep(t, sigma_applied=1.0)` keeps its signature and returns `J`.

- [ ] **Step 1: Write the failing tests**

```python
def limits(m):
    g, _, G_inf = m._relaxation_modulus_prony_modes()
    c = m.parameters.get_value("gamma_c") * np.sqrt(np.pi) / 2
    return G_inf * c, (G_inf + g.sum()) * c  # static yield, maximum


def test_creep_below_yield_levels_off():
    m = ITTMCTIsotropic(phi=0.55)
    s_y, _ = limits(m)
    s0 = 0.98 * s_y
    J = m.predict(np.array([1.0, 1e4]), test_mode="creep", sigma_applied=s0)
    expected = m.parameters.get_value("gamma_c") * erfinv(0.98)
    assert J[-1] * s0 == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("ratio", [1.01, 1.25, 12.0, 120.0])
def test_creep_above_yield_matches_flow_curve(ratio):
    m = ITTMCTIsotropic(phi=0.55)
    s0 = ratio * limits(m)[0]
    t = np.array([9e3, 1e4])
    J = m.predict(t, test_mode="creep", sigma_applied=s0)
    rate = (J[1] - J[0]) * s0 / (t[1] - t[0])
    assert m.predict(np.array([rate]), test_mode="flow_curve")[0] == pytest.approx(s0, rel=2e-2)


def test_creep_at_the_stress_maximum_raises():
    m = ITTMCTIsotropic(phi=0.55)
    s_max = limits(m)[1]
    with pytest.raises(ValueError, match="Pa"):
        m.predict(np.array([1.0]), test_mode="creep", sigma_applied=1.001 * s_max)
    exact = m._creep_stress_limits()[1]  # the model's own (static yield, maximum)
    assert exact == pytest.approx(s_max, rel=1e-6)
    with pytest.raises(ValueError, match="Pa"):
        m.predict(np.array([1.0]), test_mode="creep", sigma_applied=exact)
```

  Add:
  - **Linear limit**: at 1e-3 of the static yield, `J` agrees within 1% with the linear Volterra solution, `creep_compliance_from_prony`.
  - **Independent stress check**: interpolate the solved strain, then evaluate at `t = 0` and 6 later times `G(t)*quad(h(gamma(t) - u), 0, gamma_0) + quad(gdot(t')*h(gamma(t) - gamma(t'))*G(t - t'), 0, t)` with SciPy. The first term is the elastic jump, which the sampled rate does not contain. Result: `sigma_0` within 1%. Do not call `memory_stress`.
  - **Signs and zero**: `J` at `-sigma_0` equals `J` at `sigma_0` exactly, below and above yield; `-1.001*s_max` raises; `sigma_applied = 0` returns the linear compliance, equal to `J` at 1e-6 of the static yield within 1e-3. Repeat the zero-stress case on a Prony spectrum with `G_inf = 1e-8*G(0)`: it levels off at `1/G_inf`.
  - **Grids**: shuffled and repeated times, `[0.0]`, and a purely elastic spectrum (`g` empty) give the values stated in Step 3.
  - **Fit rejection**: the maximum depends on the fitted parameters, for example `gamma_c`. Start a fit so that a trial `gamma_c` puts the maximum below `sigma_applied` (record the trials with `monkeypatch` and assert that one did). The fitted point must be feasible, have a lower cost than the start and recover the synthetic `gamma_c` within 2%. A starting point in that state raises.
  - **Step cap**: with `max_steps` forced to 50, the solver raises `RuntimeError` instead of returning a flat tail. It also raises, and does not hang, when `monkeypatch` makes the balance negative over every bracket.

- [ ] **Step 2: Run** `uv run pytest tests/models/itt_mct/test_isotropic.py -k creep -v`. Expected: FAIL.
- [ ] **Step 3: Implement the solver** for `sigma_0 > 0`; `_predict_creep` keeps its present handling of times: negative times are clamped to 0, the solver gets the sorted unique times, and the inverse index restores the requested order and duplicates. Times of 0 return the elastic jump. A spectrum with no modes, or a record of zero duration, returns that jump, `gamma_c*erfinv(sigma_0/(G(0)*c))`, at every time. The step sequence is internal; interpolate linearly to `t_out`. `_predict_creep` passes `abs(sigma_applied)`, and compliance is even in stress. For exactly zero stress it returns `creep_compliance_from_prony`, the present linear solution, so that function stays. Start at the elastic jump `gamma_0 = gamma_c*erfinv(sigma_0/(G(0)*c))`, `c = gamma_c*sqrt(pi)/2`. At each step find the new strain `x` with `scipy.optimize.brentq` on the balance at that one time:

    G(t_n)*(H(x) - H(x - gamma_0)) + sum_j Gbar_j*(H(x - gamma_j) - H(x - gamma_{j+1})) = sigma_0

  with `gamma_{j+1} = x` in the last cell. Compute the weights `Gbar_j` with `cell_mean_modulus` once per trial `dt` and reuse them in every root evaluation, so an accepted step costs O(n). Do not call `memory_stress`, which returns the whole history:
  - divide the balance by `sigma_0`, and call `brentq` with `xtol = 1e-12*gamma_0`, `rtol = 8.9e-16`, `maxiter = 200`: the default `xtol` of 2e-12 returns a flat strain at small stress. Require a relative residual below 1e-9. Test one Maxwell mode `g = tau = gamma_c = 1` at `sigma_0 = 1e-15`: `J(1) = 2` within 1e-2 (the prototype gave 2.0000)
  - bracket `[gamma_n, gamma_n + 0.05*gamma_c]`; if the balance has no sign change there, halve `dt`; if it is already met at `gamma_n`, keep the strain
  - first `dt = 0.01*min(tau)`; after a step that moved less than half the bracket, multiply `dt` by 1.5, up to 5% of the current time
  - once the strain has moved more than `10*gamma_c` and the rate over the last `5*gamma_c` is constant within 1e-4, the flow is steady: continue at that rate to `t_end`
  - never step past `t_end`; clip `dt` to it, and require `t_n + dt > t_n` in float64
  - every attempt counts against one cap of 6000, rejected ones included; reaching it, or a `dt` that no longer advances the time, raises `RuntimeError` with the time and strain reached

  The strain cap matters. A scheme with fixed log-spaced times jumped to a wrong root or found none just above yield. The prototype took 380-540 steps (0.2-0.5 s) from 0.6 to 370 times the static yield, and its final rate matched the flow curve within 0.02%.
- [ ] **Step 4: Wire it in.** `_predict_creep` raises `StressLimitError` at or above the maximum, stating both the applied stress and the limit in Pa. `_base.py` also fits the schematic model, which has no such limit, so give the base class a hook `_creep_stress_limits()` that returns `None`, and skip everything below when it does; add a schematic creep fit that gives the same result as `dfd0297a`. In `_base.py`, `residual_func` does not return a penalty above the limit, because a finite-difference probe that crosses it would enter the Jacobian (1e13 in a test problem, against 82 below). For `|sigma_0| < s_max` the residual is the physical model, without change. At or above it, evaluate the compliance at `(1 - 1e-6)*s_max` and multiply it by `|sigma_0|/s_max`: finite, and growing with the excess. Test a zero residual at the generating parameters for `|sigma_0|/s_max` of 0.5, 0.9995 and 0.9999995. A fit that stalls above the limit ends in the feasibility error below; the prototype did so only for data within 1e-6 of it. The step at the limit is intended: the model has no value there, SciPy has no nonlinear constraint, and the Jacobian across it stays finite. Test a fit that starts at 0.9995 of the limit with a parameter whose 1e-3 probe crosses it: the Jacobian stays below 1e4 times the residual scale and the fit recovers the parameters. The result itself must be feasible, so call `_predict_creep` once at the initial values before the fit and once at the result after it, both without this extension: either raises if infeasible. Save the parameter values at the start of `_fit_creep` and restore them when anything in it raises, because `residual_func` writes every trial into `self.parameters`. Test with an optimizer stub that returns an infeasible point: the values are as before. The data and protocol that a public `fit()` stores before calling the model are not rolled back, as for every other model today (see Open questions). Leave the wrapper unchanged. In `examples/utils/itt_mct_tutorial_utils.py:366`, an omitted `sigma_applied` becomes half the maximum of the model instead of 50 Pa, which is above the limit; test the helper without a stress.
- [ ] **Step 5: Update the pinned tests.** `test_creep_monotone_and_instantaneous`, `test_creep_glass_plateau` and `test_kramers_kronig_static_consistency` use the default 1 Pa, and assert linear results. Give them `sigma_applied` of 1e-3 of the static yield; for the fluid test use 1e-3 of the maximum. `test_creep_stress_independent` (334) states the defect: rename it `test_creep_is_linear_at_small_stress` and compare 1e-4 and 1e-3 of the static yield within 1e-3. Check that `generate_synthetic_creep_isotropic` in `examples/utils/itt_mct_tutorial_utils.py` and notebook `10_isotropic_creep.ipynb` apply a stress below the limit. Over-limit stress is covered in Step 1. The smoke test `test_creep` (205) applies 100 Pa, above the 38.4 Pa limit: use 10 Pa. `test_creep_fluid_viscous_limit` (288) is the fluid test meant above. Run `uv run pytest tests/models/itt_mct`. Expected: PASS.
- [ ] **Step 6: Close the task.** Document the yield, the maximum and the error. Pattern: `creep`. Subject: `feat(itt-mct)!: solve nonlinear isotropic creep`. The changelog marks it as breaking: the default `sigma_applied = 1.0` Pa is above yield at default parameters.

---

### Task 13: ITT-MCT schematic time units (spec item 13)

**Files:**
- Modify: `rheojax/models/itt_mct/schematic.py:90-110,930-985`, `rheojax/models/itt_mct/_kernels_diffrax.py` (`compute_adaptive_t_max`)
- Test: `tests/models/itt_mct/test_schematic.py`
- Docs: `docs/source/models/itt_mct/itt_mct_schematic.rst`

**Interfaces:**
- Consumes: the LAOS path of Task 10.
- Produces: `ITTMCTSchematic.initialize_prony_modes(t_max=1000.0, n_points=1000, use_diffrax=None)`, where `t_max` is now in units of `1/Gamma`.

- [ ] **Step 1: Write the failing test.** The equations hold time only as `Gamma*t`, so results must scale.

```python
@pytest.mark.parametrize("epsilon", [-0.1, 0.05])
@pytest.mark.parametrize("Gamma", [1e-3, 1e3, 1e5])
def test_moduli_depend_on_omega_over_gamma(epsilon, Gamma):
    x = np.geomspace(1e-2, 1e4, 13)
    def g(rate):
        m = ITTMCTSchematic(epsilon=epsilon)
        m.parameters.set_value("Gamma", rate)
        return m.predict(x * rate, test_mode="oscillation")
    np.testing.assert_allclose(g(Gamma), g(1.0), rtol=1e-6)
```

  Add the same check for `flow_curve` (rates `x*Gamma`), `startup` (`gamma_dot = Gamma`, times `x/Gamma`) and `relaxation` (`gamma_pre = 0.05`), with `x` from 1e-2 to 1e2 and `rtol=1e-4`. Add recorded `dfd0297a` values at `Gamma = 1` for all four (`rtol=1e-10`): they must not move. Check `compute_complex_modulus_from_correlator` against the Maxwell limit, `phi = exp(-t)` giving `G* = G_inf*i*w/(i*w + 2)`, within 1e-4 of `|G*|`.

- [ ] **Step 2: Run** `uv run pytest tests/models/itt_mct/test_schematic.py -k "omega_over_gamma"`. Expected: FAIL. At `Gamma = 1000`, `G'` is up to 50 times too large at low frequency, and relaxation is wrong by more than 1e4.
- [ ] **Step 3: Implement.** The stored modes and the time grids are fixed in seconds. Override `initialize_prony_modes` in the schematic class: solve the correlator and fit the modes with `Gamma = 1`, then divide `_prony_times` by `Gamma`. Pass the rate as an argument instead of changing the parameter, and keep `_prony_warm_start` in units of `1/Gamma`. In `_predict_oscillation` use `np.logspace(-4, log10(max(100*Gamma/omega_min, 1e3)), 2000)/Gamma`. In `_default_steady_state_t_max` and `compute_adaptive_t_max` divide both limits by `Gamma`. Scale the grid of the LAOS path of Task 10 in the same way. `test_default_t_max_respects_lower_bound` pins 10 s at `Gamma = 1000`; it becomes `10/Gamma = 0.01`, so the expected value is the unclipped 0.05. The isotropic model keeps the base method.
- [ ] **Step 4: Run** `uv run pytest tests/models/itt_mct`. Expected: PASS.
- [ ] **Step 5: Close the task.** Pattern: `Gamma|seconds|t_max`. The changelog says that results move for `Gamma` other than 1. Subject: `fix(itt-mct): scale schematic times with Gamma`.

---

### Task 14: Keep the previous fit when a refit fails (spec item 14)

**Files:**
- Modify: `rheojax/core/base.py:636-680`, `rheojax/core/fit_orchestrator.py:192-215`
- Test: `tests/core/test_failed_refit.py` (new)
- Docs: `docs/source/user_guide/04_practical_guides/modular_api.rst`

**Interfaces:**
- Produces: `BaseModel._fit_state_restorer() -> Callable[[], None]`.

- [ ] **Step 1: Write the failing test.** For every registered model and every protocol it accepts, make the optimizer raise (monkeypatch `nlsq_optimize` and `nlsq_curve_fit` in the model's module and in `rheojax.utils.optimization`), call `fit`, and compare the model's attributes and each parameter's value and bounds with those before the call. Add, on Maxwell and DMT: fit once, make a refit with other data fail, and require the same `X_data`, `_test_mode`, `fitted_`, default prediction and Bayesian fit reference as before; the same with `return_result=True`, which returns an unsuccessful `FitResult`; and a first fit that fails, which leaves the model unfitted with its initial values.
- [ ] **Step 2: Run** `uv run pytest tests/core/test_failed_refit.py`. Expected: FAIL. The prototype found changed state in 204 of 286 forced failures.
- [ ] **Step 3: Implement.** At the start of `BaseModel.fit`, before it writes anything, take a shallow copy of `__dict__` (copying `dict`, `list` and `set` values one level) and of every slot of every parameter. Restore them in place, so that the `ParameterSet` and its `Parameter` objects keep their identity. Restore on any exception, `KeyboardInterrupt` included, and when `_fit` failed under `return_result=True`. Mark that case explicitly in the two handlers of the orchestrator: an unsuccessful result built after a good fit (`fit_orchestrator.py:609`) must not roll back. Large arrays are not copied; a model that changes a stored array in place would escape this, and the test over all models would show it.
- [ ] **Step 4: Remove what this replaces.** The parameter restore in the ITT creep fit (Task 12) and the ordering rule for `_sigma_applied` and `_creep_lam_init` in the DMT creep fit (Task 5) are then redundant. Delete them if their tests still pass.
- [ ] **Step 5: Run** `uv run pytest tests/core tests/models/dmt tests/models/itt_mct`. Expected: PASS. With the prototype, 1431 existing core and ITT-MCT tests passed.
- [ ] **Step 6: Close the task.** Pattern: `failed fit|refit`. Subject: `fix(core): keep the last fit when a refit fails`.

---

### Task 15: Final verification

- [ ] **Step 1: Run the full suite**: `uv run pytest`. Expected: no failure that is absent on `dfd0297a`. Record both results.
- [ ] **Step 2: Run** `uv run ruff check .`, `uv run mypy rheojax` and `uv run sphinx-build docs/source docs/_build`. Expected: no new errors or warnings.
- [ ] **Step 3: Prove the tests.** For each task, run its new tests against `dfd0297a` code in a temporary worktree. Expected: at least one test that states the defect fails there for its assertion, not for a missing name. Tests of new helpers cannot run there, and invariant tests ("does not move", recorded references, creep sign symmetry) are expected to pass; list each with its result in the task's commit body. Task 1 changes a signature, so its tests cannot run on the base; evaluate `vlb_dissipation(3, 1, 1, G0, k_d)` there instead and record that it is not the correct `(2/3)*G0*k_d`.
- [ ] **Step 4: Read `CHANGELOG.md`** `[Unreleased]`: 15 entries, with SPP `G_cage` and isotropic creep marked as breaking.
- [ ] **Step 5: Run** `graphify update .` with the Gemini keys unset, and leave its output uncommitted for the maintainer.

## Risks

- **HL fit cost.** Long records may be slower. Task 9 Step 7 measures this and gives the fallback.
- **HL kink at `alpha = 0.5`.** The resting state changes form there, so a transient fit that crosses it can stall. This was approved in the spec and is documented.
- **SPP output type.** Code that indexes `G_cage` breaks. The changelog names `G_apparent` as the replacement.
- **Prototype numbers** come from throwaway scripts at default-like parameters. The tests in each task are the authority.

## Open questions

None that block the work. Left alone, each needing its own issue:

- Schematic ITT-MCT creep at `Gamma` above 1. The rate law `sigma_0/(G_inf*Phi**2)` (`_kernels.py`, `f12_volterra_creep_rhs`) is a strain divided by an implied 1 s, so creep does not scale with `Gamma`: 78% off at `Gamma = 1e3`. This is the equation, not a grid, and `Gamma <= 1` is unaffected.
- `update_structure_factor` silently ignores a call that passes only one of `k_data` and `sk_data`.
