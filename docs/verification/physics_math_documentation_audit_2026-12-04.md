# RheoJAX documentation physics and mathematics review

The initial review on 2026-12-04 used a working tree based on `a9e90579`
(RheoJAX 0.7.1). It included existing source and test changes, including
Saramito, Prony conversion, spectrum inversion, Mittag-Leffler evaluation,
and SPP kernels. The main findings below preserve the initial observations
and reproduction inputs. Line references in that historical account are
baseline locations and can move during remediation.

## Remediation and independent review

Codex (Herdr `t2c`) implemented the initial patch set while Claude (Herdr
`t2f`) reviewed the report and reproduced the findings. Their probes
spanned both sides of the live changes.

| Finding | Current disposition and evidence |
| --- | --- |
| Fractional Maxwell Liquid flow | At the baseline, ordinary array prediction and `model_function` could return the relaxation kernel in flow mode. Fit and `RheoData` prediction were already rejecting that usage. Flow is now absent from registration and explicitly rejected in array prediction and `model_function`. Regressions cover the registry, both prediction paths, fit and the direct model function. |
| Spectrum and Prony units | Both transforms now convert tagged modulus units while preserving both complex components. Spectrum inversion also normalizes Hz to rad/s. Its regression compares equivalent Hz/kPa and rad/s/Pa input on a shared physical spectrum. Claude independently observed a peak at 1.0914 s for both axes after the patch. The focused Prony suite passed all 17 tests, including the conversion regression. |
| ITT-MCT signed flow | A closed-form Gaussian integral now uses the same Prony modes as the other linear-response paths. Claude reproduced odd stress and matched independent quadrature to a relative difference below $8\times10^{-15}$ in the tested cases. Exactly zero returns zero by convention and the glass retains two nonzero one-sided yield limits. The updated isotropic suite passed all 37 tests, including independent quadrature regressions for liquid and glass. |
| Joint Maxwell fitting and transform conventions | The historical joint objective used only modulus magnitude, so the reversed magnitude trend was the operative error in its fit. The printed law separately had a negative loss. The revised guide uses both real components and a modulus-normalized relaxation block. The fundamentals page now includes the equilibrium contribution in both transform directions. |
| GMM, Bingham, SRFS and LVE | GMM now broadcasts branch viscosity and warns for a concrete positive equilibrium modulus in both prediction routes. Nine steady-shear tests and four focused Bayesian tests passed. Bingham now agrees with stress divided by absolute rate above the cutoff. The SRFS GUI service supplies SGR parameters and requests the shift-factor tuple. LVE envelope results explicitly carry seconds and Pa. The Bingham, GUI service and LVE run passed all 40 tests. |
| Governing equations | Applied equation corrections in the classical Zener and Maxwell, fractional Maxwell and Zener, fractional Burgers, Bingham, Carreau, Cross, Giesekus, ITT-MCT, SGR, Fluidity–Saramito, HVM/HVNM, Cates, TNT FENE-P, scalar EPM and VLB handbooks. The advanced guides and historical VLB verification page were updated at the affected equations. Treat repeated handbook claims and remaining family checks as open unless individually verified. |
| TNT creep solver | The working tree already included an implicit Kvaerno5 solver for the stiff stress constraint in Cates and single-mode TNT. Claude reproduced nonfinite Cates creep at zero solvent viscosity on HEAD and finite creep with the solver change. At 0.5 Pa·s, the two creep predictions differed by about $7.2\times10^{-7}$ in the reviewer’s comparison. Codex reran all three existing zero- and small-solvent-viscosity regression cases and they passed. |
| Public transform handbooks | Updated the detailed pages, overview and API coverage for FFT, OWChirp, SPP, SRFS, MutationNumber, Mastercurve and SmoothDerivative. The pages retain operator choices, parameter defaults, result contracts and practical checks. The transform suite passed all 212 tests before the final Prony update. The Tikhonov example recovered peaks at 0.103 and 9.163 s for exact 0.1 and 10 s modes, with relative residual $3.70\times 10^{-4}$. MaxEnt fidelity remains a limitation to characterize. |

Claude and Codex agreed after four Herdr review rounds on the independently
reproduced findings and the items still open. Claude ran 90 multimode tests,
51 Bingham, GUI and LVE tests, and 96 focused ITT-MCT, FML, spectrum and LVE
tests. These runs overlap other counts in this report. Codex executed eight
standalone Sphinx examples, including a joint Maxwell fit and synthetic
Mastercurve, and parsed all README Python blocks. In the fourth round,
Claude independently verified Prony conversion units, the Cates SAOS and
cessation laws, the scalar EPM kernel, and the VLB steady-extension floor.
The combined Prony transform and utility run passed 38 tests. The full
transform suite and eight standalone Sphinx examples were run by Codex.

The post-remediation clean Sphinx build processed all 187 source files,
exited zero and produced an empty warning log. Codex ran the combined
ITT-MCT isotropic, spectrum and Prony suites again after expanding the
quadrature and unit-compatibility tests. All 75 passed. Separate synthetic
examples exercised the modular FFT chain and inverse, the SGR CSV and
viscosity-to-stress contracts, and the WLF pipeline's Kelvin reference.

The independent baseline check also reproduced negative loss for the
inadmissible FMM order pair and negative storage for the inadmissible
Fractional Jeffreys viscosity ratio. The current handbook communicates the
physical domain. Coupled optimizer and prior enforcement, the fractional
structure time convention, and the inert HVNM diffusion activation energy
remain open implementation decisions. Their regression requirements appear
in the plan below.

*The open-item list that follows is the state after round four. The [closeout of 2026-12-05](#closeout-2026-12-05) records the later dispositions.*

Open items include end-to-end Hz/rad/s and response-quantity checks across
I/O paths, the README capability matrix, per-model Bayesian support, API
drift in the modular, pipeline and SGR guides, MaxEnt peak fidelity, and
the family and protocol checks marked below. The README's obsolete
`auto_read` and `LatticeEPM(yielding_mode=...)` calls were present at the
baseline and replaced during remediation. Their data-dependent examples
still require execution. Graphify outputs were refreshed per repository
instructions and should be reviewed independently of the scientific diff.

## Closeout (2026-12-05)

Branch `worktree-audit-remediation-t2f` (commits `37548670` to `09a0a2a3`, on top of baseline
`261a7b3d`). Claude (`t2f`) implemented each tranche and verified every reviewer finding
against the code before changing anything; Codex (`t2c`) reviewed each tranche read-only. The
review rounds S4 to S12 ended with agreement on the code changes (S10j) and on all 127 sweep
classifications (S12); the S12 documentation requests are met by this section and the sweep page.

### Dispositions of the items left open after round four

| Open item | Disposition | Evidence |
| --- | --- | --- |
| End-to-end Hz/rad/s checks | `BaseModel.fit` and `predict` convert Hz-tagged `RheoData` to rad/s; the four fractional models that override `predict` do the same; `Pipeline.predict` keeps the source axis. Raw-array entry points carry no units: `utils.compare_models` now states that rad/s is required, and the GUI and CLI raw-array paths do no Hz conversion (documented, not changed). | `969d32e5`, `5809dedf`, `33ca899e`; `tests/core/test_hz_boundaries.py` |
| README capability matrix and examples | Protocol matrix rebuilt from the registry; undeclared `test_mode` is rejected in `predict`; README examples revised (STZ, DMT, SGR x < 1). | `22767d6e`, `1c21da20`, `f0fd5eef`, `cd29a6bc`, `695a445b`; README SGR numbers are stated for x = 0.8 |
| Per-model Bayesian support | Characterized, not fixed: a smoke sweep of 127 model/protocol cells found 98 completed, 8 unavailable, 1 default prediction failed, 13 not probed, 7 timed out. No universal Bayesian claim is made. | [Bayesian support sweep](bayesian_support_sweep_2026-12-05.md), probe `bayesian_support_sweep_probe.py`; S11 and S12 agreed |
| API drift in modular, pipeline and SGR guides | SGR guide and recipes scoped to equilibrium theory and the capped surrogate branches; pipeline predict axis fixed. The modular-guide drift was not re-verified in this closeout. | `95e9bfab`, `5a6aba1f`, `33ca899e` |
| MaxEnt peak fidelity | Characterized only: a misfit warning, normalized by the fitted target and skipped for a pure plateau. The inversion itself is unchanged. | `fdf1c947`, `4fa07455`, `c73cb4fa` |
| Passive-domain checks (FMM, FZLL, Jeffreys) | Flagged as advisory; not enforced in optimizer or priors. Exact Jeffreys creep transform now inverted. | `2fa92bf8`, `421ee200`, `c937c1e7` |
| HVNM diffusion activation energy | Marked reserved and unidentifiable; a test pins that predictions ignore it. | `cc169c8c`, `a458336f` |
| FIKH memory term | L1 weights and substep count corrected; docs no longer describe unsupported recipes. | `33d555b8`, `05086d1a`, `910c0b29` |
| TNT FENE-P, tensorial EPM, nonlocal fluidity, Saramito, SGR GENERIC, DMT, STZ handbooks | Rewritten or scoped against independently derived limits; behavior fixes where the code contradicted its contract (DMT axes, aliases and fit-state rollback including the structured `FitResult(success=False)` path; STZ harmonics NaN contract; Saramito `eta_s` in the flow curve). | `400b5a32` to `c3225350`; tests under `tests/models/dmt`, `tests/models/stz`, `tests/models/fluidity`, `tests/utils/test_epm_tensorial_limitations.py` |

### Evidence at closeout

- Strict Sphinx (`-E -b html -W --keep-going`) exited 0 with an empty warning log after the last
  documentation change.
- Historical, at the original closeout (before the merge with `origin/main`):
  125 tests passed across the DMT directory, STZ kwargs, Saramito flow-curve closure, nonlocal
  fluidity, tensorial EPM limits and Hz boundaries. The full repository suite was not re-run at
  closeout. One failure that predates this work and is unrelated:
  `tests/gui/test_visual_regression.py::TestArvizCanvasVisual::test_arviz_canvas_plot_type_renders[rank]`
  (image size mismatch).
- Merge status. `origin/main` (`a27e97d1`, seven commits after the merge base `a9e90579`; the audit
  baseline `261a7b3d` is on the audit side and is not an ancestor of `a27e97d1`) was merged
  into this branch (`ddc80aa9`); wording and test fallout were then corrected (`dcdbedf0`,
  `0b7fd92e` and later). Main changed the SGR oscillation, relaxation and creep kernels,
  DMT time-axis handling, the STZ solver and the frequency-to-time pipeline (now a Prony
  fit, about 3 percent of G0 on the Maxwell example). Statements below that the merge
  made false are marked. Verification on the merged tree is partial: targeted groups
  (core guard, pipeline, DMT, STZ, SGR) pass, and a full run was stopped by host memory
  pressure before completing.

### Remaining defects and limits (not fixed)

- **DMT structured results.** For a valid start-up fit, `FitResult.fitted_curve` can be wrong:
  `build_fit_result` calls `predict(X)` without the resolved protocol and DMT defaults to
  `flow_curve` (2855.60 Pa discrepancy on exact synthetic data, found by `t2c`). (Fixed at the merge: DMT LAOS
  `model_function` now honours explicit `gamma_0`/`omega` on an unfitted instance.)
- **Saramito.** The public `flow_curve` closure disagrees with the long-time stress of the
  start-up ODE (documented and pinned by a test); start-up, creep and relaxation ignore `eta_s`.
- **Bayesian support.** ITT-MCT (both variants) is unsupported by design; `dmt_nonlocal` flow curve
  lacks `model_function`; `vlb_nonlocal` flow curve has no array `predict`; `stz_conventional`
  relaxation failed at its default `tau0` in the sweep (historical: main's solver fix makes the
  default relaxation prediction finite). Seven cells did not finish in 900 s; 13 were not probed.
  Start-up, creep and LAOS were not swept.
- **Models and physics.** The earlier claim that STZ standard and full start-up fails at large
  rates did not reproduce after the merge at the rates checked (state the failing rate and axis if
  a narrower failure remains); start-up predictions measure elapsed time from zero, so
  `t[0] > 0` is already post-onset (the shared convention is the origin `min(t[0], 0)`);
  tensorial EPM keeps a simplified propagator (documented); the nonlocal fluidity model cannot
  produce banding in its public protocols; FIKH creep gives NaN at 2000 Pa; the FIKH implicit solver and the time-unit covariance of its LAOS and
  thermal paths are unaudited or untested (explicit isothermal start-up covariance, including
  a nonuniform grid, is covered by `tests/models/fikh/test_time_convention.py`); Prony-retardation creep models share a
  short-time weakness; `mittag_leffler_e2` is inaccurate at beta = 2; HVNM and FZSL NUTS tests
  are load-sensitive.
- **GUI, CLI and API.** Mastercurve Auto Shift casts complex ordinates to real; the Fit Visualize overlay
  draws real and imaginary traces separately (a different view may still drop the imaginary part;
  the failing view and fixture were not identified); the Derivative Padding Mode and Validate Window controls have no effect;
  the spectrum-inversion GCV tooltip holds only for Tikhonov; `BaseModel.score` is inconsistent
  for (N, 2) predictions; the objective's component-wise relative weighting can still be fragile under
  additive noise (main added a per-component floor for `normalize=True` when the sampling and
  detector gates identify additive noise; other weighting modes and gate misses are unchanged).
- **Conventions and docs.** Start-up predictions (DMT, STZ, TNT) take the origin `min(t[0], 0)`:
  the first output is 0 whenever `t[0] <= 0`, and a positive `t[0]` is elapsed time since onset
  (at `gamma_dot=2` the stress at 0.1 s is 19.96 Pa for DMT Local, 4,847 Pa for STZ Conventional
  and 190.33 Pa for TNT Single Mode). Casson is still mentioned in
  `herschel_bulkley.rst`, `bingham.rst` and `data_formats.rst`.

The audit checked the documentation claims against constitutive equations, dimensions, limiting cases, package entry points, selected numerical examples, and literature. A confirmed documentation error can coexist with a correct kernel. An implementation difference can also represent a valid approximation whose scope and consequences need to be documented. P0 flags a wrong observable, a material reversal of an equation or limit, or a prediction users could mistake for the physical result. P1 flags discrepancies that affect model choice, parameter interpretation, or reproducibility. P2 covers presentation, terminology, and maintenance.

## Initial high-priority findings

| Finding | User impact |
| --- | --- |
| [Maxwell joint fitting](#c1--maxwell-joint-fitting-uses-the-wrong-complex-response-p0) | The guide's formula reverses the frequency dependence and gives negative loss. |
| [Linear and fractional models](#p0-implementation-and-constitutive-discrepancies) | Fractional Maxwell Liquid returns relaxation modulus in its flow mode. Other allowed parameter combinations yield nonpassive storage or loss. |
| [ITT-MCT isotropic](#itt-mct-isotropic-p0) | The baseline gave positive stress at negative imposed shear and an artificial cliff at a small positive rate. |
| [Spectrum inversion](#tr-08-p0--spectrum-inversion-misreads-a-frequency-axis-tagged-in-hz) | The baseline shifted the recovered relaxation peak by about 2π when an equivalent frequency axis was expressed in Hz. |
| [FFT, OWChirp, SPP and Mutation Number](#transform-handbook-and-user-facing-transform-workflows) | Several transform pages equate distinct observables or promise outputs the public operations do not provide. |

The [correction and re-check plan](#correction-and-re-check-plan) lists dependencies, acceptance evidence, and the order for propagating fixes across Sphinx, README and the package.

## README and cross-cutting Sphinx findings

### C1 — Maxwell joint fitting uses the wrong complex response (P0)

**Status.** Fixed in the guide. The standalone joint-fit example ran successfully.

The baseline Maxwell expression is at line 179 of the original guide.

[Multi-technique fitting](../source/user_guide/03_advanced_topics/multi_technique_fitting.rst) uses `G_s / (1 + 1j * omega * tau)` as the Maxwell complex modulus. Under the documented convention $G^*=G'+iG''$, with $\tau=\eta/G_0$, the causal relaxation kernel gives $G^*=G_0 i\omega\tau/(1+i\omega\tau)$. The printed expression has a negative loss component and decays from $G_0$ to zero in magnitude. The public model grows from zero to $G_0$ in magnitude. At $G_0=100$ Pa and $\tau=1$ s, the model gives $0.0100+0.9999i$ Pa at 0.01 rad/s and $99.9900+0.9999i$ Pa at 100 rad/s. The guide gives $99.9900-0.9999i$ and $0.0100-0.9999i$ Pa respectively. [Maxwell oscillator](../../rheojax/models/classical/maxwell.py#L457)

Rebuild the worked objective with pure prediction functions and the real parameter names `G0` and `eta`. Set the test mode explicitly at each prediction. Use $G(t)$ for measured relaxation modulus and $\gamma_0G(t)$ for step-strain stress. Stack real and imaginary SAOS residuals when both channels were measured, and scale each channel by its uncertainty or a declared fixed reference scale before combining residuals. Dividing by dataset size balances point counts and leaves any unit or scale imbalance intact. In the weighted example, summing the square of a complex residual can produce a complex cost. Recheck by recovering known $G_0,\eta$ from synthetic relaxation and SAOS data, then withholding one protocol and comparing the prediction to its independent forward expression. Apply the same corrections to the later examples on shared parameters, validation and weighted fitting. [Weighted example](../source/user_guide/03_advanced_topics/multi_technique_fitting.rst)

### C2 — Distinguish a callable flow path from a finite steady state (P0)

**Status.** GMM dispatch and documentation corrected. Zener retains the documented branch result. The full README capability matrix is open.

The README matrix labels both Zener and Generalized Maxwell as Newtonian. For constant shear rate $\dot\gamma$, a solid with $G_e>0$ has $\sigma(t)=\dot\gamma[G_et+\sum_iG_i\tau_i(1-e^{-t/\tau_i})]$. Its stress grows without bound. With $G_e=0$ the viscosity tends to $\sum_iG_i\tau_i$. Zener's flow path returns the Maxwell-branch stress and logs a warning for sufficiently large $G_e/G_m$. Generalized Maxwell returns the branch viscosity and warns for positive $G_\infty$. Identify that return explicitly as a branch result and state its units. The matrix can represent the liquid limit as a conditional capability. Generalized Maxwell startup returns $\eta^+(t)=\sigma(t)/\dot\gamma$ in Pa·s. Verify all other capability cells against the registry **and** a public-path check of the returned physical quantity, excitation, and valid parameter limit. Include the missing Carreau–Yasuda row and distinguish SPP amplitude-sweep fitting from raw LAOS waveform prediction. [README matrix](../../README.md#L25) · [Zener flow branch](../../rheojax/models/classical/zener.py#L153) · [Generalized Maxwell flow branch](../../rheojax/models/multimode/generalized_maxwell.py#L2114) · [Generalized Maxwell startup](../../rheojax/models/multimode/generalized_maxwell.py#L2291)

### C3 — Repair the transform and fitting examples in the README (P0/P1)

**Status.** Listed snippets revised and all README Python blocks parse. Examples requiring data and broader API validation remain open.

| Location | Observed behavior | Proposed correction and acceptance example |
| --- | --- | --- |
| [FFT](../../README.md#L423) | One real input signal yields a magnitude spectrum by default. A sampled 2 Hz sinusoid peaks at 2 Hz and `get_characteristic_time` returns 0.5 s. A single spectral peak is an oscillation period, with relaxation time requiring a separate physical model. | Use a synthetic time-domain sinusoid, label the x axis Hz, and name the returned time as period. Link to a distinct relaxation-to-modulus method where appropriate. |
| [Mutation Number](../../README.md#L441) | Each of $G(t)=G_e+500e^{-t/2}$ Pa with $G_e=0,10,1000$ Pa gives approximately 1 once the plateau is removed. A pure spring gives 0 via a special branch. The score therefore cannot rank the liquid/solid character of mixed responses. | Use a relaxation-specific input and describe the plateau-subtracted moment ratio, its window dependence and the pure-spring branch. Link to the transform finding for the terminology conflict. |
| [SRFS](../../README.md#L496) | `auto_shift=True` without `x,tau0` raises `NotImplementedError`. `return_shifts=True` is required to unpack the shifted curve and factors. `detect_shear_banding` accepts rate and stress arrays and returns a flag plus diagnostic data. | Demonstrate a frequency sweep at each imposed rate amplitude, the explicit SGR parameters, and the return flag. Call the slope diagnostic on a separate constitutive flow curve and describe it as screening for a decreasing branch. |
| [SPP](../../README.md#L581) | The default path performs Fourier analysis. A synthetic sinusoidal stress yields a `RheoData` and the fitted transform exposes `G_cage`, `sigma_sy` and `sigma_dy` through `get_results()`. The returned object lacks the illustrated attributes. | Label the Fourier and optional numerical paths. Exercise the public method on one sampled LAOS waveform, then feed amplitude-sweep yield observables with their units to the appropriate model path. |
| [Fluidity snippet](../../README.md#L511) | AST parsing fails at the assignment to the Python keyword `nonlocal` on line 525. The listed parameters need comparison with the parameter set. | Rename the variable and validate construction, parameter names, input units and profile output against the public model. |
| [Basic/Bayesian Maxwell snippets](../../README.md#L272) | The first point is at $t=\tau=0.01$ s and there are only six points at $t\le 3\tau$. The fitting example has unseeded noise. A pipeline example passes `stress` as y without normalizing by imposed strain. | Seed the RNG, sample both sides of $\tau$, and use a declared unit step or normalized $G(t)$. Validate recovery and use explicit protocol metadata. Treat demonstration MCMC draws separately from convergence claims. |

### C4 — Correct linear-response transform conventions and experimental scope (P1)

**Status.** Transform equations corrected and independently re-derived. Experimental guidance and repeated claims remain open for recheck.

[Test modes](../source/user_guide/01_fundamentals/test_modes.rst#L401) swaps the headings for forward and inverse transforms. Its ordinary sine/cosine integrals omit the equilibrium contribution for a solid. With $G_r(t)=G(t)-G_e$, the causal convention is $G^*(\omega)=G_e+i\omega\int_0^\infty G_r(t)e^{-i\omega t}\,dt$ when the transient is integrable. Then $G'=G_e+\omega\int G_r\sin(\omega t)\,dt$ and $G''=\omega\int G_r\cos(\omega t)\,dt$. The inverse cosine formula reconstructs $G_r$ from $G''/\omega$ under the corresponding convergence conditions. Add $G_e$ to recover the whole kernel. For ideal dashpots or long power-law tails, state the distributional or Abel-limit interpretation and domain. With zero prehistory, Laplace-transforming the stress–strain convolutions gives $\widetilde G\widetilde J=1/s^2$, which the page states correctly. Cross-protocol prediction also requires the same material state, a linear regime, and a model or regularized transform with adequate bandwidth. The recovered function outside the measured window is sensitive to the assumed model and extrapolation. [Linear response conventions](https://pubs.aip.org/DocumentLibrary/files/publications/jor/SOR_nomenclature_2018.pdf) · [Interconversion study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7765810/)

Check the formulas with $G(t)=20+100e^{-t}$ Pa. Numerical quadrature of the transient reconstructs $G'=20+100\omega^2/(1+\omega^2)$ and $G''=100\omega/(1+\omega^2)$. Include pure spring and single exponential tests. Also update the test-modes page to choose small step amplitudes and rise times relative to the actual material and instrument bandwidth. A fixed 1% or 0.01 s is a heuristic. Startup overshoot alone does not identify thixotropy. Ensure raw waveform LAOS and amplitude-sweep observables have distinct examples and metadata.

### C5 — Qualify material classification and single-time formulas (P1)

**Status.** Core classification corrections independently checked. Repeated parameter and design guidance remains open.

[Material classification](../source/user_guide/01_fundamentals/material_classification.rst#L155) claims $G'>G''$ everywhere for viscoelastic solids and suggests both moduli always rise at high frequencies. For a Zener solid with $G_e/G_m=0.05$ and $\omega\tau=0.2$, $G'/G''=0.46$ despite a nonzero equilibrium modulus. For a Maxwell liquid, $G''$ decreases beyond its peak. Classify using the low-frequency equilibrium modulus, terminal scaling when the relevant spectral moments exist, creep/relaxation corroboration, and the bandwidth of the experiment. Distinguish critical-gel scaling (same exponent and frequency-independent $\tan\delta=\tan(\pi\alpha/2)$) from a generic gel with a finite equilibrium plateau. Equality of the moduli for an ideal critical gel occurs at $\alpha=1/2$. [Critical gel scaling](https://pubs.acs.org/doi/10.1021/acsomega.5c09864)

[Parameter interpretation](../source/user_guide/01_fundamentals/parameter_interpretation.rst#L214) and the [glossary](../source/user_guide/05_appendices/glossary.rst#L73) should scope $\tau=1/\omega_c$ to a single Maxwell mode or an explicitly identified crossover convention. Distinguish $\tan\delta$ as a frequency-dependent ratio from a material classification. In [experimental design](../source/user_guide/05_appendices/experimental_design.rst) and [model selection](../source/user_guide/02_model_usage/model_selection.rst), present time-scale, yield, and model-choice signatures as screening and require cross-protocol evidence where the screening is ambiguous.

### C6 — Make frequency and response quantity explicit at I/O boundaries (P1)

**Status.** Open. Spectrum and Prony have targeted unit tests. Pipeline, reader and model paths still need separate checks.

The [Pipeline API](../source/user_guide/04_practical_guides/pipeline_api.rst#L94) constructs a frequency-domain `RheoData` in Hz and shows it as model-ready, while the Maxwell kernel uses the numeric array as rad/s. [Modular API](../source/user_guide/04_practical_guides/modular_api.rst#L206) similarly says Hz or rad/s. Mode detection recognizes both labels and can classify either as oscillation. Programmatic arrays require explicit conversion ($\omega=2\pi f$) at the relevant entry point, while individual readers and tools may convert units on input. Verify each documented path separately. For example, a Maxwell crossover at 1 Hz corresponds to $\tau=1/(2\pi)$ s, while passing the same numeric array as though it were rad/s gives $\tau=1$ s. Use complex $G'+iG''$ plus Pa for standard SAOS, and label magnitude-only data explicitly. Apply the convention alongside stress-versus-viscosity, compliance-versus-strain, and modulus-versus-stress labeling in quickstarts, TRIOS/CSV guides, plotting and the model matrix. [Mode detection](../../rheojax/core/test_modes.py#L232) · [Reader conversion map](../../rheojax/io/readers/_utils.py#L791)

### C7 — Resolve regime, inventory and statistical claims (P1/P2)

**Status.** SGR regimes independently verified. Inventory reconciliation and per-model Bayesian support remain open.

- **SGR.** In the README's conventional SGR example, use $x>2$ for finite *zero-shear* Newtonian viscosity in the canonical exponential-trap model. $x=2$ is marginal with divergent zero-shear viscosity, and $x=1$ is also a boundary case. State $x$ as dimensionless effective noise temperature and separate implementation bounds from the theoretical regimes. For $2<x<3$, the canonical storage modulus retains anomalous low-frequency scaling. [README SGR example](../../README.md#L446) · [Sollich, steady flow and linear-response regimes](https://arxiv.org/abs/cond-mat/9712001)
- **Model inventory.** The runtime registry returned 59 model names, 53 distinct model classes and 11 transforms. The 53 count agrees with a class-based convention. Document aliases and variants explicitly. The README flow table names five models while the feature list counts six. Compare registration, imports, family handbook pages and example coverage. Generate or reconcile repeated statements in the landing page, model summary, model families, model inventory, API reference, developer architecture and README. Check Bayesian support by model/protocol at the public fit path before making universal fit claims. [Registry](../../rheojax/core/registry.py#L667) · [Family guide](../source/user_guide/02_model_usage/model_families.rst)
- **Heuristics and inference.** The README compatibility example calls the output “90% confidence.” The classifier assigns heuristic scores by branch. Describe this as screening, with ambiguity for finite windows and the fractional-to-integer limit. The Bayesian guide's “acceptable” 1.01–1.05 range conflicts with its later diagnostic example and checklist. Document rank-normalized split R-hat, bulk and tail ESS, divergences, chain counts, and predictive checks as diagnostics. Supply a deterministic tiny smoke example and a separate meaningful convergence example. [Compatibility classification](../../rheojax/utils/compatibility.py#L436) · [Bayesian guide](../source/user_guide/03_advanced_topics/bayesian_inference.rst#L421) · [Vehtari et al.](https://doi.org/10.1214/20-BA1221)

### C8 — Baseline transient-network shear has no cubic harmonic (P0)

**Status.** Fixed in the historical report and independently verified against the public simulation.

The historical [SAOS validity report](saos_validity_transient_networks.md#L62) assigns a shear third harmonic and a fundamental correction to homogeneous constant-rate VLB from the upper-convected derivative alone. At equilibrium $\mu_{yy}(0)=1$. The local simple-shear equations give $\dot\mu_{yy}=k_d(1-\mu_{yy})$, hence $\mu_{yy}=1$, and $\dot\mu_{xy}+k_d\mu_{xy}=\dot\gamma$. Shear stress is linear for any imposed amplitude in this model. The $2\dot\gamma\mu_{xy}$ term in the $xx$ equation generates a mean and second harmonic in $N_1$. Dependence of dissociation on stretch or force can feed amplitude back into shear stress and generate odd harmonics. Correct the historical report and any prose that treats the baseline label “LAOS” as evidence of nonlinear shear harmonics. Recheck by comparing $I_3/I_1$ across strain amplitudes and checking that the $N_1$ second harmonic scales as $\gamma_0^2$ with relaxed initial conditions. [VLB local LAOS implementation](../../rheojax/models/vlb/local.py#L708)

### C9 — Clarify getting-started input contracts and experimental defaults (P1)

**Status.** Open pending public-path and experimental-guidance rechecks.

The [first model fit](../source/user_guide/02_model_usage/getting_started.rst#L27) loads a stress column as $G(t)$. Require stress divided by the imposed step strain when the instrument exports stress. The same guide describes $[G',G'']$ as the complex modulus and requires an $N\times2$ input. The two columns represent the real and imaginary components, and the API also accepts a 1D complex array. Replace the toy data with a constitutively consistent Maxwell trace and verify both representations recover the same parameters. The steady-flow pitfall incorrectly claims Maxwell's rotation mode fails. It accepts steady shear and predicts stress as $\eta\dot\gamma$, so the actual problem in that snippet is handing it viscosity as the dependent quantity. [Maxwell model](../../rheojax/models/classical/maxwell.py#L488) · [Strain and modulus example](../source/user_guide/02_model_usage/getting_started.rst#L174)

In [Experimental Design](../source/user_guide/05_appendices/experimental_design.rst#L62), relate rise time to time scales being inferred and require consistency of pre-shear, recovery and measurement chronology in aging materials. Label the stated strain, time and rate windows as illustrative. Demonstrate a steady-state criterion that compares drift to uncertainty over a time span grounded in the material's kinetics. A 30 s viscosity plateau alone cannot establish steady state for slow structural evolution.

### C10 — Align advanced guides with the constitutive equations (P0/P1)

**Status.** Giesekus and schematic ITT-MCT independently checked. The rest of the advanced guide changes require independent recheck.

| Guide | Confirmed issue and recheck |
| --- | --- |
| [Constitutive ODE Models](../source/user_guide/03_advanced_topics/constitutive_ode_models.rst#L120) | The Giesekus quadratic term is inside the time multiplier as $\lambda(\alpha/G)\boldsymbol\tau^2$, with units Pa·s. Write $\boldsymbol\tau+\lambda\overset{\nabla}{\boldsymbol\tau}+(\alpha/G)\boldsymbol\tau\cdot\boldsymbol\tau=2\eta_p\mathbf D$ and add the Newtonian solvent separately. At the same parameter table replace `G, lambda_1` with the actual single-mode parameter names. The Saramito branch at line 394 repeats the rate-versus-inverse-viscosity confusion and a different yield law. Retest the simple-shear component equations, zero-strain branch and units in each guide example. |
| [Vitrimer Models](../source/user_guide/03_advanced_topics/vitrimer_models.rst#L100) | The printed decoupled equations for the exchangeable and natural tensors drive both to zero at rest, where the equilibrium pair is isotropic and equal. Use equal and opposite exchange terms $k_{\rm BER}(\mu^E_{\rm nat}-\mu^E)$ and $k_{\rm BER}(\mu^E-\mu^E_{\rm nat})$ with affine transport on $\mu^E$. The factor of two applies to their difference under zero flow with constant rate. The D branch uses $k_{d,D}$ and an isotropic source. With $RT$, activation volume has units m³/mol. The stretch implementation uses $\cosh[V_{\rm act}G_E\sqrt{|\operatorname{tr}(\mu^E-\mu^E_{\rm nat})|/3}/(RT)]$ up to regularization, whereas the guide has a different exponential. Test equilibrium, differential-mode decay, and stress/stretch activation with dimensionless arguments. [HVM exchange and rate kernels](../../rheojax/models/hvm/_kernels.py#L100) |
| [Dense Suspensions and Glasses](../source/user_guide/03_advanced_topics/dense_suspensions_glasses.rst#L78) | The guide repeats $v_{2,c}=4$ for generic $F_{12}$, and the stress vertex shown as proportional to a single $\Phi$ differs from the schematic modulus's $\Phi^2$ term. Correct the boundary and define explicitly which correlator feeds the stress, where strain dependence enters and which damping closure is used. Document the isotropic implementation's surrogate scope before recommending quantitative hard-sphere inference. [Schematic model](../../rheojax/models/itt_mct/schematic.py#L374) |
| [Thixotropy and Yielding](../source/user_guide/03_advanced_topics/thixotropy_yielding.rst#L174) | A finite exponential viscosity at rest can produce apparent yield over a finite window. It gives zero steady shear stress as rate approaches zero when used alone. Use a signed yield closure for a finite intercept and distinguish apparent yield, steady constitutive instability and geometrically induced inhomogeneity. Diffusion regularizes heterogeneity. Formation of distinct bands requires a validated mechanism and boundary conditions. |
| [SGR Analysis](../source/user_guide/03_advanced_topics/sgr_analysis.rst#L119) | The low-frequency power-law phase relation in the equilibrium regime $1<x<2$ is consistent. Distinguish a model with an evolving noise-temperature law from conventional SGR, where the fitted $x$ can remain fixed as the trap population ages or is rejuvenated. Propagate the marginal $x=2$ correction to this guide and the model summary. [Sollich](https://arxiv.org/abs/cond-mat/9712001) |

### Cross-cutting coverage

The README definition, protocol matrix and scientific workflow blocks were reviewed for advertised quantities and major physical assumptions. The Sphinx fundamentals, model selection, fitting and appendices were checked where they repeat those claims. Existing verification pages under [Model Verification Reports](../source/verification/index.rst) are historical evidence for family investigations. Their summaries should explicitly state the version, covered variants, remaining exceptions and corrections since the initial check. Installation and hardware advice, independent calibration of experimental datasets, execution of all notebooks and any blanket performance claims lie outside the scientific verification reported here. Published exemplar material values, full Bayesian and GUI workflow execution, and theory-page formulas outside the specific derivations and checks cited below require further validation before any claim of complete scientific certification.

## Classical, fractional, multimode and empirical flow audit

Scope covers three classical model pages and index, eleven fractional pages and index, the Generalized Maxwell page, six empirical flow pages and index, and the corresponding claims in the handbook summary, model selection and parameter interpretation guides. Compared the current worktree, including the changed Prony and Mittag-Leffler helpers, against network algebra, dimensions, limits and selected CPU JAX probes. Paths below are relative to the repository. Purely mathematical endpoints are limits unless the implementation explicitly supports the endpoint.

### P0 implementation and constitutive discrepancies

**Status.** FML, GMM and Bingham dispatch fixes are verified. Passive fractional fits and priors remain open. Zener’s branch behavior is documented.

- **Fractional Maxwell Liquid flow protocol**. `docs/source/models/fractional/fractional_maxwell_liquid.rst:12,214` gives conflicting protocol lists. `rheojax/models/fractional/fractional_maxwell_liquid.py:53,550,594` advertises steady flow and computes the *relaxation modulus* with shear rate substituted for time on prediction/Bayesian paths. CPU `model_function` at rates (.1,1), Gm = τ = 1, α = .5 returned (.72357844,.42758358), agreeing with the independent `scipy.special.erfcx(sqrt(x))` relaxation expression. That has incompatible input and output units for steady stress. For 0 < α < 1, the relaxation tail is nonintegrable and η₀ diverges. Remove or explicitly reject the flow protocol consistently through the registry, fit, prediction and Bayesian dispatch. A separately specified finite-time startup response would require its own protocol and equation. Classical Maxwell at α = 1 has finite η₀ = Gm τ.
- **Order admissibility for two generalized series branches**. `fractional_maxwell_model.py:107–125,223–265` and `fractional_zener_ll.py:125–146,155–206` accept the orders independently. A physical two-springpot series branch in this notation requires 0 ≤ α−β < α ≤ 1. As ω → ∞ its phase is (α−β)π/2. CPU output for FMM c1 = τ = 1, α = .2 and β = .8 gave G″(1) = −.190983 Pa. Guide examples recommending α < β should be replaced. Define the accepted physical domain, decide backward compatibility for invalid stored fits, and test fit, prediction and Bayesian paths. The branchwise order rule is sufficient for FZLL even though the parallel branch may counteract a nonphysical series branch on a finite measurement window.
- **Fractional Jeffreys physical constraint**. `fractional_jeffreys.py:119–146,153–217,274–334` accepts η₂ > η₁ even though the documented passive dashpot/series network needs r = (η₂/η₁)^α ≤ 1. At η₁ = 1, η₂ = 2, α = .5, τ₁ = 1, a CPU probe gave G′(1) = −.0857864 Pa. The regular relaxation modulus is negative as well. Enforce or explicitly flag the class's passive domain consistently. Keep η₂ = η₁ as the Newtonian degeneracy and document its lack of identifiability for τ and α.
- **Steady flow in solid Zener and GMM**. `classical/zener.py:44–51,336–356` exposes the Maxwell-arm-only stress η γ̇, which omits growing stress Ge γ̇ t for Ge > 0. `multimode/generalized_maxwell.py:1959–1997,2094–2161` warns and returns the branch viscosity in public prediction, while its `model_function` path returns a branch viscosity without a positive-E∞ warning. It also returns a scalar on this path while ordinary prediction broadcasts over rates. Clarify the historical Zener branch approximation or reject total steady solid stress and align GMM fit/prediction/Bayesian contracts. For liquid GMM, η₀ = ΣGiτi and stress = γ̇ η₀ if stress is the requested physical quantity. Startup η⁺(t) = G∞t + ΣGiτi[1−exp(−t/τi)]. The LAOS path is the linear sinusoidal projection only, without nonlinear harmonics.
- **Yield models and stress/viscosity contract**. `flow/bingham.py:227–285` and `flow/herschel_bulkley.py:267–338` use |γ̇| > 10⁻⁹ s⁻¹ for the yielded numerical branch, zero stress magnitude otherwise, and a 10³⁰ Pa·s viscosity sentinel. At |γ̇| = 2×10⁻⁹, σy = 10 Pa, ηp = 1 Pa·s, Bingham predicts 10 Pa and ~3.33×10⁹ Pa·s instead of |σ|/|γ̇| ≈ 5×10⁹ Pa·s because the divisor also adds the cutoff. HB uses a safe divisor and gives the expected ratio above cutoff. Decide whether to align Bingham with HB via the same safe-divisor pattern and document cutoff and sentinel as numerical conventions. Across all six flow pages distinguish signed constitutive equations from API stress magnitudes. Power-law, Carreau, Carreau–Yasuda and Cross stress kernels also use absolute shear rate.

### P1 per-page governing equations and physical interpretation

The Laplace convention for LVE is M(s) = s L{G}(s), Ĵ(s) = 1/[s M(s)] and G*(ω) = M(iω) for zero prehistory (with the usual boundary limit). In particular Ĝ Ĵ = 1/s². Use this convention consistently and include distributional impulses where a dashpot contributes an instantaneous stress under ideal step strain. Use angle brackets or absolute magnitude consistently for rates and distinguish physical singularities from numerical floors. Reference baselines are [Mainardi and Spada, fractional creep and relaxation](https://arxiv.org/abs/1110.3400) and [Bonfanti et al., fractional viscoelasticity review](https://pubs.rsc.org/en/content/articlelanding/2020/sm/d0sm00354a).

#### Classical

- **`classical/maxwell.rst`**. Core G = G0 exp(−t/τ), J = 1/G0 + t/η and complex modulus agree with `classical/maxwell.py:422–508`. Lines 325, 577, 835–843 misstate recovery and alternatives. After a stress pulse of duration T Maxwell recovers σ0/G0 instantly and retains σ0T/η. Zener fully recovers and Burgers retains series-dashpot strain, so Burgers does not fix unbounded creep. At 728 replace the dispersion relation by G′(ω) = G∞ − (2/π) PV ∫₀∞ xG″(x)/(x²−ω²) dx under the page's sign convention, where G∞ in this formula is the finite high-frequency limit G′(ω→∞). Substituting the documented Maxwell modulus at ω = 0 gives G′(0) = 0 with the subtraction and G0 with the current printed relation. At 125, 294–296, 487, 498 and 854–856 label polymer scaling and Cox–Merz empirical, requiring matched chemistry/temperature and independent validation. Single-mode LVE cannot predict shear thinning from a fitted τ.
- **`classical/zener.rst`**. Replace the inverted creep retardation in lines 236–238, 317, 369–374, 857 and 940. For G0 = Ge + Gm, τ_rel = η/Gm and τ_ret = τ_rel G0/Ge > τ_rel, with η = τ_ret Ge Gm/G0. This follows from 229 and agrees with `classical/zener.py:278–300,373–389`. G″ peaks at ωτ_rel = 1, tanδ at ωτ_rel = sqrt(Ge/G0). Equality G′ = G″ need not occur (requires Gm/Ge ≥ 2+2sqrt(2)). Lines 539–578, 642–648, 736–747, 1002 and 1047–1050 confuse full recovery, instantaneous recoil and delayed fractions. After long creep the delayed component is Gm/(Ge+Gm) of total and recovery after full unloading tends to 100%. Update the comparison to FZSS at 1075–1081 to a permanent spring plus one fractional Maxwell arm, with α = 1 as the classical limit. At 166–177 vs 385–389, 567 and 630–636 choose and state a network convention for Mc and use consistent units. The given ρ = 965 kg/m³, T = 298 K, Ge = 50 kPa give 23.9 kg/mol under the explicit half-factor or 47.8 kg/mol under the displayed affine formula without it. Both can describe different definitions of network densities. Verify source and material assumptions before expressing a crosslink density as chemical composition.
- **`classical/springpot.rst`**. Core t^−α, t^α and constant-phase formulas agree with `classical/springpot.py:224–307`. At 58, 115–144, 256–299, 321 and 356, explain α = 1/2 is the special case G′ = G″. The critical gel criterion is common slopes, frequency-independent tanδ and consistency across gelation tests. A fitted α alone neither determines gel point nor identifies polydispersity. The constitutive endpoint α → 1 is a dashpot, so remove the link at 703 describing Maxwell as that endpoint. Present α → 1 in time as an impulse in G and linear J, with finite-time kernel clipping separate from theory. [Winter, G′–G″ crossover at the gel point](https://4spepublications.onlinelibrary.wiley.com/doi/10.1002/pen.760272209).
- **`classical/index.rst`**. The series spring plus KV drawing is a valid alternative classical Zener network after transforming parameters, whereas the code fits the parallel spring plus Maxwell arm. Draw the exact implemented topology or give the parameter map. Fix the critical-gel interpretation near line 141. Include creep for SpringPot and label Zener flow as a branch approximation if retained.

#### Fractional

- **`fractional_maxwell_model.rst`**. At 83–98, 118–139, 202–237, 263–323, examples 362–374 and 412–430, use orders α (higher) and α−β (lower), coefficients c1 and c1 τ^−β. β is the difference in orders, not a second springpot order. G*(ω) already has the right denominator, hence low slope α and high slope α−β. `fractional_maxwell_model.py:134–265` has G(t) = c1 τ^−β t^(β−α) E_{β,1+β−α}(−(t/τ)^β) and J(t) = [t^α/Γ(1+α) + τ^β t^(α−β)/Γ(1+α−β)]/c1 before numerical clamps. At α = β recover FML with Gm = c1 τ^−α. At α = β = 1 recover classical Maxwell, at α = 1 and 0 < β < 1 recover the physical FMG family after reparameterization, and fixed c1,τ with β → 0 gives (c1/2)(iω)^α. Update the fit seeding rule β = slope_low − slope_high and select meaningful oscillation channels near the boundary cases.
- **`fractional_maxwell_gel.rst`**. At 75–105, 179–191 use q = 1−α, τ = (η/cα)^(1/q), G(t) = cα t^−α E_{q,q}(−(t/τ)^q), G* = cα(iω)^α (iωτ)^q/[1+(iωτ)^q], and J(t) = t^α/[cα Γ(1+α)] + t/η. The printed relaxation argument is dimensional and the printed storage/loss decomposition is inconsistent even with its own complex formula. Long-time G decays as t^{−(2−α)}, hence η₀ = η. At low ω, G″ ∼ ηω and G′ ∝ ω^{2−α}. There is an elastic/loss crossover only for α < 1/2, while α → 0 gives Maxwell. Neither the name nor a finite-window α ≈ .5 demonstrates a critical gel. CPU probe at (cα, η, α) = (1,1,.5) gives J(1) = 2.12838 Pa⁻¹ and G*(1) = .207107 + .5i Pa. See `fractional_maxwell_gel.py:127–273`.
- **`fractional_maxwell_liquid.rst`**. At 119–157, 204–214 and 416–443 use τ in seconds, G = Gm E_α(−(t/τ)^α) and J = [1+(t/τ)^α/Γ(1+α)]/Gm. For x=(ωτ)^α, θ=πα/2 and D=1+2x cosθ+x², G′ = Gm(x cosθ+x²)/D and G″=Gm x sinθ/D. Both low-frequency slopes are α for interior α, and G′ ∼ ω² in the classical α = 1 limit only. G″/G′ → tanθ at low ω. A finite ω crossover exists only for α > .5 (x = sinθ − cosθ), while loss-modulus peak is at ωτ = 1 for interior α. Creep grows sublinearly forever, with no finite Newtonian low-rate viscosity for 0 < α < 1. CPU at Gm=τ=1 and α=.5 yields G(1)=.427584 Pa, J(1)=2.12838 Pa⁻¹ and G*(1)=.5+.207107i Pa. See `fractional_maxwell_liquid.py:200–323`.
- **`fractional_kelvin_voigt.rst`**. At 193–222 the spring + springpot equations agree with `fractional_kelvin_voigt.py:137–256`. State G(t) ∼ cα t^−α/Γ(1−α) at short t, G′(ω) ∼ cα ω^α cosθ and G″(ω) ∼ cα ω^α sinθ at high ω (unbounded G′ for 0<α<1). Do not imply two moduli plateaus. Remove any implication that τ=(cα/Ge)^(1/α) gives a universal elapsed-time compliance fraction unless α is stated. The α → 1 classical Kelvin–Voigt relaxation has Ge plus an impulse at zero, not an exponential tail. Molecular and material-range interpretations need provenance.
- **`fractional_zener_ss.rst`**. At 248–250 correct the Mittag–Leffler transition (short-time expansion 1−u/Γ(1+α), sometimes approximated by stretched exponential locally, and long-time power-law tail). At 271–277 use the distinct creep scale τ_ret = τ_α[(Ge+Gm)/Ge]^(1/α), replacing the printed bare τ_α. At 301 replace storage numerator by x cosθ+x², using the FML notation above. Oscillation and relaxation limits should both yield Ge and Ge+Gm in the expected order. Code at `fractional_zener_ss.py:140–252` already has both fixes. Under Ge=1, Gm=3, τ=1, α=.5, τ_ret=16 and the code gives J(1)=.422240 Pa⁻¹. The current formula with unscaled argument gives .679312 Pa⁻¹.
- **`fractional_zener_sl.rst`**. At 57–89, 129–162 describe a permanent spring in parallel with FMG, dashpot viscosity η = cα τ^{1−α}, and G(t) = Ge + cα t^−α E_{1−α,1−α}(−(t/τ)^{1−α}). G* = Ge + cα(iω)^α (iωτ)^{1−α}/[1+(iωτ)^{1−α}]. Current page omits the frequency numerator, inserts the wrong Mittag–Leffler subscript, and assigns wrong endpoint topology. Low ω and long times give Ge, high ω has a fractional power law, and creep is bounded at 1/Ge. At α → 0, use classical Zener. At α → 1 with fixed cα,τ the branch tends to viscosity cα/2 in parallel with Ge (classical KV). Say current creep is a finite-window Prony/retardation interconversion. See `fractional_zener_sl.py:143–316`.
- **`fractional_zener_ll.rst`**. At 29–32 and 52–100 list six parameters (c1,c2,α,β,γ,τ), and show FMM two-springpot series branch in parallel with order-γ springpot. Correct the relaxation transform to inverse Laplace of M(s)/s, whose exact two-parameter sum is FMM G(t) plus c2 t^−γ/Γ(1−γ) (`fractional_zener_ll.py:155–255`). Generic separate orders do not require Prabhakar functions for G. The code fits an approximate series for J (259–293). Low slope is min(α,γ) and high slope max(α−β,γ) for passive powers with nonzero coefficients, not fixed by one of the two constants. There is no equilibrium plateau in the interior range and generally no Newtonian viscosity plateau for the strict fractional liquid. At α=β=γ=1 the network is Maxwell in parallel with a dashpot.
- **`fractional_kv_zener.rst`**. At 77–92 creep and oscillation match `fractional_kv_zener.py:135–293`. Add analytical G(t) with Geq = GeGk/(Ge+Gk) and τ_rel = τ[Gk/(Ge+Gk)]^(1/α) as in code. At 164 use G(0⁺) or G′(∞) for the instantaneous series modulus. At 175 use ΔJ/J0=Ge/Gk, so large Gk/Ge reduces delayed creep. Times for 50% or 90% retardation depend on α (see 264,418) and should be obtained by inverting E_α. The same function and parameterization are implemented under FPT.
- **`fractional_poynting_thomson.rst`**. At 89–96 replace the interpolative relaxation with the same exact G(t) and τ_rel as FKVZ. Core creep and G* agree with `fractional_poynting_thomson.py:141–300`; count four parameters and clarify equivalence with FKVZ and reparameterized FZSS. Explicit map to FZSS is Ge(FZSS) = Geq, Gm(FZSS) = Ge−Geq, τ_α(FZSS) = τ_rel. In a CPU probe at (Ge,Gk,α,τ)=(4,2,.5,1), FKVZ/FPT outputs matched identically across three modes, and mapped FZSS yielded maximum absolute differences below 1.5×10⁻¹¹ in the corresponding units.
- **`fractional_burgers.rst`**. At 82–96, 149–167 express implemented classical Maxwell arm in series with fractional KV: J = Jg + t/η1 + Jk[1−E_α(−(t/τk)^α)] and J* = Jg + 1/(iωη1) + Jk/[1+(iωτk)^α]. The printed fractional flow term has dimensions s^(α−1)/Pa with η1 in Pa·s, and its Gamma factor in frequency is also extraneous. For interior α and Jk>0, the leading early delayed increment is Jk(t/τk)^α/Γ(1+α) and true terminal creep is linear. Mechanics gives flow for any finite η1, and equilibrium solid only in the limit of removing the dashpot. Code uses approximate nonnegative Prony relaxation, not analytical inverse conversion, and any fixed-grid exponential long-tail behavior is a numerical surrogate. See `fractional_burgers.py:149–340`.
- **`fractional_jeffreys.rst`**. At 49–99, 139–154, 176–211, 227–235 describe solvent dashpot η∞=η1r plus an FMG arm with series dashpot ηp=η1(1−r), where r=(τ2/τ1)^α. The regular t>0 relaxation is η1(1−r) t^(α−1) E_{α,α}(−(t/τ1)^α)/τ1^α, with an additional η∞δ(t) in the full transform. The implemented steady viscosity is η1 for all tested rates, and the creep implementation approximates 1/G*. Include creep in protocol lists. At η2 → 0 the model is FMG, and at α=1 that zero-solvent limit is Maxwell. At high ω with η2>0, loss tends to η∞ω and dominates G′, so the page's elastic upturn interpretation must specify which component is plotted. Delete unsupported conversions from fractional orders or viscosity ratio to PDI, normal stresses and die swell (lines 198 and 375–390) or cite independent models with explicit assumptions. See `fractional_jeffreys.py:153–374`.

#### Generalized Maxwell

- **`multi_mode/generalized_maxwell.rst`**. At 191–195 and 274–296, the Maxwell-arm ODE needs a τi on the RHS (`σ_i + τ_i σ̇_i = Ei τ_i ε̇`), and Δε = [σ0−E∞εⁿ−Σαiσ_iⁿ]/[E∞+Σβi]. The current code has the equilibrium term (`generalized_maxwell.py:1570–1652`). The stated coefficients use exact exponential arm integration under a piecewise-constant strain rate. This is neither backward Euler nor exact continuum stress-controlled creep at a finite interval. Explain the initial elastic strain and show time-step convergence with the one-mode analytical Zener and liquid Maxwell cases. CPU at E∞=1, E1=2, τ1=1 and t=(.1,.2,1) gave J(1)=.520826 versus analytical .522312. At 210/239 write E* = E∞ + iω∫(E(t)−E∞)e^(−iωt)dt or explicitly give a Laplace limit, since the improper ordinary Fourier integral of a constant plateau does not converge. At 737–835 replace the contradictory N=3/N=6 example with one matching the descending early-stop algorithm, first successful R² baseline and tested counts (`generalized_maxwell.py:737–844`). Clarify that modal weights and characteristic times are data-window dependent and are not direct molecular-weight fractions without a separately justified mixing/inversion rule (533). Treat performance, mode counts and alleged publication quality as workload-dependent. State shear vs tensile conventions and no blanket conversion without Poisson/bulk information.

#### Empirical steady flow

- **`flow/power_law.rst`**. At 48, 71–79 use log |σ| versus log |γ̇| with stated units/reference quantities, K in Pa·s^n, magnitude σ=K|γ̇|^n and odd signed stress where appropriate. For n=1 viscosity is K and n>1 zero-rate viscosity vanishes mathematically. For n<1 viscosity diverges as rate→0, so the code floor on |γ̇| is only numerical. The printed pipe pressure and profile formulas at 278 and 286 check out for steady laminar fully developed pipe flow; add assumptions and note target-rate formula at 304 excludes n=1. Cross-check measured-unit conversion and magnitude behavior against `flow/power_law.py:217–243`.
- **`flow/carreau.rst`**. At 277 correct the intermediate K = (η0−η∞)λ^{n−1}, reducing to η0λ^{n−1} when η∞ is negligible. λ^{1−n} gives the wrong physical units. λ⁻¹ is a transition scale, not a measured transient relaxation time or universal half-viscosity-drop point. State high-shear plateau for n<1 or degenerate identical plateau values; n=1 gives constant η0. For 0<n≤1, η0≥η∞≥0, derivative of stress is nonnegative, but this alone does not establish general flow stability. See `flow/carreau.py:69–97,287–334` and [Carreau’s original article](https://doi.org/10.1122/1.549276).
- **`flow/carreau_yasuda.rst`**. At 119–120 fix the low-rate sign, η ≈ η0 + (η0−η∞)(n−1)(λ|γ̇|)^a/a. Keep K=(η0−η∞)λ^{n−1} where the correction exceeds η∞. With n=1 the curve is η0; the formal extension n>1 grows at high rate instead of approaching η∞ and is outside current bounds. a=2 reduces exactly to Carreau. Calibrate with windows that identify both plateaus and transition before interpreting λ, a and n. See `flow/carreau_yasuda.py:69–104,284–340` and [Yasuda, Armstrong and Cohen](https://doi.org/10.1007/BF01513059).
- **`flow/cross.rst`**. At 68 correct equivalence: matched high-rate tails require m=1−n and matched coefficients. Exact same-scale functions coincide at m=2, n=−1, outside the Carreau n domain. At 197 remove the unconditional stress monotonicity claim. With x=(λ|γ̇|)^m the derivative equals η∞+(η0−η∞)[1+(1−m)x]/(1+x)^2. For m>1 and η0≥η∞, monotonicity requires η∞ ≥ (η0−η∞)(m−1)^2/(4m). CPU checks at η0=100, η∞=1, λ=1, m=2 yield stress (50.5,41.6,32.7) Pa at rates (1,2,3) s⁻¹, all within code parameter bounds. Distinguish this empirical possibility from evidence of shear bands. Small λ shifts the half-drop to higher rates (288). Use (η0−η∞)λ^−m in the excess viscosity tail and clarify where η∞ is negligible. [Cross’s original article](https://doi.org/10.1016/0095-8522(65)90022-X).
- **`flow/bingham.rst`**. At 65–84 write unyielded γ̇=0 with |τ|≤τy and yielded τ=τy sgn(γ̇)+ηpγ̇. Stress can be nonzero at zero deformation rate. η_app→ηp at high rate, and its low-rate divergence requires positive τy. At 433–437 replace the presented pressure-drop formula by Q = πR⁴(ΔP/L)/(8ηp)[1−4B/3+B⁴/3] with B=τy/τwall, τwall=RΔP/(2L), 0≤B<1; yield requires ΔP/L>2τy/R. The current Bi formula gives Q=0 limit and low-yield behavior incorrectly (its bracket diverges negatively as Bi→0 rather than giving Newtonian Poiseuille). At 448–449 replace the dimensionally inconsistent power rule by P=∫ τγ̇ dV for uniform shear, or P=QΔP for steady pipe flow. [Buckingham–Reiner derivation](https://www.math.cmu.edu/~wn0g/noll/Plugs__.pdf), [Frigaard et al. review](https://doi.org/10.1007/s00397-017-0999-y).
- **`flow/herschel_bulkley.rst`**. At 76–89 correct the piecewise presentation as a set-valued law analogous to Bingham, with yielded τ=sgn(γ̇)[σy+K|γ̇|^n]. At 587–592 remove claim that RheoJAX uses Papanastasiou exponential regularization with m=10⁶. Present as external optional regularization only, with m in seconds, or describe the actual cutoff. Qualify the apparent viscosity singularity for zero yield stress. The plug-radius relation at 341 holds for fully developed pipe flow only above the wall-yield threshold. [Balmforth, Frigaard and Ovarlez on viscoplasticity](https://doi.org/10.1146/annurev-fluid-010313-141424), [Herschel–Bulkley original](https://doi.org/10.1007/BF01432034).
- **`flow/index.rst`**. At 60–120 put power law under rate-dependent/no-yield models since it lacks plateaus, keep λ,m notation consistent for Cross, and mark Bingham high-rate apparent plateau ηp. Distinguish apparent viscosity decreasing due to yield-offset from post-yield shear thinning. Propagate exact fit outputs and default bounds from class parameters, especially Cross m and the transition exponents.

### P2 comparison, parameter interpretation and reproducibility

- `docs/source/models/fractional/index.rst:15–47,77–169` has wrong counts for FZLL (6), FKVZ (4), FJ (4), FB (5) and FPT (4); wrong series/parallel networks for SS, SL and LL; and wrong terminal/plateau decisions. FZSL is a solid, FKV has no high-ω plateau, FZLL can flow without G″>G′, and FML has no mandatory crossover. Prefer selection based on mutual consistency of creep, low-frequency plateau, high-frequency response and validated slope region.
- `docs/source/models/summary.rst:25–160,605–713,1430–1457` has missing creep or relaxation modes in SpringPot, FMM, FKV and FKVZ; FZLL 6 and FPT 4; FKV 3; FB flowing for finite η1; FMG has no high-frequency plateau; FMM has no equilibrium plateau in its implemented interior and is not a general solid/liquid switch. Add Jeffreys steady shear, Maxwell rotation and note GMM flow/startup/LAOS mode restrictions. Current Zener rotation and FML flow must be handled as P0 above; registered modes alone can misstate the physics. Check every duplicate table. FMM parameter names c1,α,β,τ. FML Gm,α,τ_alpha. FMG c_alpha,α,eta. FKV Ge,c_alpha,α. FZSS Ge,Gm,α,τ_alpha. FZSL Ge,c_alpha,α,τ. FZLL c1,c2,α,β,γ,τ. FKVZ and FPT Ge,Gk,α,τ. Burgers Jg,eta1,Jk,α,tau_k. Jeffreys eta1,eta2,α,tau1.
- `docs/source/user_guide/02_model_usage/model_selection.rst:474–615` repeats incorrect parameter lists for most fractional families, misnames Carreau n and Cross λ,m, and omits Maxwell and SpringPot supported protocols. Distinguish mathematical parameters, symbolic notation and actual keys. Keep flow treatment consistent with corrected contracts above. Avoid collapsing α, molecular polydispersity and relaxation families into automatic diagnoses.
- `docs/source/user_guide/01_fundamentals/parameter_interpretation.rst:168,216,240–277,329–347,440–451` distinguishes a characteristic time from a crossover only incompletely. Label |η*| as magnitude (η*=G*/iω), distinguish the loss peak and modulus crossover, and use the FML low-frequency slopes α,α. Remove universal α≈.5 critical gel, α→0 single timescale and α→1 very-broad spectrum claims. α is a constitutive order and slope/phase within a specified element/regime. Interpret mappings to MW distribution, network structure and rheological transition rates only with independent calibration. In particular η₀=Gτ is single-mode Maxwell, not FML for α<1, and reported exponents such as 3.4 are empirical molecular scaling over specific entanglement ranges.
- `rheojax/utils/prony.py:755–845,854–955` symmetrically samples a finite internal frequency range and fits regularized nonnegative spectra. Change the exact interconversion wording including the helper docstring. Finite exponential/retardation sums generally cannot preserve fractional algebraic tails as t→∞ or all exact transform reciprocity. FZSL/LL and Jeffreys creep and Burgers relaxation need an operational error envelope checked against direct inversion across fitting/measurement windows, and explicit statements about interpolation and extrapolation. For example, CPU FZSL (Ge,cα,α,τ)=(1,1,.5,1) gave J(0)=5.23×10⁻⁴ Pa⁻¹, whereas the unbounded high-frequency modulus requires J(0⁺)=0. It gave J(10¹² s) ≈1 Pa⁻¹ for that case. Verify that endpoints absent from a given topology are constrained away or within a stated tolerance, including any spurious linear creep or instantaneous term. For a purely non-Newtonian fractional fluid, a spurious fitted η₀ can similarly dominate at times beyond the grid.

### Acceptance checks

1. Use positive parameter sets with independently derived passive networks, including one-mode SLS, FZSS↔FKVZ↔FPT mappings, FMM↔FML/FMG, scalar Newtonian/yield limits, and an independently evaluated Mittag–Leffler reference (e.g. E_{1/2}(−x)=exp(x²)erfc(x)). Verify dimensions and physical time/frequency endpoints analytically. For curves document low/high log slopes, the loss peak, plateau or creep regime and numerical validity range.
2. Check NLSQ, direct prediction and `model_function` against the same test vectors and protocol semantics. Assert positive dissipation on the accepted passive domain, reject invalid parameters/protocols consistently where designed, check J·G transform reciprocity, G(t) decay and J(t) increase, and test cutoff/sign/magnitude conventions. For GMM compare nonuniform-grid refinement and liquid/solid limits against Maxwell/Zener. For Bingham smoke-test Newtonian pipe limit and plug-flow threshold.
3. For an authoritative pass select experimental citations for each quantitative materials range, worked example and processing correlation. Clearly mark synthetic worked examples. Regenerate comparison entries from registered parameter sets plus physically qualified protocol notes. Build Sphinx and verify each updated principal equation, cross-reference and representative code snippet. Compare fixed-window approximations with independent references/synthetic targets and publish a tolerance before diagnosing physics from extrapolated behavior.

Executed CPU JAX kernel probes for FMM, FML, FMG, FZSS, Jeffreys, both yield models, Cross and GMM. The full pytest and fitting workflows, all illustrative scripts, the Sphinx build, and a comprehensive primary-source provenance check for the numerous material-specific numeric examples were outside this sub-audit.

## Nonlinear constitutive, yielding, and network models

The review sampled handbook equations and protocol claims against the corresponding prediction paths, with dimensional and limiting-case checks. It covered the model families below, including the named variants and supporting protocol chapters where identified. Coverage and remaining family-specific checks appear below.

### Corrections that change physical interpretation or fitting

#### Giesekus (P0)

**Status.** Handbook scalar residual and low-rate limits independently verified.

The normal-stress ratio is generally rate-dependent. Expanding the component balances in `rheojax/models/giesekus/_kernels.py:161` gives dimensionless `s_xy=Wi+O(Wi³)`, `s_yy=−αWi²+O(Wi⁴)`, `s_xx=(2−α)Wi²+O(Wi⁴)`, hence `N₂/N₁→−α/2` at low Wi. The handbook's auxiliary function tends to −2 as Wi→0, making its printed shear solution fail the zero-shear viscosity limit for generic α. Publish the component balances and their actual solver, or a verified analytical branch. Qualify every α measurement, example and comparison table based on the ratio. Distinguish the polymeric viscosity decaying at high Wi from total viscosity approaching `η_s`. Check the UCM limit, a rate sweep, and all three steady ODE residuals. [Giesekus (1982)](https://doi.org/10.1016/0377-0257(82)85016-7)

Locations — `docs/source/models/giesekus/giesekus.rst:13`, `:339`, `:391`, `:478`, `:1179`

#### ITT-MCT schematic (P0)

**Status.** Documented bifurcation and kernel scope independently checked. Broader protocol checks remain open.

The equilibrium nonergodicity equation is `f/(1−f)=v₁f+v₂f²`; at the discontinuous onset for `0≤v₁<1`, tangency gives `v₂c=(1+√(1−v₁))²`, `f_c=1−1/√v₂c`. The page gives both `f=m(f)` and `v₂c=4/(1−v₁)²`, although `rheojax/models/itt_mct/schematic.py:374` uses the correct formula. `v₂c=4` applies only at `v₁=0`. Check `(v₁,v₂c,f_c)=(0,4,0.5)`, `(0.75,2.25,1/3)`, and both sides of ε=0. Describe finite-window relaxation and Gaussian/Lorentzian memory choices separately.

Locations — `docs/source/models/itt_mct/itt_mct_schematic.rst:14`, `:188`

#### ITT-MCT isotropic (P0)

**Status.** Signed-flow kernel independently verified against Gaussian quadrature. Surrogate fidelity remains open.

The displayed steady stress lacks the prefactor `γ̇`, the Green–Kubo vertex formulas disagree with one another and with the current `q⁴ S(q)²` implementation, and the Percus–Yevick structure factor is asserted to become singular at the MCT glass point. The dynamical fixed point changes there. Explain the implementation's dimensionless quadrature `q=kσ_d`, modulus prefactor `k_BT/(60π²σ_d³)`, finite-domain effective weights and heuristic `f_k` separately from microscopic MCT (`rheojax/models/itt_mct/isotropic.py:593`, `:705`, `:910`). The reproduced discontinuity coincides with a switch from finite `t_max_global` in finite-rate flow to an infinite-time plateau integral in the zero-rate branch. Sweep through the branch at `γ̇=0, 10⁻¹⁶, 10⁻¹², …` on both sides of the transition, with quadrature refinement. Confirm whether the public contract promises k-grid convergence for the surrogate.

Locations — `docs/source/models/itt_mct/itt_mct_isotropic.rst:269`, `:348`, `:390`

#### Fluidity local and nonlocal (P0)

**Status.** Equations revised. Independent family and branch rechecks remain open.

The local page uses a relaxation-rate fluidity, whereas the parameter and kernel fluidity is inverse viscosity `[Pa·s]⁻¹`: `σ̇=G(γ̇−fσ)`, `τ=1/(Gf)`, `γ̇_creep=σf`. The local analytic transient fixed point predicts `σ_ss=γ̇/f_ss`. The public rotation mode uses a separate signed HB closure with three identifiable parameters and a positive-yield convention at zero (`rheojax/models/fluidity/_kernels.py:190`, `:269`, `:465`). A positive `f_eq` makes the dynamic fixed point Newtonian at sufficiently small rates. Only `f_eq=0, n=1` gives a finite nonzero low-rate stress limit in the unregularized local dynamic formula. The nonlocal PDE is `θ∂ₜf=f_loc−f+ξ²∂²_yf` and rate control evolves `Σ̇=G(γ̇_imposed−Σ⟨f⟩)`; `Σ=γ̇_imposed/⟨f⟩` holds at steady state. Separate tutorial boundary conditions from the actual Neumann kernel and distinguish viscous/plastic from total local rate during loading. Validate units, rate reversal, fixed point versus public flow curve, and the nonuniform mode's diffusive decay.

Locations — `docs/source/models/fluidity/fluidity_local.rst:78`, `:147`, `:170`, `:275`; `fluidity_nonlocal.rst:139`, `:157`

#### Fluidity–Saramito (P0)

**Status.** Conventions and invariants revised. Independent family recheck remains open.

The page's `λ=1/f` and `η_p=G/f` use rate-like fluidity, while parameter metadata uses inverse viscosity and the model's characteristic time is `1/(Gf)` (`rheojax/models/fluidity/saramito/_base.py:149`, `:466`). Document actual full coupling `τ_y=τ_y0+a_y/f^m` and its floor, distinguishing the alternative saturating law in the page. For a pure Maxwell mode `tanδ=1/(ωλ)`; the page equates it to `fω`. Distinguish the shear-normalized invariant `√(τ′:τ′/2)` from engineering von Mises equivalent stress `√(3τ′:τ′/2)`. A pure shear input gives `|τ_xy|` for the former. The kernel comment incorrectly claims `√3|τ_xy|` (`_kernels.py:53`). Check equilibrium, lab-frame stress components, switching at yield and solvent contribution separately by protocol.

Locations — `docs/source/models/fluidity/saramito_evp.rst:120`, `:174`, `:195`, `:882`

#### HL (P0)

**Status.** Handbook revised. Quantitative implementation recheck remains open.

In physical units the drift is `G₀γ̇` and diffusion is `D=α σ_c² Γ` for the implementation's dimensionless α, with `G₀=σ_c` in its single-stress-scale kernel (`rheojax/utils/hl_kernels.py:120`). Write the dimensional and reduced equations with matching variables. Below critical coupling, `D∝|γ̇|` and the tail width `√(Dτ)` vanishes as `|γ̇|^½`; the handbook derives a rate-independent, dimensionally inconsistent width. At criticality flow scales as `γ̇^(1/5)`; above it the zero-rate viscosity is finite at fixed α and diverges as `(α−1/2)^−2` in the fixed-threshold model. Glassy quiescent aging has `D∼t⁻²` and retains initial-condition dependence. Check density normalization, scaling with `σ_c`, and the three flow regimes with controlled domain, grid and duration. [Hébraud and Lequeux (1998)](https://doi.org/10.1103/PhysRevLett.81.2934), [Agoritsas et al. (2015), Eqs. 19–20 and 25–26](https://arxiv.org/pdf/1501.04515), [Sollich, Olivier and Bresch (2017)](https://arxiv.org/abs/1611.06681)

Locations — `docs/source/models/hl/hebraud_lequeux.rst:12`, `:139`, `:289`, `:1013`, `:1041`

#### SGR conventional (P0)

**Status.** Linear asymptotes independently checked. Clipped numerical regimes and guide examples remain open.

For `1<x<2`, the factor `Γ(1−x)` in the printed modulus asymptote is negative and predicts negative loss. With exponential trap depths the equilibrium **probability density per unit τ** scales as `τ⁻ˣ`; the **spectrum per log τ** scales as `τ^(1−x)`. A relaxation modulus `G∝t^−(x−1)` implies equilibrium linear `J∝t^(x−1)` by the convolution identity, agreeing with `rheojax/models/sgr/sgr_conventional.py:1111` and contradicting `2−x` except at `x=1.5`. Quantify the regimes correctly: for `x<1`, `σ−σ_y∝γ̇^(1−x)`; for `1<x<2`, `σ∝γ̇^(x−1)`; x=2 has logarithmic corrections and x>2 has finite zero-rate viscosity. Code uses approximations, including a clipped high-x flow branch, which need an explicit label. Check positive storage/loss, passive creep slopes at x=1.2 and 1.8, and separate equilibrium spectra from finite-age glass data. [Sollich (1998), §§IV–V](https://arxiv.org/pdf/cond-mat/9712001)

Locations — `docs/source/models/sgr/sgr_conventional.rst:484`, `:529`, `:812`, `:833`, `:895`

#### STZ (P0)

**Status.** Public flow law documented. Independent family recheck remains open.

The minimal/standard public flow prediction is the odd arcsinh law with `σ→0` linearly as `γ̇→0`; `σ_y` is its stress scale. The full orientational model explicitly rejects that analytic mode (`rheojax/models/stz/conventional.py:188`, `:209`). Treat the theoretical jammed branch separately; it cannot be inferred as a finite intercept in current fitted curves. The page's `σ_y,eff∼σ_y√Λ` also decreases with decreasing χ, opposing the adjacent hardening claim. Verify each variant's parameters, rest/aging conditions and flow/oscillation limitations. [Langer (2008)](https://doi.org/10.1103/PhysRevE.77.021502)

Locations — `docs/source/models/stz/stz_conventional.rst:9`, `:180`, `:390`, `:721`, `:843`

#### HVM/HVNM (P0)

**Status.** Equations revised. Independent numerical checks and diffusion activation-energy behavior remain open.

The HVM page sets both exchangeable distribution tensors stationary under ongoing shear and drops E from the flow curve. Their shear difference tends to `γ̇/(2k_BER)`; both can continue moving while the difference is constant. The code gives `σ_visc=(G_E/(2k_BER)+G_D/k_d)γ̇`; HVNM also adds the strain-amplified interphase term `(1−D_int)G_I,eff X_I γ̇/(2k_I)` (`rheojax/models/hvm/_kernels.py:674`; `rheojax/models/hvnm/_kernels.py:936`). The permanent network term grows with strain in startup. HVNM's printed product of two decaying exponentials accelerates relaxation, but the code slows it via `max(2k_BER−k_diff, ε)` (`_kernels.py:1090`). Its advanced page uses `k_B T` with registered molar diffusion energy and describes Arrhenius temperature dependence without showing it in the inspected diffusion wiring; trace `E_a_diff` before advertising temperature inference. Compare viscous startup asymptote against rotation and compare diffusion-on/off time constants, high-temperature and zero-filler limits.

Locations — `docs/source/models/hvm/hvm_protocols.rst:85`, `:194`, and `docs/source/models/hvnm/hvnm_protocols.rst:251`

#### FIKH/FMLIKH (P0)

**Status.** Fixed reference time documented. Unit-invariance and fit compatibility remain open.

A dimensional Caputo derivative has units `s⁻ᵅ`; the printed RHS uses seconds and a dimensionless breakdown coefficient, giving `s⁻¹`. Current kernels numerically implement that RHS with `Δt^α` in seconds (`rheojax/models/fikh/_kernels.py:65`, `:98`). Resolve the physical time convention before revising equations or changing parameter semantics. Dimensionally consistent options are explicit nondimensionalization with a reference time, or fractional coefficients with units `τ_thix∼s^α`, `Γ∼s^(1−α)` and physical rebuilding scale `τ_thix^(1/α)`; the latter would require revisiting existing parameter labels and fitted values. The handbook's fractional-Maxwell/Cole–Cole formula is unsubstantiated for the fractional *structure* variable; public oscillation takes harmonics of simulated stress (`fikh.py:370`; `fmlikh.py:522`). Show the below-yield linearization from the actual solver. Verify one-mode, α→1, time-unit conversion, and above/below-yield oscillatory sensitivity before teaching how to infer α.

Locations — `docs/source/models/fikh/fikh.rst:358`, `:482`, `:524`; `fmlikh.rst:11`, `:119`

#### TNT FENE-P and Cates (P1)

**Status.** Cates SAOS and cessation independently verified against the Maxwell reduction. Bayesian identifiability and other variant-level checks remain open.

The printed factor `L²/(L²−tr S)` cannot have isotropic `S=I` as a fixed point in the stated equation `Ṡ=(I−fS)/τ_b`. TNT uses `(L²−3)/(L²−tr S)`, with `f(I)=1`; VLB intentionally uses `L²/(L²−tr μ+3)`, so the extensibility symbols have different conventions. Remove or derive the purported extensional-viscosity cap before using it quantitatively. For Cates the software is the fast-breaking UCM reduction at all permitted parameter values, with predictions depending on `√(τ_rep τ_break)` (`rheojax/models/tnt/cates.py:332`, `:538`). Keep stretched-exponential theory outside that path and avoid implying separate time identification from its rheology alone. Check `S=I`, `L→∞`, Cates product invariance, and the small-Wi UCM benchmark.

Locations — `docs/source/models/tnt/tnt_fene_p.rst:251`, `:280`, `:756`; `tnt_cates.rst:263`, `:298`

#### DMT (P1)

**Status.** Alternate fluidity law documented. Independent branch recheck remains open.

Signed HB stress should multiply the yield and power terms by `sgn γ̇`; the public steady kernel is odd and has an explicit zero-rate convention. The transient viscous HB closure uses regularization and should be documented separately (`rheojax/models/dmt/_kernels.py:59`, `:404`). The proposed first-order inverse-viscosity kinetics do not generally transform exactly from exponential `η(λ)`: `φ̇=−ln(η₀/η∞)φ λ̇` with λ logarithmic in φ. Describe the alternate kinetic law as a model choice. Check rest recovery, both branches and shear signs, units `[a]=s^c`, Newtonian limits, and zero-diffusion reduction for a homogeneous profile.

Locations — `docs/source/models/dmt/dmt.rst:208`, `:261`, `:1492`

#### MIKH and ML-IKH (P1)

**Status.** Open pending family and example rechecks.

`G` is a separate modulus, so full structure maximizes the specified yield threshold independently of G. MIKH's steady backstress is `(C/γ_dyn)^(1/m)`; the displayed simplification `C/γ_dyn` assumes m=1. The rationale in the steady kernel explicitly separates rate-independent return mapping, which defines the public flow curve, from the Perzyna/Maxwell creep and relaxation ODE (`rheojax/models/ikh/_kernels.py:1116`). Use the appropriate equations rather than assuming the long-time ODE recovers the algebraic curve. Check the m=1 and m≠1 limits, one-mode reduction for both ML forms, and sensitivity of only transient routes to Perzyna parameters.

Locations — `docs/source/models/ikh/mikh.rst:115`, `:495`, `:573`; `ml_ikh.rst:435`, `:488`

#### Lattice and tensorial EPM (P1)

**Status.** Scalar kernel example independently compared with the propagator. Tensorial and public-path checks remain open.

The redistribution kernel has zero mean; the full plastic update changes mean stress through its separate local term. Say explicitly that `σ̄̇=μ(γ̇−⟨ε̇_pl⟩)` for the scalar implemented convention, consistent with `rheojax/models/epm/base.py:124`. The illustrative scalar FFT code uses the 45°-rotated quadrupole instead of the implemented `−2μq_x²q_y²/q⁴` (`rheojax/utils/epm_kernels.py:22`). Keep tensor strain versus engineering shear conventions explicit. The summary's claims of off-lattice/full 3D should reflect the documented plane-strain tensorial lattice implementation. Check the zero mode, single-event quadrupole, mean stress balance, symmetry and scalar/tensor simple-shear limit. [Picard et al. (2004)](https://arxiv.org/abs/cond-mat/0403647)

Locations — `docs/source/models/epm/lattice_epm.rst:85`, `:200`, `:217`, `:1322`; `tensorial_epm.rst:98`, `:299`

#### SPP decomposition and yield stress (P0)

**Status.** Operational markers documented. Validation on yielding traces remains open.

In sinusoidal strain, strain extrema and zero strain rate are the same times. The present two kernels average stress around/interpolate those same events (`rheojax/utils/spp_kernels.py:172`, `:194`). Different sampling or fallback rules do not establish two physically distinct yield thresholds, and a purely linear elastic sinusoid returns a finite amplitude-dependent stress from these estimators. Describe what the heuristics return, and source or test the transition-based physical definition before promising distinct static/dynamic yields or a universal steady-flow correspondence. Validate with known elastic, viscous and yielding synthetic cycles, sample-phase shifts, and execution of the documented transform-to-model workflow.

Locations — `docs/source/models/spp/spp_yield_stress.rst:91`, `:118`, `:179`; `spp_decomposer.rst:825`


### Reproduced checks

Direct CPU checks in the repository virtual environment gave these results. Prioritize the constitutive and protocol errors above as P0 where they change a predicted observable, asymptote, phase, or material inference. Treat presentation, terminology, and implementation-boundary clarifications as P1.

| Check | Reproduced result |
|---|---|
| `giesekus_steady_normal_stresses(Wi, 1, 1, 0.3)` | `N₂/N₁ = −0.14999997, −0.13377, −0.07297` at Wi = 0.001, 1, 10, respectively. |
| `ITTMCTSchematic()._get_v2_critical(0.75)` | 2.25. The printed formula gives 64. |
| `ITTMCTIsotropic(phi=0.55).predict(rates, test_mode="flow_curve")` | At rates −1, 0, 10⁻¹⁶, 10⁻¹⁵, 10⁻¹² s⁻¹, returned approximately 0.080601, 0.080601, 0.080601, 1.2491×10⁻¹³, 1.2491×10⁻¹⁰ Pa. This confirms a discontinuity and a wrong-sign response for negative input. The baseline `_predict_flow_curve` branch at `isotropic.py:752` used the raw signed rate to decide whether to use the zero-rate limit. |
| `STZConventional._predict_steady_shear_jit` with `σ_y=10, χ∞=0.8, τ₀=1, ε₀=0.1, e_Z=1` | For rates 0, 10⁻⁷ and 10⁻⁶ s⁻¹, stress was 0, 1.7452×10⁻⁵, 1.7452×10⁻⁴ Pa. |
| SGR `Gp(1.5, 0.001)` | Returned positive normalized storage and loss, approximately 8.53×10⁻⁴ and 7.66×10⁻³. This checks sign only. |
| FluidityLocal rotation with `τ_y=10, K=2, n=0.5` | Returned −12, 10 and 12 Pa at rates −1, 0 and 1 s⁻¹, using the public closure's zero-rate convention. |
| HVM with `γ̇=1, G_E=20, G_D=30, k_BER=1, k_d=2` | Returned viscous shear stress 25 Pa, including 10 Pa from E. |
| HVNM with a single E mode, `G_E=10, k_BER=1, t=1` | Raising `k_diff` from 0 to 0.5 s⁻¹ raised the remaining modulus from 1.353 to 2.231 Pa. |
| TNT FENE-P with `S=I, γ̇=0, L=10` | Returned all-zero conformation derivatives with the implemented normalization. |
| SPP with `σ=10 sin(t)`, `γ=sin(t)`, `γ̇=cos(t)` | Both estimators report 10 Pa for a purely linear elastic cycle. [Rogers et al. (2011)](https://doi.org/10.1122/1.3544591) |

### Additional coverage and recheck sequence

| Family pages | Additional sampled checks and next validation |
|---|---|
| DMT local/nonlocal, Fluidity local/nonlocal/identifiability, Saramito | Cross-check distinctions between inverse viscosity and relaxation rate, diffusion units, solvent stress and accessible boundary conditions in comparison tables and the identifiability page. Probe uniform and perturbed profiles with the same shear protocol before claiming spontaneous banding. |
| Giesekus single/multi-mode | Constitutive equation and linear Maxwell + solvent limits align with the source. Mode sums require a weighted multimode normal-stress ratio even at low Wi if α differs between modes. SAOS sensitivity to α requires a finite-amplitude claim or separate test. |
| ITT-MCT schematic/isotropic/protocols | Match each protocol's actual approximation to its claims. In particular trace creep through the Prony inversion, test `s² G̃(s) J̃(s)=1`, and distinguish the ideal glass fixed point from the schematic finite-time slow-tail approximation. |
| HL, SGR conventional/GENERIC, STZ | The GENERIC page partly identifies the reduced state around line 69. Keep published trap-level GENERIC identities and the implemented reduced diagnostic distinct throughout its examples and entropy guarantees. Check actual generated entropy and energy balance before reporting thermodynamic certification. HL stationary benchmark and SGR flow exponents have concrete primary references above. |
| VLB local, multi-network, Bell/FENE/thermal variant, nonlocal and protocol pages | Basic local UCM/Maxwell stress and FENE denominator agree in the passages sampled. The Hookean uniaxial stationary kernel clips its singular denominator (`rheojax/models/vlb/_kernels.py:782`); document where a physical stationary solution ceases and test subcritical zero-rate Trouton ratio 3. Check that any named FENE extension API uses that variant's feedback, and check VLBMultiNetwork zero-permanent and neutral-option reductions. |
| TNT Tanaka–Edwards, Bell, stretch-creation, FENE-P, non-affine, Cates, sticky-Rouse, multi-species, loop/bridge, protocols/knowledge | Governing linear transient-network kernel reduces to UCM. The advanced variant dispatcher balances creation and destruction at rest when configured normally (`rheojax/models/tnt/_kernels.py:846`). Follow up with separate `ν→0`, `κ→0`, and `ξ→0` reductions, then one-species/one-mode limits and loop/bridge equilibrium fractions. The sampled review did not derive or run every sticky-Rouse, loop/bridge or knowledge-extraction relation. |
| HVM/HVNM principal, protocol, knowledge and advanced pages | The coupled exchangeable and natural stress difference establishes the factor of two at constant exchange rate and zero flow. The HVM startup D-mode contribution to `N₁` at `hvm_protocols.rst:233` needs the UCM factor `1−(1+t/τ_D)e^(−t/τ_D)` in place of `(1−e^(−t/τ_D))²`. The registered HVNM `E_a_diff` has no other references outside `rheojax/models/hvnm/_base.py`, so it is currently inert in all inspected source paths. Check every steady/protocol cross-link against the corrected finite-rate formula, damage-adjusted creep plateau, and thermal activation-energy units. |
| EPM scalar/tensorial, SPP decomposer and yield model | Confirm model-derived synthetic invariants before broad claims about universal avalanche or yield criteria, including grid size and timestep convergence for lattice scaling and classification agreement for LAOS. |

Update the governing equations and definitions first. Regenerate repeated equations and derived fitting advice in model summaries, protocol guides and examples from those definitions. Record branch-specific invariants in small executable checks so that theory-only limits, implemented approximations, and code defects can be individually reviewed. Use the local Sphinx strict build after corrections to catch stale cross-references and verify the rendered signs, derivatives and nondimensional groups.

The filtered existing tests for HVM exchangeable viscous stress and the MCT glass-transition value passed (2 passed, 67 deselected).

## Transform handbook and user-facing transform workflows

Scope includes the transform toctree, all 11 implementation pages, the summary and API, the complete transform guide, the SPP analysis and decomposer pages, and transform sections of the GUI, Modular API, Pipeline API, API overview, and Quickstart.

### Findings and correction plan

#### TR-01 (P0) — FFT spectrum is presented as rheological interconversion

**Status.** Handbook corrected and API options independently checked.

`docs/source/transforms/fft.rst:9–19,140–171,196–208,317–367,460–465,518–532,646–722` promises matched stress and strain, complex moduli, Kramers–Kronig validation, LAOS outputs, window families, and `n_fft`. `rheojax/transforms/fft_analysis.py:83–105,215–369,373–469,471–561` accepts one real-valued channel (takes the real component for complex data), calculates an unpadded one-sided magnitude or PSD, stores raw complex FFT coefficients for its inverse and returns frequencies in Hz for seconds, otherwise the reciprocal input unit. `normalize=True` divides magnitude by its maximum where above the cutoff, contrary to the sample-count claim in `docs/source/api/transforms.rst:26–27`; unnormalized magnitude is raw `|FFT|`, with neither coherent-gain nor one-sided amplitude correction. PSD uses window-power normalization and one-sided interior-bin doubling, ignoring `normalize`. Exact inversion requires a uniform real signal with rectangular window and detrending disabled, and inverse use depends on preserved metadata. Replace the examples with a bin-centered sine, explicit PSD normalization and inverse example. Move separate rheological theory out of the transform's output contract and link the Prony or dedicated conversion workflow. If retained, fix the creep equations: with $J^*=J'-iJ''$, the one-sided transform is $i\omega\int_0^\infty J(t)e^{-i\omega t}dt$ in a convergence-regularized sense, or equivalently use initial compliance and the Fourier transform of the creep rate with steady-flow terms handled explicitly. The handbook's $1/\omega$ prefactors have the wrong units. Use $\gamma_0$ in the LAOS stress harmonic expansion and $I_3/I_1=\sqrt{(G'_3)^2+(G''_3)^2}/\sqrt{(G'_1)^2+(G''_1)^2}$. For retained relaxation and causality theory, account explicitly for equilibrium and instantaneous terms, specify the Fourier-sign convention, and check the identities against a Maxwell model. Update `summary.rst`, `transforms_complete.rst:93–170,964–970`, and the GUI FFT/IFFT pages with the same contract.

#### TR-02 (P0) — Three incompatible mutation metrics drive invalid experimental advice

**Status.** Handbook corrected and options independently checked. Wider guide propagation remains open.

`docs/source/transforms/mutation_number.rst:9–63,135–137,170–262` documents cumulative log variation of oscillatory moduli, `transforms/summary.rst:408–452` presents the fraction of modulus lost (with a sign mismatch between its displayed integral and endpoint expression), and `user_guide/03_advanced_topics/transforms_complete.rst:635–713` presents a normalized average of total modulus and an oscillatory expression with units of time. `rheojax/transforms/mutation_number.py:254–338,507–674` instead integrates the relaxing component $g(t)=G(t)-G_{eq}$ on the available window, with optional extrapolation. The main expression is $[\int g\,dt]^2/[g(0)\int tg\,dt]$, clipped to [0,1], with a fallback based on fractional modulus loss for degenerate integrals and zero for a nonrelaxing signal. With a well-resolved tail, a single exponential plus any plateau gives one. Consequently this ratio neither measures the amount of modulus lost nor establishes liquid-like response, time invariance, linear strain range, gelation, or thermorheological simplicity. Document plateau estimate, window and extrapolation sensitivity, test-mode validation, `calculate(data)` as float, and `transform(data).y[0]` as scalar output. Use `trapz` and `simpson`; `cumulative` raises and `simps` is not the supported name. Keep the [Mours–Winter acquisition-time criterion](https://doi.org/10.1007/BF00366581) as external theory, e.g. local $N_\mu=\Delta t|d\ln G'/dt|$ using acquisition interval, with no API attribution. If retaining cumulative log variation, name it separately and remove the extra $\tau_c$ multiplier that gives it time units. Fix or remove the percolation example ($2.5/(2.5+0.7)=0.78125$, rather than the stated 0.67) and avoid universal thresholds for gel point or stationarity. Remove invalid uses on SAOS/TTS and chirp data in `transforms_complete.rst:929–950,1198–1207`, `owchirp.rst:123–138,581–614`, and `mastercurve.rst:207`. Use separately measured multi-frequency loss tangent and shared power-law scaling when documenting the Winter–Chambon gel criterion.

#### TR-03 (P0) — OWChirp does wavelet analysis of one recorded channel

**Status.** Handbook corrected. Signatures and taper formulas independently checked.

`docs/source/transforms/owchirp.rst:9–24,139–192,194–253,292–305,476–486,698–708` promises orthogonal chirp design and instrument execution, Wiener deconvolution, direct stress/strain transfer functions and frequency-resolved nonlinear complex moduli. `rheojax/transforms/owchirp.py:132–167,262–351,353–475,476–524,526–622` exposes `n_frequencies`, `frequency_range` in Hz, `wavelet_width`, `extract_harmonics`, and `max_harmonic`; `transform(data)` delivers mean absolute Gaussian-windowed wavelet coefficients across time, `get_time_frequency_map(data)` returns the full map, and `get_harmonics(data, fundamental_freq=...)` estimates amplitudes at integer multiples of a fixed fundamental in the one-dimensional spectrum. `extract_harmonics` is a boolean. Replace invalid calls in the handbook, summary lines 602/1184, and complete guide lines 772–800. Correct the acronym to “optimally windowed chirp” and discuss broadband SAOS complex modulus extraction as a separate matched-input/output protocol with phase, strain normalization and inertial corrections. Label timing, window and error claims with their experimental conditions. The Planck taper exponent at lines 103–109 tends to positive infinity as $t\to0^+$ and negative infinity as $t\to(\varepsilon T)^-$; write explicit zero-outside values and define the untapered $r=0$ limit in the Tukey equation. Replace the incorrect claim that the single-channel transform provides the complex moduli needed by TTS. [Geri et al. OWCh protocol](https://doi.org/10.1103/PhysRevX.8.041042).

#### TR-04 (P0) — Mastercurve uses the reciprocal shift convention from the handbook and rejects its examples

**Status.** Handbook corrected and reciprocal shift factors independently checked.

`docs/source/transforms/mastercurve.rst:18–78,91–153,179–185` uses $\omega/a_T$, an exponential vertical factor, weighted interpolation and averaging with constrained optimization, and nonexistent options. `rheojax/transforms/mastercurve.py:112–168,704–787,789–836,838–1027,1124–1190` applies $\omega a_T$ or $t/a_T$ for WLF/Arrhenius/manual shifts, divides $y$ by $T/T_{ref}$ if `vertical_shift=True`, and concatenates and sorts samples. The model-free path fits pairwise power-law intersections and applies the inferred raw-axis multiplier in either domain. The arguments are `reference_temp=298.15` in K, `method`, WLF constants, `E_a`, `vertical_shift`, `auto_shift`; `optimize_shifts=True` raises. Source temperature is `data.metadata['temperature']`. Verify `transform(list)` versus `create_mastercurve(list, return_shifts=True)` and `create_mastercurve(..., merge=False)` separately in examples. Show optional explicit `optimize_wlf_parameters(datasets)`; distinguish its returned result from instance state and do not advertise unsupported monotonic bounds or averaging. Describe $C_1$ as dimensionless and $C_2$ in K, and document WLF validity near the reference range. Update `transforms/summary.rst:364–383,1112,1415,1503–1512`, `api/transforms.rst:46–60`, and Kelvin values in `transforms_complete.rst:945,1087,1206`. [Williams, Landel and Ferry](https://doi.org/10.1021/ja01619a008).

#### TR-05 (P0) — Distinguish experimental SRFS, the implemented SGR scaling, and the broken GUI route

**Status.** Detailed handbook and service corrected. Advanced guide examples remain open.

`docs/source/transforms/srfs.rst:25–48,55–119,128–171` interchanges strain amplitude, steady flow, and oscillatory frequency and gives $a\propto\dot\gamma^{-1/(x-1)}$, $b\propto\dot\gamma^{-1}$, neither of which matches the transform. Experimental SRFS fixes oscillatory strain-rate amplitude $\dot\gamma_0=\omega\gamma_0$ within each frequency sweep. The implemented SGR-motivated shift uses $a=(\dot\gamma/\dot\gamma_{ref})^{2-x}$ and multiplies the supplied x-axis, without scaling y. It requires a positive `reference_gamma_dot` per dataset in metadata, explicit `x` and `tau0` (the latter cancels from the formula), and `return_shifts=True` for the list result to include shifts. `auto_shift=True` without SGR parameters raises `NotImplementedError`. Show this using `rheojax/transforms/srfs.py:109–209,239–284,286–431,440–524`. Replace unavailable SRFS methods and arguments with the module-level `detect_shear_banding(gamma_dot, sigma)`, `compute_shear_band_coexistence(gamma_dot, sigma, gamma_dot_applied)`, and `evolve_thixotropy_lambda(t, gamma_dot, lambda_initial, k_build, k_break)`; describe the latter's actual kinetics and present the negative slope as a diagnostic for constitutive instability. Remove inverse inference of `x` from factors already computed using known `x` in `transforms/summary.rst:743–812` and `transforms_complete.rst:343–384,992–998`. Independently, `rheojax/gui/services/transform_service.py:707–737` calls `srfs.transform(data)` and unpacks a tuple without supplying required SGR parameters or setting `return_shifts`, so the documented GUI route is blocked in this checkout. Fix the caller and its GUI validation tests in a separate code change, or document the current limitation. [Wyss et al. experimental SRFS](https://doi.org/10.1103/PhysRevLett.98.238303).

#### TR-06 (P1) — Replace nonexistent SmoothDerivative backends and I/O

**Status.** Handbook corrected and options independently checked. Practical guide examples remain open.

`docs/source/transforms/smooth_derivative.rst:9–13,31–89,101–131` advertises penalized splines, Tikhonov, physical window seconds, nonexistent options and returning a dictionary from `transform(time=..., signal=...)`. `rheojax/transforms/smooth_derivative.py:96–166,196–266,320–409,410–512` differentiates a `RheoData` and returns `RheoData`; methods are `savgol`, `finite_diff`, `spline`, `total_variation`. SG uses `window_length` samples, `polyorder`, and `deriv`, with finite-difference fallback for short or nonuniform samples. The cubic spline interpolates sorted distinct knots without a roughness penalty. The path named `total_variation` is finite differences plus moving average and warns. Document the real method and limits, units, and optional moving-average passes; preserve an actually computed first derivative example and describe separate smoothing when the objective is smoothing-only. `deriv=0` raises. Synchronize `transforms/summary.rst:713–725,1403–1415`, `transforms_complete.rst:568–626`, `api/transforms.rst:125–147`, and `user_guide/04_practical_guides/modular_api.rst:350–398`.

#### TR-07 (P0) — SPP handbook uses dimensionally and physically incorrect transient moduli and outdated calls

**Status.** Handbook corrected. Yielding-trace validation and duplicate guide examples remain open.

`docs/source/transforms/spp.rst:33–49` substitutes the total path derivative $\dot\sigma/\dot\gamma$ and a derivative with units Pa·s for the two transient moduli. With $r=(\gamma,\dot\gamma/\omega,\sigma)$, use $B\propto \dot r\times\ddot r$ and $G'_t=-B_\gamma/B_\sigma$, $G''_t=-B_{\dot\gamma/\omega}/B_\sigma$. This yields constant $G',G''$ for a linear response, including strain extrema at which the total path derivative diverges. See `rheojax/utils/spp_kernels.py:739–786,1698–1724`, `docs/source/models/spp/spp_decomposer.rst:408–422`, and the main SPP advanced guide lines 274–291. The advanced guide contradicts that correct formula at 748–756. The current public transform takes one `RheoData` with stress in y and strain history in metadata for measured deformation, and exposes the arrays and scalars in `get_results()`; prefer `get_results()['core']['Gp_t']` and `Gpp_t` and clearly identify interpolation or reconstruction mode. Replace spurious constructor parameters and nonexistent result-object attributes/methods in `transforms/spp.rst:103–289` and summary lines 836–907. `G_cage` is an array, so plotting and float formatting in `spp_analysis.rst:471,739`, `models/spp/spp_decomposer.rst:1057–1062`, and `transforms_complete.rst:474–494,978` need an explicit representative statistic or plotted trajectory. Show implemented strain/rate stress estimators as operational markers, explicitly distinguish them from published cage rupture and reformation definitions, and qualify material-dependent claims about static/dynamic yield and rate dependence. Preserve the project's parity and equation verification references for these changes. [Rogers et al. SPP](https://doi.org/10.1122/1.3544591).

#### TR-08 (P0) — Spectrum inversion misreads a frequency axis tagged in Hz

**Status.** Unit normalization independently verified. MaxEnt peak fidelity remains open.

`docs/source/transforms/spectrum_inversion.rst:270–276` specifies seconds and rad/s correctly, but `rheojax/transforms/spectrum_inversion.py:83–168` uses raw `x` without converting tagged units. An analytic Maxwell spectrum peaked at 1.091 s with rad/s values, and 6.857 s with the same data expressed and tagged in Hz. Describe the required numeric units now and track a code-level normalize-or-reject decision, including s/min parity and explicit output units. The API at `api/transforms.rst:243–263` additionally promises GCV/L-curve and `G_e=None` estimation. Tikhonov uses GCV on an unconstrained surrogate and nonnegative least squares on the augmented ridge system, with degraded clipped-ridge fallback. `G_e=None` deliberately raises. MaxEnt uses a damped multiplicative step with data-scaled entropy weight and heuristic RSS feedback; the objective's RSS is unweighted, so no statistical chi-square interpretation in experimental units follows without a noise model. Reconcile `spectrum_inversion.rst:67–169,359–398` with these semantics. Its under-regularization recommendation should increase $\lambda$. Back-calculation should use the same positive $\Delta\ln\tau$ weights as the kernel (on the current uniform log grid use constant spacing at every point). The sample `append=` expression yields a negative or wrong last bin; constructing a new `PronyConversion` does not consume those (G_i). Reconstruct directly with the documented kernels, and show integrated peak mass and reconstruction error in addition to peak location. Document real y as a storage-only fit and keep positive-domain and inverse resolution qualifications.

#### TR-09 (P1) — Prony series equations are sound, but its numerical description is behind the code

**Status.** Handbook and transform units independently verified to $8.0\times10^{-16}$ relative on equivalent s/Pa and min/kPa input. The separate fractional fitter’s approximate active-set heuristic remains open for independent numerical characterization.

`docs/source/transforms/prony_conversion.rst:145–167,210,291–307,372–376` describes edge-based plateau estimates, includes the fitted grid endpoints, and suggests setting `G_e` directly or fixing negative estimates. `rheojax/transforms/prony_conversion.py:63–76,95–233,280–371` constructs interior, fixed log-spaced $\tau_i$, jointly fits nonnegative mode strengths and $G_e$ by NNLS, and chooses `max(5,min(N//5,20))` modes. Time and frequency x units are normalized to s and rad/s, while raw modulus values are used and conversion results get Pa labels. Require numeric Pa for now or add unit normalization with tests for Pa/kPa parity. Keep the correct analytical Maxwell-mode equations and use a nonzero plateau example. In the Prony→LVE example call `lve.transform(None)` or pass a `RheoData`; no-argument `transform()` is invalid under `rheojax/core/base.py:1224`. The API reference at `api/transforms.rst:215–217` credits `rheojax.utils.prony` for the fitting; the conversion module owns these NNLS kernels. Remove claims of direct conversion of arbitrary transient or creep data by this transform.

#### TR-10 (P0) — LVE startup asymptote and examples need correction

**Status.** Units and handbook corrected. Focused tests passed in both agents’ runs.

`docs/source/transforms/lve_envelope.rst:39–58` has the correct constant-rate startup equation. Its long-time solid description and unqualified dynamic-viscosity equation are wrong. When $G_e>0$, $\sigma^+(t)\sim\dot\gamma_0(G_et+\sum_iG_i\tau_i)$; constant-rate stress does not approach a finite steady state in this LVE model. The finite zero-shear viscosity $\eta_0=\sum_iG_i\tau_i$ applies for $G_e=0$. Simple shear onset should use shear strain $\gamma=\dot\gamma_0t$ unless an explicit finite-strain measure is defined. `rheojax/transforms/lve_envelope.py:59–159` defaults `G_e=None`, consults metadata and then falls back to zero; an explicit zero overrides metadata. `t_out` wins over input x, then comes the generated grid. Output values represent s and Pa for SI inputs, but the output `RheoData` leaves the unit fields unset. Fix no-argument examples in `lve_envelope.rst:154–157,201–209`, `prony_conversion.rst:307`, the summary and complete guide, and correct defaults and time-grid precedence in `api/transforms.rst:289–292`. Verify both a liquid plateau and a solid with a terminal stress-growth slope.

#### TR-11 (P1) — Cox–Merz needs units and a qualified result

**Status.** Open pending contract and cross-guide rechecks.

The empirical relationship, overlap-only log interpolation, and relative deviation in `docs/source/transforms/cox_merz.rst:13–96,119–168` agree with `rheojax/transforms/cox_merz.py:63–208`. Show `x_units` for the angular frequency and shear rate; tagged Hz is converted to rad/s and the flow ordinate is converted to SI, but the oscillatory modulus and shear-rate ordinate's x values are otherwise used as supplied. Require numeric modulus Pa and shear rate s⁻¹, and distinguish input test-mode from metadata used to disambiguate stress and viscosity. The `passes` flag says a mean deviation on the selected overlap grid is within the chosen threshold. It does not certify an empirical rule or every point, and clipping invalid or nonpositive viscosities to a small floor is numerically defined but scientifically uninformative. A synthetic Newtonian positive control and deliberately mismatched negative control would make the rule and its limits clear. [Cox and Merz](https://doi.org/10.1002/pol.1958.1202811812).

#### TR-12 (P1/P2) — Align cross-cutting examples and GUI with the transform contract

**Status.** SRFS service verified. Modular and pipeline guide API drift remains open.

In examples using `RheoData(..., test_mode=...)`, change constructor calls to `initial_test_mode=...` or explicit metadata (`rheojax/core/data.py:73–103`), preserving valid fitter arguments with the same spelling. Correct the registry names and constructor kwargs in `user_guide/04_practical_guides/pipeline_api.rst:120–143,325–391,745–756,848–877`; `Pipeline.transform` invokes a transform on its current dataset and unwraps tuple output, and `MastercurvePipeline(reference_temp=...)` takes only that workflow argument and returns the pipeline from `run` (`rheojax/pipeline/base.py:917–980`, `rheojax/pipeline/workflows.py:38–117`). Use the documented dedicated workflow or direct list API for multi-dataset transforms and verify metadata retention. In the GUI guide (`user_guide/06_gui/transforms.rst:12–112,127–128,173–205`), list actual fields per widget schema (`rheojax/gui/services/transform_service.py:117–231,485–559,625–737`), describe inverse FFT under FFT direction with required metadata, remove padding and unsupported TTS overlap/multistart claims, and reconcile typed-pair Cox–Merz and the other transform panels with the transform controller and service. FFT padding would densify the grid without improving physical resolution, even in software supporting it. Replace repeated default/algorithm tables with a concise chooser linked to each handbook and API; synchronize `docs/source/api_reference.rst:210–220` and type/metadata in `quickstart.rst:83–107`. Use independent examples with imports and synthetic arrays that can run without lab input.

### Coverage for recheck

| Sphinx page or transform section | Recheck |
|---|---|
| `transforms/index.rst` | Toctree contains all 11 registered implementation pages plus summary. Notebooks exist under `examples/transforms`; verify claims and examples through TR-01–TR-12. |
| `transforms/summary.rst` | All transform sections compared. High-impact duplicate inconsistencies include the mutation definition, SPP instantaneous moduli, SRFS scaling, unsupported flags/methods and composed examples. TR-01–TR-12. |
| `transforms/fft.rst` | Equations, supported operations, inverse limitations and units. TR-01. |
| `transforms/mastercurve.rst` | WLF and Arrhenius formula are consistent, reduced variables, vertical factor, algorithm, and example require changes. TR-04. |
| `transforms/mutation_number.rst` | Reported observable, attribution, thresholds and applications require rework around the implemented relaxation calculation. TR-02. |
| `transforms/owchirp.rst` | Separate external instrument protocol from implemented wavelet analysis. TR-03. |
| `transforms/smooth_derivative.rst` | Replace backend and parameter descriptions with actual numerical operators. TR-06. |
| `transforms/spp.rst` | Replace transient moduli, result schema and worked examples. TR-07. |
| `transforms/srfs.rst` | Fixed strain-rate amplitude theory, SGR implementation and standalone helpers. TR-05. |
| `transforms/prony_conversion.rst` | Correct fitting and units details. TR-09. |
| `transforms/spectrum_inversion.rst` | Regularization, quadrature, units and solver interpretation. TR-08. |
| `transforms/lve_envelope.rst` | Solid/liquid limits, data precedence and working calls. TR-10. |
| `transforms/cox_merz.rst` | Preserve main equations and current usage, qualify units and diagnostic. TR-11. |
| `api/transforms.rst`, `api_reference.rst` | Checked constructor tables and behavior against source, with changes in TR-01–TR-12. |
| `user_guide/03_advanced_topics/transforms_complete.rst` | All transform sections and compound workflows examined. Core scientific misuses in TR-01–TR-10. |
| `user_guide/03_advanced_topics/spp_analysis.rst`, `models/spp/spp_decomposer.rst`, `api/spp_models.rst` | Binormal ratios are the canonical cross-check. Fix contradictory limitations and array examples. TR-07. |
| `user_guide/06_gui/transforms.rst` | Screen contract compared to transform service and controller. TR-05, TR-12. |
| `user_guide/04_practical_guides/pipeline_api.rst`, `user_guide/04_practical_guides/modular_api.rst`, `quickstart.rst` | Transform call sections and handoff to fit reviewed. TR-06, TR-12. |

### Validation and acceptance

- The CPU transform suite passed 210 tests with 5 warnings in 162.73 s using `rtk env PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORM_NAME=cpu .venv/bin/python -m pytest -o addopts= -p no:cacheprovider tests/transforms -m 'not slow' -q`. The warnings were one cache-plugin configuration warning and four expected input-data warnings. No repository implementation was changed.
- Independent public-API CPU probes used an analytic 8 Hz sine, constant and exponential plateau relaxation, an SGR shift, one-mode Maxwell spectrum and a solid startup example. The raw FFT peak was 192 at 8 Hz for 128 samples of amplitude 3. Inverse maximum error was $1.78\times10^{-15}$; PSD matched SciPy periodogram to numerical precision. MutationNumber returned 0 and 1 for constant and plateau-plus-single-exponential relaxation. SRFS at 10 s⁻¹, reference 1 s⁻¹, $x=1.5$ and $\tau_0=0.01$ returned $\sqrt{10}$. Spectrum recovered 1.091 s with correctly scaled rad/s and 6.857 s when tagged Hz was supplied. LVE returned 302 Pa at 100 s for $G_e=3$, $G_1=2$, $\tau_1=1$, default shear rate 1 s⁻¹, and left its unit fields unset.
- Runtime calls confirmed the documented `LVEEnvelope(...).transform()` raises `TypeError`, `Mastercurve(optimize_shifts=True)` and `SRFS(auto_shift=True).transform([])` raise `NotImplementedError`, and `SmoothDerivative(deriv=0)` raises `ValueError`.
- The exact MaxEnt relaxation example in `spectrum_inversion.rst:320–334` does not recover the promised two peaks. On 100 samples of $5000e^{-t/0.1}+2000e^{-t/10}$ across 0.001–100 s, default MaxEnt with 80 grid points produced its largest local peaks at about 0.056 and 0.084 s, no local peak near 10 s, and a residual norm of 0.507 times the data norm. Do not promise peak recovery before running the chosen example and reporting reconstruction fidelity. The automatic default tau bounds for this probe are $10^{-4}$–$10^3$ s.
- The FFT handbook's written Kramers–Kronig signs at lines 167–169 are reversed for its negative-exponential forward transform and positive-loss modulus convention. A Maxwell element at $\omega=0$ gives $G'(0)-G_\infty=-G_0$, whereas the first printed integral gives $+G_0$. Verify both signed equations against the same analytic example after separating them from FFT capability claims.

Reproduce the one-mode Maxwell unit and two-mode MaxEnt probes with the project virtual environment on CPU:

```python
import numpy as np
from scipy.signal import find_peaks

from rheojax.core.data import RheoData
from rheojax.transforms import SpectrumInversion

omega = np.logspace(-2, 2, 51)
modulus = 1e4 * (omega**2 + 1j * omega) / (1 + omega**2)
for x, unit in [(omega, "rad/s"), (omega / (2 * np.pi), "Hz")]:
    data = RheoData(x=x, y=modulus, x_units=unit, domain="frequency")
    inversion = SpectrumInversion(
        method="tikhonov", source="oscillation", n_tau=80,
        regularization=0.01, G_e=0.0,
    )
    spectrum, _ = inversion.transform(data)
    print(unit, spectrum.x[np.argmax(spectrum.y)])

t = np.logspace(-3, 2, 100)
modulus = 5000 * np.exp(-t / 0.1) + 2000 * np.exp(-t / 10)
data = RheoData(x=t, y=modulus, x_units="s", y_units="Pa", domain="time")
inversion = SpectrumInversion(method="max_entropy", source="relaxation", n_tau=80)
spectrum, diagnostics = inversion.transform(data)
peaks, _ = find_peaks(spectrum.y)
print(spectrum.x[peaks])
print(diagnostics["spectrum_result"].residual_norm / np.linalg.norm(modulus))
```

The one-mode probe uses the default automatic tau bounds 0.001–1000 s on the rad/s input and 0.006283–6283 s on the equivalent Hz input, because the transform takes numerical reciprocals of the supplied axis before padding by a decade on each side.

- Run corrected snippets and compare against analytic controls. Use reciprocal WLF axis checks in time and frequency, periodogram parity at odd/even lengths, unit-aware transfer-function or Prony reconstructions, SPP elastic plus viscous sinusoids giving constant transient moduli, and matching/mismatching Cox–Merz data. Verify spline derivatives on a known nonuniform polynomial grid and wavelet harmonics using known fundamental and third-harmonic amplitudes.
- Fix scientific definitions and metadata contracts in the detailed pages first. Then update the API tables, summary, advanced workflows and GUI instructions from those contracts. Rebuild Sphinx with warnings captured, and run transform, pipeline, SPP parity, and GUI service tests after source-level fixes. Full GUI interaction and notebook execution were outside this pass.

## Correction and re-check plan

| Order | Owners and work | Acceptance evidence |
| --- | --- | --- |
| 1. Establish conventions and a baseline | Documentation maintainers record the target commit and dirty diff if present. Fix the shared definitions of $G^*,G,J,\eta^+,\eta^*$, shear versus tensile observables, engineering shear and invariant normalizations, Pa versus Pa·s and Pa·sᵅ, $f$ versus $\omega$, shift conventions, protocol inputs, initial conditions and signs. Reconcile the inventory. | Use one parameter/unit table per family. Run registry and public-entry checks on representative fixtures in every protocol appearing in a matrix. Confirm identical normalized input gives identical response after Hz conversion. |
| 2. Correct result-changing claims | Family maintainers resolve P0 model findings and C1–C4. For each disputed law, derive the result from a topology, tensor equation or cited reference. Include as applicable equilibrium versus transient response, aging and prehistory, tangent versus secant response, asymptotic regime, normalization and scalar observables. | Check exact elastic/viscous/Maxwell/Oldroyd-B and fractional order limits where applicable, dimensions on both sides, positive dissipation/passivity for admissible parameters, symmetry under shear reversal, and contract of each named entry point. Add a regression when current output violates the intended law. |
| 3. Correct transform contracts | Transform maintainers document input/output units, required channels and metadata, truncation and sample assumptions, amplitude/window scaling, positivity/regularization, and whether an advertised method is implemented. Resolve disagreements before updating examples and handbooks. | Reproduce each transform on a synthetic fixture with an independent expected output. Where inverse problems are nonunique, compare forward residuals on the measured window and show window/noise/regularization sensitivity. Check metadata and output shapes as well as values. |
| 4. Propagate the verified equations | Documentation maintainers update the canonical handbook first, then Sphinx summary, family guides, protocol tables, API docstrings, practical and GUI guides, verification reports and README. Retain historical reports with a dated link to the resolution and target version. | Every equation repeated elsewhere agrees with the canonical convention or links to it. Scriptable examples import and run with deterministic small data. User-facing labels distinguish textbook law, implemented approximation, calibration range, and planned capability. |
| 5. Verify and publish | Reviewers independently re-run P0/P1 checks, the focused model and transform suites, and a clean strict Sphinx build. Inspect rendered equations, cross-references and README science examples. | Close each finding individually with target revision, before/after evidence, source reference or derivation, reproducible command and expected result. Carry open derivations with their exact page/equation and reason into the next review. |

Start with `rtk proxy .venv/bin/sphinx-build -E -a -b html -W --keep-going docs/source /tmp/rheojax-review-html`. Select the repository's existing focused suites under `tests/models/`, `tests/transforms/`, and `tests/utils/` by changed family or algorithm. A successful Sphinx build proves documentation processing and cross-reference checks configured for that build. Numerical and dimensional acceptance comes from the cited derivations and public-path fixtures. Re-run empirical overlays against the source data with instrument conditions and a declared error metric when an accuracy claim depends on measurements.

### Implementation decisions that affect the documentation

| Decision | Candidate fix | Regression evidence |
| --- | --- | --- |
| Fractional Maxwell Liquid flow and solid steady-flow branches | Remove the spurious fractional flow dispatch or specify a finite-time rate-controlled observable with a separate protocol. Decide whether Zener/GMM branch-only results remain accessible and align warnings, units, fit and Bayesian handling. | Verify protocol rejection or a correctly normalized response across registry, array and `RheoData` prediction, and fitting paths. Check liquid and solid limits independently. |
| Fractional passivity and time units | Define coupled order/parameter domains for FMM, FZLL and Jeffreys. Resolve the nondimensionalization or coefficient units of FIKH/FMLIKH and document how existing fits map to the chosen convention. | Test positive storage/loss and limiting kernels across admissible parameters and reject or flag inadmissible sets. Compare equivalent physical timing in seconds and alternate units. |
| Signed-rate and yield contracts | Correct the ITT-MCT isotropic branch and establish the near-zero reference behavior for liquid and glass. Document cutoffs, sentinels and magnitudes in flow models, and reconcile Bingham stress and viscosity near its cutoff. | Sweep positive and negative rates on both sides of the isotropic branch, extend integration with the measured relaxation time, test reversal and compare viscosity with the stated stress/rate contract. |
| Spectrum inversion and forward reconstruction | Normalize supported units or reject mismatched units at the boundary. Quantify MaxEnt fidelity before presenting reconstructed peaks, revise the example, and preserve plateau handling. | Run the two probes in TR-08, compare equivalent SI and converted input, and report residual and peak recovery over documented noise levels and regularization choices. |
| SPP and SRFS observable names and interfaces | Choose and document the SPP operational markers or implement and test a physical event criterion. Pass required SRFS parameters and the requested return form through the GUI service. | A linear elastic cycle returns the declared markers with the expected units and a known yielding cycle exercises any separate event criterion. Execute the SRFS service on known rate-amplitude sweeps and verify both curve and shifts. |
| Reduced model versus literature model | Describe surrogate branches of ITT-MCT, SGR/GENERIC, Cates, fluidity and vitrimer models explicitly. Resolve kinetic parameters with no effect on a documented route, including HVNM's diffusion activation energy. | Compare callable branches to independent equilibria, asymptotes and published reference curves. For each fitted parameter, demonstrate sensitivity in at least one advertised observable. |

## Reproduction record

The README Python blocks were parsed with Python's `ast.parse`. The first syntax error was at line 525. CPU float64 synthetic checks exercised the public FFT, MutationNumber, SRFS and SPP transforms and the Maxwell oscillator. Inputs and observed values are recorded under C1–C4. For the SPP check, use $\gamma=0.5\sin(2\pi t)$, $\sigma=0.5[50\sin(2\pi t)+10\cos(2\pi t)]$ Pa, 100 Hz sampling, 1 Hz excitation, ten cycles, and `n_harmonics=5`. For the mutation check use uniform times from 0 to 80 s at 0.01 s spacing. For the FFT check use a 2 Hz sine, 100 Hz sampling, ten seconds, `window="none"` and `detrend=False`. For the linear-response check integrate the exponential transient via SciPy quadrature and compare the two modulus components at 0.01 and 100 rad/s. The default audit checks no constitutive calibration against independent raw rheometry.

For C8, use `VLBLocal().simulate_laos(t, gamma_0, omega)` with $G_0=100$ Pa, $k_d=1$ s⁻¹, $\omega=1$ rad/s and 25 periods sampled at 256 samples per period, excluding the terminal duplicate. Analyze the final four cycles. For $\gamma_0=0.1,1,4$ the shear $I_3/I_1$ stayed below $1.5\times10^{-7}$ and the normal second-harmonic amplitudes were 0.3162, 31.6228 and 505.965 Pa. The analytic coefficient at this frequency and rate is $100\gamma_0^2/\sqrt{10}$ Pa.

The baseline strict Sphinx HTML build ran with Sphinx 9.1.0 and MyST 5.1.0. It processed 187 sources and exited successfully with zero warnings (`rtk proxy .venv/bin/sphinx-build -b html -W --keep-going docs/source /tmp/rheojax-audit-html -w /tmp/rheojax-audit-sphinx-warnings.log`). The rendered tree includes the existing verification reports.

The targeted run `rtk proxy .venv/bin/pytest -q --no-cov tests/models/classical/test_maxwell.py tests/models/classical/test_zener.py tests/core/test_test_modes.py tests/utils/test_compatibility.py` passed 127 tests with six warnings. Two warnings arose in the covariance calculation for the Zener flow fit and four came from ambiguous reciprocal-second unit labels in test-mode detection. Zener flow identifies the Maxwell viscosity alone, so a routine covariance estimate over all its parameters is ill-conditioned. The tests exercise those paths, while the independent probes above establish the affected physical semantics.

For the solid GMM check, set one mode to `G_inf=1`, `G_1=2` Pa and `tau_1=1` s. At rate coordinates 1 and 2 s⁻¹, `predict(..., test_mode="flow_curve")` warned and returned `[2, 2]` Pa·s, while `model_function(..., test_mode="flow_curve")` returned the scalar 2 without that warning. The public ITT-MCT and spectrum unit probes also reproduced the numerical results under their respective findings.
