# RheoJAX Examples and Tutorials

Welcome to the RheoJAX example notebooks! This directory contains comprehensive, hands-on tutorials for learning the RheoJAX package.

## Overview

RheoJAX provides a unified framework for analyzing experimental rheology data with modern computational patterns. These examples progress from basic model fitting through advanced analysis techniques, all leveraging JAX acceleration and Bayesian inference.

**Key Features Demonstrated:**
- JAX-accelerated numerical optimization (5-270x speedup)
- Bayesian inference with full convergence diagnostics
- Flexible API design (Pipeline, Modular, Core layers)
- All 53 rheological models with examples across 22 families
- Advanced transforms for experimental data analysis (including SRFS, SPP)
- **Google Colab compatible** - all notebooks run directly on https://colab.google/

**218 Tutorial Notebooks** (all complete ✅) organized into 20 categories:
- **Basic Model Fitting** (5 notebooks ✅) - Fundamental rheological models
- **Transform Workflows** (13 notebooks ✅) - Data analysis techniques (FFT, TTS, SRFS, OWChirp, Cox-Merz, Prony, Spectrum Inversion, LVE Envelope, SPP)
- **Bayesian Inference** (9 notebooks ✅) - Uncertainty quantification (including SPP LAOS)
- **Advanced Workflows** (10 notebooks ✅) - Production patterns (including SGR and SPP)
- **I/O** (1 notebook ✅) - TRIOS complex modulus handling
- **DMT Thixotropic Models** (6 notebooks ✅) - Structural-kinetics thixotropy across all 6 protocols
- **EPM Mesoscopic Models** (6 notebooks ✅) - Elasto-Plastic Model for amorphous solids across 5 protocols + visualization
- **SGR Soft Glassy Models** (6 notebooks ✅) - Soft Glassy Rheology across all 6 protocols
- **STZ Amorphous Solid Models** (6 notebooks ✅) - Shear Transformation Zones across all 6 protocols
- **HL Hébraud-Lequeux Models** (6 notebooks ✅) - Mean-field elastoplastic model across all 6 protocols
- **Giesekus Viscoelastic Models** (7 notebooks ✅) - Nonlinear polymer rheology across all 6 protocols + normal stresses
- **Fluidity Models** (24 notebooks ✅) - Comprehensive suite for FluidityLocal, FluidityNonlocal, and Saramito EVP models (including shear banding)
- **IKH Isotropic-Kinematic Hardening Models** (12 notebooks ✅) - MIKH single-mode and MLIKH multi-mode with Armstrong-Frederick hardening
- **FIKH Fractional IKH Models** (12 notebooks ✅) - FIKH single-mode and FMLIKH multi-mode with Caputo fractional memory
- **ITT-MCT Mode-Coupling Theory Models** (12 notebooks ✅) - Schematic F₁₂ and Isotropic ISM models for colloidal glasses
- **TNT Transient Network Theory Models** (30 notebooks ✅) - 5 TNT model classes (SingleMode, Cates, LoopBridge, MultiSpecies, StickyRouse) across all 6 protocols
- **VLB Transient Network Models** (16 notebooks ✅) - 6 protocols + Bayesian + Bell + FENE + Nonlocal + NLSQ-to-NUTS
- **HVM Hybrid Vitrimer Models** (8 notebooks ✅) - 6 protocols (forward + NLSQ/NUTS) + architecture overview + multi-protocol fit demo
- **HVNM Vitrimer Nanocomposite Models** (9 notebooks ✅) - 6 protocols (forward + NLSQ/NUTS) + limiting-cases + data intake/QC + multi-protocol fit
- **Verification Suite** (20 notebooks ✅) - Cross-model validation (index + 6 protocol validators + 13 material-specific case studies)

## Prerequisites

**Required Knowledge:**
- Basic Python (variables, functions, lists, dictionaries)
- NumPy arrays and NumPy operations
- Matplotlib for basic plotting
- General understanding of rheology (viscosity, modulus, etc.)

**Required Installation:**
```bash
pip install rheojax
# For GPU acceleration (Linux + CUDA only):
pip install jax[cuda12-local]==0.8.0   # CUDA 12.x
pip install jax[cuda13-local]==0.8.0   # CUDA 13.x
```

See [CLAUDE.md](../CLAUDE.md) for detailed installation instructions.

## Learning Progression

We recommend following this learning path:

### Phase 1: Basic Model Fitting (Start Here!)

Learn fundamental model fitting with classical rheological models through hands-on examples that demonstrate the complete workflow: NLSQ optimization → Bayesian inference → ArviZ diagnostics.

| Notebook | Model | Test Mode | Time | Key Topics |
|----------|-------|-----------|------|------------|
| **[01-maxwell-fitting.ipynb](basic/01-maxwell-fitting.ipynb)** | Maxwell | Relaxation | 35 min | Pipeline API, NLSQ vs SciPy, NUTS warm-start, all 6 ArviZ plots |
| **[02-zener-fitting.ipynb](basic/02-zener-fitting.ipynb)** | Zener/SLS | Oscillation | 40 min | G'/G" frequency-domain fitting, finite equilibrium modulus |
| **[03-springpot-fitting.ipynb](basic/03-springpot-fitting.ipynb)** | SpringPot | Relaxation | 35 min | Fractional calculus, power-law decay, parameter correlations |
| **[04-bingham-fitting.ipynb](basic/04-bingham-fitting.ipynb)** | Bingham | Rotation | 30 min | Yield stress detection, flow curves, shear stress vs rate |
| **[05-power-law-fitting.ipynb](basic/05-power-law-fitting.ipynb)** | Power-Law | Rotation | 30 min | Shear-thinning/thickening, viscosity curves, non-Newtonian flow |

**Recommended Learning Path:**
1. Start with **01-maxwell-fitting** - establishes all core patterns (NLSQ, Bayesian, diagnostics)
2. Continue with **02-zener-fitting** - extends to frequency-domain and oscillation data
3. Choose **03-springpot** (fractional models) OR **04-bingham**/**05-power-law** (flow behavior) based on interest

**Prerequisites:**
- Python basics (variables, functions, imports)
- NumPy arrays and operations
- Basic matplotlib plotting
- Rheology fundamentals (stress, strain, viscosity, modulus)

**Total Time Investment:** 2.5-3 hours for all 5 notebooks

**Learning Outcomes:**
- Master Pipeline and Modular API patterns
- Understand NLSQ optimization advantages (5-270x speedup)
- Perform Bayesian inference with warm-start workflow
- Interpret all 6 ArviZ diagnostic plots (pair, forest, energy, autocorr, rank, ESS)
- Extract physically meaningful parameters with uncertainty quantification
- Recognize when Maxwell, Zener, SpringPot, Bingham, and Power-Law models are appropriate

### Phase 2: Transform Workflows

Apply advanced data transforms to experimental rheological data for enhanced analysis capabilities. These transforms extend basic model fitting with sophisticated signal processing, superposition principles, and material characterization metrics.

Learn how to preprocess data, extract frequency-domain information, construct mastercurves, quantify viscoelastic character, and analyze nonlinear responses.

| Notebook | Transform | Application | Time | Key Topics |
|----------|-----------|-------------|------|------------|
| **[01-fft-analysis.ipynb](transforms/01-fft-analysis.ipynb)** | FFT | Time→Frequency | 30 min | FFT principles, G'/G" extraction, Cole-Cole plots, Kramers-Kronig |
| **[02-mastercurve-tts.ipynb](transforms/02-mastercurve-tts.ipynb)** | Mastercurve | TTS with Real Data | 35 min | WLF equation (TRIOS data), shift factors, T_g estimation, quality metrics |
| **[02b-mastercurve-wlf-validation.ipynb](transforms/02b-mastercurve-wlf-validation.ipynb)** | WLF Validation | Synthetic TTS Validation | 25 min | Known WLF parameters, fractional model fitting, temperature predictions |
| **[03-mutation-number.ipynb](transforms/03-mutation-number.ipynb)** | Mutation Number | Material Classification | 30 min | Viscoelastic character Δ, gel point detection, integration methods |
| **[04-owchirp-laos-analysis.ipynb](transforms/04-owchirp-laos-analysis.ipynb)** | OWChirp/LAOS | Nonlinear Analysis | 40 min | Harmonic extraction, Lissajous curves, nonlinearity quantification |
| **[05-smooth-derivative.ipynb](transforms/05-smooth-derivative.ipynb)** | Savitzky-Golay | Noise-Robust Differentiation | 25 min | Local polynomial fitting, noise amplification, parameter optimization |
| **[06-mastercurve_auto_shift.ipynb](transforms/06-mastercurve_auto_shift.ipynb)** | Mastercurve | Automatic Shift Factors | 30 min | Power-law intersection, no WLF parameters required |
| **[07-srfs-strain-rate-superposition.ipynb](transforms/07-srfs-strain-rate-superposition.ipynb)** | SRFS | Strain-Rate Superposition | 35 min | Flow curve collapse, shift factors, shear banding detection, thixotropy |

**Recommended Learning Path:**
1. Start with **01-fft-analysis** - fundamental time↔frequency conversion for all rheologists
2. Continue with **02-mastercurve-tts** - essential for polymer melt characterization with real data
3. Try **02b-mastercurve-wlf-validation** - validate WLF extraction with known parameters
4. Choose **03-mutation-number** (gelation studies) OR **04-owchirp-laos** (nonlinear behavior) based on application
5. Complete with **05-smooth-derivative** - practical tool for noisy data analysis
6. Try **07-srfs-strain-rate-superposition** for flow curve analysis with SGR connection

**Prerequisites:**
- Phase 1 basic/ notebooks (understand model fitting workflow)
- Fourier analysis basics (for FFT and OWChirp notebooks)
- Complex modulus concepts (G', G", tan δ)
- Basic understanding of viscoelastic materials

**Total Time Investment:** 4-4.5 hours for all 8 notebooks

**Learning Outcomes:**
- Master FFT-based frequency-domain analysis from time-domain data
- Construct mastercurves via time-temperature superposition (WLF equation)
- Quantify material character using mutation number (solid vs fluid classification)
- Analyze nonlinear viscoelasticity with LAOS/OWChirp protocols
- Apply noise-robust differentiation to experimental data
- Chain multiple transforms in analysis workflows
- Interpret Cole-Cole plots, Lissajous curves, and shift factor plots
- Validate transform quality with diagnostic metrics (R², overlap error, harmonics)
- Apply SRFS to collapse flow curves and extract SGR noise temperature
- Detect shear banding and thixotropy in complex fluids

### Phase 3: Bayesian Inference Focus

Master Bayesian uncertainty quantification and advanced diagnostics with comprehensive ArviZ integration. This learning path builds on Phase 1 basics to provide complete Bayesian workflow capabilities.

| Notebook | Focus | Time | Key Topics |
|----------|-------|------|------------|
| **[01-bayesian-basics.ipynb](bayesian/01-bayesian-basics.ipynb)** | NUTS Workflow | 40 min | Warm-start from NLSQ, posterior sampling, credible intervals, R-hat/ESS diagnostics |
| **[02-prior-selection.ipynb](bayesian/02-prior-selection.ipynb)** | Prior Elicitation | 35 min | Transform parameter bounds to priors, weakly informative priors, prior sensitivity |
| **[03-convergence-diagnostics.ipynb](bayesian/03-convergence-diagnostics.ipynb)** | MCMC Diagnostics | 45 min | All 6 ArviZ plots (pair, forest, energy, autocorr, rank, ESS), divergence troubleshooting |
| **[04-model-comparison.ipynb](bayesian/04-model-comparison.ipynb)** | Model Selection | 40 min | WAIC, LOO, az.compare, Bayes factors, posterior predictive checks |
| **[05-uncertainty-propagation.ipynb](bayesian/05-uncertainty-propagation.ipynb)** | Uncertainty Quantification | 45 min | Derived quantities, parameter correlations, prediction bands, reporting guidelines |

**Recommended Learning Path:**
1. Start with **01-bayesian-basics** - complete NLSQ → NUTS workflow with Maxwell model
2. Continue with **02-prior-selection** - transform parameter bounds to informative Bayesian priors
3. Master **03-convergence-diagnostics** - all 6 ArviZ diagnostic plots for MCMC quality assessment
4. Learn **04-model-comparison** - select best model using WAIC/LOO with ArviZ compare
5. Complete with **05-uncertainty-propagation** - propagate uncertainty to derived quantities and predictions

**Prerequisites:**
- Phase 1 basic/ notebooks (understand NLSQ fitting workflow)
- Basic probability (Bayes' theorem, conditional probability)
- Familiarity with Maxwell, Zener, and SpringPot models
- Understanding of credible intervals vs confidence intervals

**Total Time Investment:** 3-3.5 hours for all 5 notebooks

**Learning Outcomes:**
- Master NLSQ → NUTS warm-start workflow (5-10x faster convergence)
- Transform parameter bounds to weakly informative priors
- Interpret all 6 ArviZ diagnostic plots:
  - **Pair plot**: Parameter correlations and identifiability
  - **Forest plot**: Credible intervals comparison across parameters
  - **Energy plot**: Detect problematic posterior geometry
  - **Autocorrelation plot**: Assess MCMC mixing quality
  - **Rank plot**: Modern convergence diagnostic (alternative to trace plots)
  - **ESS plot**: Quantify sampling efficiency per parameter
- Perform Bayesian model comparison with WAIC and LOO
- Propagate parameter uncertainty to derived quantities and predictions
- Generate prediction uncertainty bands with credible intervals
- Diagnose parameter identifiability via correlation analysis
- Report Bayesian results following scientific best practices

**Key Concepts:**
- **R-hat < 1.01**: Convergence diagnostic (between-chain vs within-chain variance)
- **ESS > 400**: Effective Sample Size (accounting for autocorrelation)
- **Divergences < 1%**: NUTS sampler quality metric
- **WAIC/LOO**: Information criteria for model comparison (lower is better)
- **Warm-start**: Initialize NUTS from NLSQ fit for faster convergence
- **Credible interval**: Bayesian uncertainty quantification (e.g., 95% CI)
- **Posterior predictive**: Predictions with full parameter uncertainty
- **Parameter correlation**: Identifies identifiability issues (|ρ| > 0.7)

### Phase 4: Advanced Workflows

Tackle complex, production-ready analysis patterns for advanced rheological characterization.

| Notebook | Focus | Time | Status | Key Topics |
|----------|-------|------|--------|------------|
| **[01-multi-technique-fitting.ipynb](advanced/01-multi-technique-fitting.ipynb)** | Constrained Fitting | 45 min | ✅ Complete | Simultaneous oscillation + relaxation, parameter consistency validation, cross-domain predictions, uncertainty reduction |
| **[02-batch-processing.ipynb](advanced/02-batch-processing.ipynb)** | Parallel Execution | 45-50 min | ✅ Complete | BatchPipeline API, 20-dataset processing, statistical aggregation, parameter distributions, HDF5 export, performance comparison |
| **[03-custom-models.ipynb](advanced/03-custom-models.ipynb)** | Model Development | 50-55 min | ✅ Complete | Complete 4-parameter Burgers model, BaseModel inheritance, registry integration, Bayesian capabilities, JIT optimization, testing |
| **[04-fractional-models-deep-dive.ipynb](advanced/04-fractional-models-deep-dive.ipynb)** | Fractional Calculus | 55-60 min | ✅ Complete | All 11 fractional models, Mittag-Leffler functions, model comparison (AIC/BIC), parameter interpretation, validation |
| **[05-performance-optimization.ipynb](advanced/05-performance-optimization.ipynb)** | GPU & JIT | 55-60 min | ✅ Complete | JAX JIT compilation, CPU vs GPU benchmarks, memory optimization, NLSQ vs scipy (5-270x), vmap vectorization, real case study |
| **[06-frequentist-model-selection.ipynb](advanced/06-frequentist-model-selection.ipynb)** | Frequentist Selection | 45 min | ✅ Complete | ModelComparisonPipeline, AIC/BIC information criteria, AIC weights, evidence ratios, complexity trade-offs |
| **[07-trios_chunked_reading_example.ipynb](advanced/07-trios_chunked_reading_example.ipynb)** | Large File I/O | 30 min | ✅ Complete | TRIOS auto-chunking, memory optimization, progress callbacks |
| **[08-generalized_maxwell_fitting.ipynb](advanced/08-generalized_maxwell_fitting.ipynb)** | Generalized Maxwell | 45 min | ✅ Complete | Multi-mode Prony series, element minimization, GMM optimization |
| **[09-sgr-soft-glassy-rheology.ipynb](advanced/09-sgr-soft-glassy-rheology.ipynb)** | SGR Models | 45 min | ✅ Complete | SGRConventional, SGRGeneric, noise temperature x, material classification, Bayesian inference |

**Recommended Learning Path:**
1. Start with **01-multi-technique-fitting** - builds on Phase 1 Maxwell/Zener knowledge
2. Continue with **02-batch-processing** - applies multi-technique patterns to multiple datasets
3. Explore **03-custom-models** - learn model development workflow
4. Study **04-fractional-models-deep-dive** - comprehensive fractional model coverage
5. Try **06-frequentist-model-selection** - compare with Bayesian model comparison from Phase 3
6. Learn **09-sgr-soft-glassy-rheology** - SGR models for soft glassy materials
7. Complete with **05-performance-optimization** - GPU acceleration and scaling

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting fundamentals)
- Phase 2 transforms/ notebooks (data processing workflows)
- Phase 3 bayesian/ notebooks (uncertainty quantification; especially for comparing model selection)
- Understanding of JAX acceleration concepts
- For notebook 05: GPU installation (Linux + CUDA only, optional)

**Total Time Investment:** ~7-8 hours for all 9 notebooks

**Learning Outcomes:**
- Master multi-technique constrained fitting for parameter consistency
- Process large batches of datasets efficiently (5-10x speedup via vmap)
- Create custom rheological models with automatic Bayesian capabilities
- Select appropriate fractional models based on data characteristics
- Optimize computational performance using GPU and JIT compilation
- Scale analyses to 10K+ data points efficiently
- Integrate RheoJAX into production workflows
- Apply SGR models to soft glassy materials (foams, emulsions, pastes)
- Interpret noise temperature x and classify material regimes

**GPU Requirements (Notebook 05):**
- **Linux + CUDA 12+ or 13+** (GPU acceleration not available on macOS/Windows)
- Installation: `make install-jax-gpu` or see [CLAUDE.md](../CLAUDE.md)
- GPU tests marked with `@pytest.mark.gpu` and skip gracefully if unavailable
- CPU-only execution provided as fallback in all notebooks

### Phase 5: DMT Thixotropic Models

Comprehensive tutorials for the de Souza Mendes-Thompson (DMT) structural-kinetics thixotropic model across all 6 rheological protocols with NLSQ → NUTS Bayesian inference pipelines.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-dmt-flow-curve.ipynb](dmt/01_dmt_flow_curve.ipynb)** | Flow curve | Real emulsion φ=0.80 | Exponential vs HB closure, equilibrium structure λ_eq(γ̇), closure comparison |
| **[02-dmt-startup-shear.ipynb](dmt/02_dmt_startup_shear.ipynb)** | Startup shear | Synthetic (calibrated) | Stress overshoot, Maxwell backbone, structure breakdown λ(t) |
| **[03-dmt-stress-relaxation.ipynb](dmt/03_dmt_stress_relaxation.ipynb)** | Relaxation | Real laponite clay | Structure recovery, multi-aging-time analysis, accelerating relaxation |
| **[04-dmt-creep.ipynb](dmt/04_dmt_creep.ipynb)** | Creep | Real mucus | Viscosity bifurcation, delayed yielding, Maxwell elastic jump |
| **[05-dmt-saos.ipynb](dmt/05_dmt_saos.ipynb)** | SAOS | Synthetic (calibrated) | G'/G'' crossover, preshear effects, identifiability limits, Cole-Cole |
| **[06-dmt-laos.ipynb](dmt/06_dmt_laos.ipynb)** | LAOS | Synthetic (calibrated) | Lissajous-Bowditch, Fourier harmonics, intra-cycle structure |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 02, 05, 06
2. **03-relaxation** and **04-creep** use independent real data and can be done in any order
3. Complete with **05-saos** and **06-laos** for linear/nonlinear oscillatory analysis

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Real: emulsion flow curve, laponite clay relaxation (5 aging times), mucus creep compliance
- Synthetic: startup, SAOS, and LAOS from parameters calibrated to the real emulsion data (3% noise)

### Phase 6: EPM Mesoscopic Models

Comprehensive tutorials for the Elasto-Plastic Model (EPM) — a mesoscopic approach for amorphous solids (glasses, gels, dense emulsions) with lattice-based plastic avalanche dynamics.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-epm-flow-curve.ipynb](epm/01_epm_flow_curve.ipynb)** | Flow curve | Real emulsion φ=0.80 | NLSQ→NUTS, Eshelby propagator, disorder distribution, TensorialEPM N₁ |
| **[02-epm-saos.ipynb](epm/02_epm_saos.ipynb)** | SAOS | Real polystyrene | G'/G'' from disorder, Cole-Cole, crossover frequency ω_c |
| **[03-epm-startup.ipynb](epm/03_epm_startup.ipynb)** | Startup shear | Synthetic (calibrated) | Stress overshoot, avalanche onset, N₁(t) evolution, parameter recovery |
| **[04-epm-creep.ipynb](epm/04_epm_creep.ipynb)** | Creep | Real mucus | Bounded vs unbounded creep, yield stress estimation |
| **[05-epm-relaxation.ipynb](epm/05_epm_relaxation.ipynb)** | Relaxation | Real polystyrene | Disorder-induced multi-relaxation, relaxation spectrum, SAOS comparison |
| **[06-epm-visualization.ipynb](epm/06_epm_visualization.ipynb)** | All | Synthetic | Visualization gallery, tensorial fields, von Mises, animations |

**Recommended Order:**
1. Start with **01-flow-curve** — establishes EPM physics and calibrates parameters for Notebook 03
2. **02-saos**, **04-creep**, and **05-relaxation** use independent real data (any order)
3. Complete with **06-visualization** for lattice stress field analysis

**Models:**
- **LatticeEPM**: Scalar stress field, full NLSQ + Bayesian fitting
- **TensorialEPM**: 3-component stress tensor [σ_xx, σ_yy, σ_xy], forward predictions only (N₁)

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Real: emulsion flow curve, polystyrene SAOS, mucus creep, polystyrene relaxation
- Synthetic: startup from parameters calibrated to the real emulsion data (3% noise)

### Phase 7: SGR Soft Glassy Rheology

Comprehensive tutorials for the Soft Glassy Rheology (SGR) model — a statistical mechanics framework for soft glassy materials (foams, emulsions, pastes, colloidal suspensions) controlled by noise temperature x.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-sgr-flow-curve.ipynb](sgr/01_sgr_flow_curve.ipynb)** | Flow curve | Real emulsions (6 φ) | Volume fraction sweep x(φ), phase regime, shear banding, SGRGeneric |
| **[02-sgr-stress-relaxation.ipynb](sgr/02_sgr_stress_relaxation.ipynb)** | Relaxation | Real laponite clay (5 aging times) | Power-law G(t)~t^(x-2), aging sweep x(t_wait), thermodynamic consistency |
| **[03-sgr-saos.ipynb](sgr/03_sgr_saos.ipynb)** | SAOS | Real chia seed gel | Phase regime exploration, power-law scaling, Cole-Cole, SGRGeneric |
| **[04-sgr-creep.ipynb](sgr/04_sgr_creep.ipynb)** | Creep | Real mucus | Power-law J(t)~t^(2-x), limited-data Bayesian inference |
| **[05-sgr-startup.ipynb](sgr/05_sgr_startup.ipynb)** | Startup | Synthetic (calibrated) | Stress growth η⁺(t), dynamic_x thixotropy, evolve_x() |
| **[06-sgr-laos.ipynb](sgr/06_sgr_laos.ipynb)** | LAOS | Synthetic (calibrated) | Lissajous curves, Fourier harmonics, Chebyshev decomposition |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 05 and 06
2. **02-relaxation**, **03-saos**, and **04-creep** use independent real data (any order)
3. Complete with **05-startup** and **06-laos** for nonlinear protocols

**Models:**
- **SGRConventional** (Sollich 1998): Primary model in all 6 notebooks, all protocols
- **SGRGeneric** (Fuereder & Ilg 2013): Thermodynamic GENERIC framework, compared in NB 01-03

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Real: emulsion flow curves (6 volume fractions), laponite clay relaxation (5 aging times), chia seed gel SAOS, mucus creep
- Synthetic: startup and LAOS from parameters calibrated to real emulsion data (3% noise)

### Phase 8: STZ Shear Transformation Zone Models

Comprehensive tutorials for the Shear Transformation Zone (STZ) model — a microscopic theory for plastic flow in amorphous solids (metallic glasses, colloidal glasses, dense emulsions) based on effective temperature dynamics.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-stz-flow-curve.ipynb](stz/01_stz_flow_curve.ipynb)** | Flow curve | Synthetic (arctanh) | Arctanh formula, C/T kernels, chi_inf activation, 4-parameter steady state |
| **[02-stz-startup-shear.ipynb](stz/02_stz_startup_shear.ipynb)** | Startup shear | Synthetic (calibrated) | Stress overshoot, chi evolution, Lambda dynamics, variant comparison |
| **[03-stz-stress-relaxation.ipynb](stz/03_stz_stress_relaxation.ipynb)** | Relaxation | Real laponite clay (5 ages) | Physical aging, chi_inf(t_wait), STZ vs SGR comparison |
| **[04-stz-creep.ipynb](stz/04_stz_creep.ipynb)** | Creep | Real mucus | Yield bifurcation, sub-yield vs super-yield, chi trajectory |
| **[05-stz-saos.ipynb](stz/05_stz_saos.ipynb)** | SAOS | Real polystyrene (ps145) | Maxwell approximation, tau_eff, crossover, Cole-Cole |
| **[06-stz-laos.ipynb](stz/06_stz_laos.ipynb)** | LAOS | Synthetic (calibrated) | Lissajous curves, Fourier harmonics I3/I1, variant comparison |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 02 and 06
2. **03-relaxation**, **04-creep**, and **05-saos** use independent real data (any order)
3. Complete with **06-laos** for nonlinear oscillatory analysis

**Models:**
- **STZConventional**: 3 variants (minimal/standard/full) controlling state variable complexity

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Synthetic: flow curve (NB01, arctanh formula with known params), startup (NB02) and LAOS (NB06) from NB01 params (3% noise)
- Real: laponite clay relaxation (5 aging times), mucus creep, polystyrene SAOS

### Phase 9: HL Hébraud-Lequeux Models

Comprehensive tutorials for the Hébraud-Lequeux (HL) mean-field elastoplastic model — a mesoscopic approach for yield-stress fluids (emulsions, foams, pastes, colloidal glasses) based on stress block dynamics with stochastic yielding.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-hl-flow-curve.ipynb](hl/01_hl_flow_curve.ipynb)** | Flow curve | Real emulsion (6 φ) | Yield stress extraction, volume fraction sweep α(φ), P(glass) |
| **[02-hl-relaxation.ipynb](hl/02_hl_relaxation.ipynb)** | Relaxation | Real laponite clay (5 t_w) | Incomplete relaxation, aging sweep α(t_w), glass signature |
| **[03-hl-creep.ipynb](hl/03_hl_creep.ipynb)** | Creep | Real polystyrene (5 T) | Delayed yielding, temperature sweep α(T), identifiability |
| **[04-hl-saos.ipynb](hl/04_hl_saos.ipynb)** | SAOS | Synthetic (calibrated) | G'/G'' analysis, glass vs fluid, Cole-Cole plots |
| **[05-hl-startup.ipynb](hl/05_hl_startup.ipynb)** | Startup | Synthetic (calibrated) | Stress overshoot, τ from transients, shear rate effects |
| **[06-hl-laos.ipynb](hl/06_hl_laos.ipynb)** | LAOS | Synthetic (calibrated) | Lissajous curves, Fourier harmonics I₃/I₁, nonlinearity |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 04-06
2. **02-relaxation** and **03-creep** use independent real data (any order)
3. Complete with **04-saos**, **05-startup**, and **06-laos** for oscillatory/transient analysis

**Key Physics:**
- **Coupling parameter α**: Controls glass (α < 0.5) vs fluid (α ≥ 0.5) behavior
- **P(glass) = P(α < 0.5)**: Bayesian phase classification from posteriors
- **Incomplete relaxation**: Glass phase signature (G(t→∞) > 0)

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Real: emulsion flow curves (6 volume fractions), laponite clay relaxation (5 aging times), polystyrene creep (5 temperatures)
- Synthetic: SAOS, startup, and LAOS from parameters calibrated to real emulsion data (3% noise)

### Phase 10: Giesekus Viscoelastic Models

Comprehensive tutorials for the Giesekus viscoelastic constitutive model — a nonlinear extension of the Maxwell/UCM model with a quadratic stress term (τ·τ) that captures shear-thinning, normal stress differences, and stress overshoot phenomena in polymer solutions and melts.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-giesekus-flow-curve.ipynb](giesekus/01_giesekus_flow_curve.ipynb)** | Flow curve | Real emulsion φ=0.80 | Shear-thinning from τ·τ term, Wi_c ≈ 1/√α, single vs multi-mode |
| **[02-giesekus-saos.ipynb](giesekus/02_giesekus_saos.ipynb)** | SAOS | Real polystyrene | α-independent linear regime, Cole-Cole plot, crossover ω_c |
| **[03-giesekus-startup.ipynb](giesekus/03_giesekus_startup.ipynb)** | Startup shear | Synthetic (calibrated) | Stress overshoot vs Wi, effect of α, transient nonlinearity |
| **[04-giesekus-normal-stresses.ipynb](giesekus/04_giesekus_normal_stresses.ipynb)** | Normal stresses | Synthetic | **N₂/N₁ = -α/2 relation**, α extraction, rod climbing, die swell |
| **[05-giesekus-creep.ipynb](giesekus/05_giesekus_creep.ipynb)** | Creep | Real mucus | J(t) compliance, elastic + viscous contributions |
| **[06-giesekus-relaxation.ipynb](giesekus/06_giesekus_relaxation.ipynb)** | Relaxation | Real polymer | Faster-than-Maxwell decay due to τ·τ dissipation |
| **[07-giesekus-laos.ipynb](giesekus/07_giesekus_laos.ipynb)** | LAOS | Synthetic (calibrated) | Lissajous-Bowditch curves, Fourier harmonics I₃/I₁ |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 03, 04, 07
2. **02-saos** demonstrates α is NOT identifiable from linear oscillation
3. **04-normal-stresses** shows the unique N₂/N₁ = -α/2 route to α
4. **05-creep** and **06-relaxation** use independent real data (any order)
5. Complete with **07-laos** for full nonlinear oscillatory analysis

**Key Physics:**
- **Mobility parameter α**: Controls shear-thinning (0 = UCM, 0.5 = maximum thinning)
- **N₂/N₁ = -α/2**: Exact theoretical relation (shear-rate independent)
- **Critical Weissenberg**: Wi_c ≈ 1/√α for shear-thinning onset
- **Faster relaxation**: τ·τ term provides additional dissipation

**Models:**
- **GiesekusSingleMode**: Primary model (4 parameters: η_p, λ, α, η_s)
- **GiesekusMultiMode**: Prony spectrum for broad relaxation (NB01, NB02)

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data sources:**
- Real: emulsion flow curve (φ=0.80), polystyrene SAOS (T=145°C), mucus creep, polymer relaxation
- Synthetic: startup, normal stresses, and LAOS from NB01-calibrated parameters (3% noise)

## Quick Reference

### By Topic

| Topic | Notebook | Category | Status |
|-------|----------|----------|--------|
| Maxwell Model | [basic/01-maxwell-fitting](basic/01-maxwell-fitting.ipynb) | Basic | ✅ Complete |
| Zener (SLS) Model | [basic/02-zener-fitting](basic/02-zener-fitting.ipynb) | Basic | ✅ Complete |
| SpringPot Fractional Element | [basic/03-springpot-fitting](basic/03-springpot-fitting.ipynb) | Basic | ✅ Complete |
| Bingham Plastic (Yield Stress) | [basic/04-bingham-fitting](basic/04-bingham-fitting.ipynb) | Basic | ✅ Complete |
| Power-Law Fluids | [basic/05-power-law-fitting](basic/05-power-law-fitting.ipynb) | Basic | ✅ Complete |
| FFT Analysis | [transforms/01-fft-analysis](transforms/01-fft-analysis.ipynb) | Transforms | ✅ Complete |
| Mastercurve TTS | [transforms/02-mastercurve-tts](transforms/02-mastercurve-tts.ipynb) | Transforms | ✅ Complete |
| Mutation Number | [transforms/03-mutation-number](transforms/03-mutation-number.ipynb) | Transforms | ✅ Complete |
| OWChirp LAOS | [transforms/04-owchirp-laos-analysis](transforms/04-owchirp-laos-analysis.ipynb) | Transforms | ✅ Complete |
| Smooth Derivative | [transforms/05-smooth-derivative](transforms/05-smooth-derivative.ipynb) | Transforms | ✅ Complete |
| Auto Shift Factors | [transforms/06-mastercurve_auto_shift](transforms/06-mastercurve_auto_shift.ipynb) | Transforms | ✅ Complete |
| SRFS Transform | [transforms/07-srfs-strain-rate-superposition](transforms/07-srfs-strain-rate-superposition.ipynb) | Transforms | ✅ Complete |
| Bayesian Basics | [bayesian/01-bayesian-basics](bayesian/01-bayesian-basics.ipynb) | Bayesian | ✅ Complete |
| Prior Selection | [bayesian/02-prior-selection](bayesian/02-prior-selection.ipynb) | Bayesian | ✅ Complete |
| Diagnostics | [bayesian/03-convergence-diagnostics](bayesian/03-convergence-diagnostics.ipynb) | Bayesian | ✅ Complete |
| Model Comparison | [bayesian/04-model-comparison](bayesian/04-model-comparison.ipynb) | Bayesian | ✅ Complete |
| Uncertainty Propagation | [bayesian/05-uncertainty-propagation](bayesian/05-uncertainty-propagation.ipynb) | Bayesian | ✅ Complete |
| Bayesian Workflow Demo | [bayesian/06-bayesian_workflow_demo](bayesian/06-bayesian_workflow_demo.ipynb) | Bayesian | ✅ Complete |
| GMM Bayesian | [bayesian/07-gmm_bayesian_workflow](bayesian/07-gmm_bayesian_workflow.ipynb) | Bayesian | ✅ Complete |
| Multi-Technique | [advanced/01-multi-technique-fitting](advanced/01-multi-technique-fitting.ipynb) | Advanced | ✅ Complete |
| Batch Processing | [advanced/02-batch-processing](advanced/02-batch-processing.ipynb) | Advanced | ✅ Complete |
| Custom Models | [advanced/03-custom-models](advanced/03-custom-models.ipynb) | Advanced | ✅ Complete |
| Fractional Models | [advanced/04-fractional-models-deep-dive](advanced/04-fractional-models-deep-dive.ipynb) | Advanced | ✅ Complete |
| Performance | [advanced/05-performance-optimization](advanced/05-performance-optimization.ipynb) | Advanced | ✅ Complete |
| Model Selection | [advanced/06-frequentist-model-selection](advanced/06-frequentist-model-selection.ipynb) | Advanced | ✅ Complete |
| TRIOS Chunking | [advanced/07-trios_chunked_reading_example](advanced/07-trios_chunked_reading_example.ipynb) | Advanced | ✅ Complete |
| Generalized Maxwell | [advanced/08-generalized_maxwell_fitting](advanced/08-generalized_maxwell_fitting.ipynb) | Advanced | ✅ Complete |
| SGR Models | [advanced/09-sgr-soft-glassy-rheology](advanced/09-sgr-soft-glassy-rheology.ipynb) | Advanced | ✅ Complete |
| DMT Flow Curve | [dmt/01-dmt-flow-curve](dmt/01_dmt_flow_curve.ipynb) | DMT | ✅ Complete |
| DMT Startup Shear | [dmt/02-dmt-startup-shear](dmt/02_dmt_startup_shear.ipynb) | DMT | ✅ Complete |
| DMT Stress Relaxation | [dmt/03-dmt-stress-relaxation](dmt/03_dmt_stress_relaxation.ipynb) | DMT | ✅ Complete |
| DMT Creep | [dmt/04-dmt-creep](dmt/04_dmt_creep.ipynb) | DMT | ✅ Complete |
| DMT SAOS | [dmt/05-dmt-saos](dmt/05_dmt_saos.ipynb) | DMT | ✅ Complete |
| DMT LAOS | [dmt/06-dmt-laos](dmt/06_dmt_laos.ipynb) | DMT | ✅ Complete |
| EPM Flow Curve | [epm/01-epm-flow-curve](epm/01_epm_flow_curve.ipynb) | EPM | ✅ Complete |
| EPM SAOS | [epm/02-epm-saos](epm/02_epm_saos.ipynb) | EPM | ✅ Complete |
| EPM Startup | [epm/03-epm-startup](epm/03_epm_startup.ipynb) | EPM | ✅ Complete |
| EPM Creep | [epm/04-epm-creep](epm/04_epm_creep.ipynb) | EPM | ✅ Complete |
| EPM Relaxation | [epm/05-epm-relaxation](epm/05_epm_relaxation.ipynb) | EPM | ✅ Complete |
| EPM Visualization | [epm/06-epm-visualization](epm/06_epm_visualization.ipynb) | EPM | ✅ Complete |
| SGR Flow Curve | [sgr/01-sgr-flow-curve](sgr/01_sgr_flow_curve.ipynb) | SGR | ✅ Complete |
| SGR Stress Relaxation | [sgr/02-sgr-stress-relaxation](sgr/02_sgr_stress_relaxation.ipynb) | SGR | ✅ Complete |
| SGR SAOS | [sgr/03-sgr-saos](sgr/03_sgr_saos.ipynb) | SGR | ✅ Complete |
| SGR Creep | [sgr/04-sgr-creep](sgr/04_sgr_creep.ipynb) | SGR | ✅ Complete |
| SGR Startup | [sgr/05-sgr-startup](sgr/05_sgr_startup.ipynb) | SGR | ✅ Complete |
| SGR LAOS | [sgr/06-sgr-laos](sgr/06_sgr_laos.ipynb) | SGR | ✅ Complete |
| STZ Flow Curve | [stz/01-stz-flow-curve](stz/01_stz_flow_curve.ipynb) | STZ | ✅ Complete |
| STZ Startup Shear | [stz/02-stz-startup-shear](stz/02_stz_startup_shear.ipynb) | STZ | ✅ Complete |
| STZ Stress Relaxation | [stz/03-stz-stress-relaxation](stz/03_stz_stress_relaxation.ipynb) | STZ | ✅ Complete |
| STZ Creep | [stz/04-stz-creep](stz/04_stz_creep.ipynb) | STZ | ✅ Complete |
| STZ SAOS | [stz/05-stz-saos](stz/05_stz_saos.ipynb) | STZ | ✅ Complete |
| STZ LAOS | [stz/06-stz-laos](stz/06_stz_laos.ipynb) | STZ | ✅ Complete |
| HL Flow Curve | [hl/01-hl-flow-curve](hl/01_hl_flow_curve.ipynb) | HL | ✅ Complete |
| HL Relaxation | [hl/02-hl-relaxation](hl/02_hl_relaxation.ipynb) | HL | ✅ Complete |
| HL Creep | [hl/03-hl-creep](hl/03_hl_creep.ipynb) | HL | ✅ Complete |
| HL SAOS | [hl/04-hl-saos](hl/04_hl_saos.ipynb) | HL | ✅ Complete |
| HL Startup | [hl/05-hl-startup](hl/05_hl_startup.ipynb) | HL | ✅ Complete |
| HL LAOS | [hl/06-hl-laos](hl/06_hl_laos.ipynb) | HL | ✅ Complete |
| Giesekus Flow Curve | [giesekus/01-giesekus-flow-curve](giesekus/01_giesekus_flow_curve.ipynb) | Giesekus | ✅ Complete |
| Giesekus SAOS | [giesekus/02-giesekus-saos](giesekus/02_giesekus_saos.ipynb) | Giesekus | ✅ Complete |
| Giesekus Startup Shear | [giesekus/03-giesekus-startup](giesekus/03_giesekus_startup.ipynb) | Giesekus | ✅ Complete |
| Giesekus Normal Stresses | [giesekus/04-giesekus-normal-stresses](giesekus/04_giesekus_normal_stresses.ipynb) | Giesekus | ✅ Complete |
| Giesekus Creep | [giesekus/05-giesekus-creep](giesekus/05_giesekus_creep.ipynb) | Giesekus | ✅ Complete |
| Giesekus Relaxation | [giesekus/06-giesekus-relaxation](giesekus/06_giesekus_relaxation.ipynb) | Giesekus | ✅ Complete |
| Giesekus LAOS | [giesekus/07-giesekus-laos](giesekus/07_giesekus_laos.ipynb) | Giesekus | ✅ Complete |
| MIKH Flow Curve | [ikh/01-mikh-flow-curve](ikh/01_mikh_flow_curve.ipynb) | IKH | ✅ Complete |
| MIKH Startup Shear | [ikh/02-mikh-startup-shear](ikh/02_mikh_startup_shear.ipynb) | IKH | ✅ Complete |
| MIKH Stress Relaxation | [ikh/03-mikh-stress-relaxation](ikh/03_mikh_stress_relaxation.ipynb) | IKH | ✅ Complete |
| MIKH Creep | [ikh/04-mikh-creep](ikh/04_mikh_creep.ipynb) | IKH | ✅ Complete |
| MIKH SAOS | [ikh/05-mikh-saos](ikh/05_mikh_saos.ipynb) | IKH | ✅ Complete |
| MIKH LAOS | [ikh/06-mikh-laos](ikh/06_mikh_laos.ipynb) | IKH | ✅ Complete |
| MLIKH Flow Curve | [ikh/07-mlikh-flow-curve](ikh/07_mlikh_flow_curve.ipynb) | IKH | ✅ Complete |
| MLIKH Startup Shear | [ikh/08-mlikh-startup-shear](ikh/08_mlikh_startup_shear.ipynb) | IKH | ✅ Complete |
| MLIKH Stress Relaxation | [ikh/09-mlikh-stress-relaxation](ikh/09_mlikh_stress_relaxation.ipynb) | IKH | ✅ Complete |
| MLIKH Creep | [ikh/10-mlikh-creep](ikh/10_mlikh_creep.ipynb) | IKH | ✅ Complete |
| MLIKH SAOS | [ikh/11-mlikh-saos](ikh/11_mlikh_saos.ipynb) | IKH | ✅ Complete |
| MLIKH LAOS | [ikh/12-mlikh-laos](ikh/12_mlikh_laos.ipynb) | IKH | ✅ Complete |
| FIKH Flow Curve | [fikh/01-fikh-flow-curve](fikh/01_fikh_flow_curve.ipynb) | FIKH | ✅ Complete |
| FIKH Startup Shear | [fikh/02-fikh-startup-shear](fikh/02_fikh_startup_shear.ipynb) | FIKH | ✅ Complete |
| FIKH Stress Relaxation | [fikh/03-fikh-stress-relaxation](fikh/03_fikh_stress_relaxation.ipynb) | FIKH | ✅ Complete |
| FIKH Creep | [fikh/04-fikh-creep](fikh/04_fikh_creep.ipynb) | FIKH | ✅ Complete |
| FIKH SAOS | [fikh/05-fikh-saos](fikh/05_fikh_saos.ipynb) | FIKH | ✅ Complete |
| FIKH LAOS | [fikh/06-fikh-laos](fikh/06_fikh_laos.ipynb) | FIKH | ✅ Complete |
| FMLIKH Flow Curve | [fikh/07-fmlikh-flow-curve](fikh/07_fmlikh_flow_curve.ipynb) | FIKH | ✅ Complete |
| FMLIKH Startup Shear | [fikh/08-fmlikh-startup-shear](fikh/08_fmlikh_startup_shear.ipynb) | FIKH | ✅ Complete |
| FMLIKH Stress Relaxation | [fikh/09-fmlikh-stress-relaxation](fikh/09_fmlikh_stress_relaxation.ipynb) | FIKH | ✅ Complete |
| FMLIKH Creep | [fikh/10-fmlikh-creep](fikh/10_fmlikh_creep.ipynb) | FIKH | ✅ Complete |
| FMLIKH SAOS | [fikh/11-fmlikh-saos](fikh/11_fmlikh_saos.ipynb) | FIKH | ✅ Complete |
| FMLIKH LAOS | [fikh/12-fmlikh-laos](fikh/12_fmlikh_laos.ipynb) | FIKH | ✅ Complete |
| ITT-MCT Schematic Flow Curve | [itt_mct/01-schematic-flow-curve](itt_mct/01_schematic_flow_curve.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Schematic Startup | [itt_mct/02-schematic-startup-shear](itt_mct/02_schematic_startup_shear.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Schematic Relaxation | [itt_mct/03-schematic-stress-relaxation](itt_mct/03_schematic_stress_relaxation.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Schematic Creep | [itt_mct/04-schematic-creep](itt_mct/04_schematic_creep.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Schematic SAOS | [itt_mct/05-schematic-saos](itt_mct/05_schematic_saos.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Schematic LAOS | [itt_mct/06-schematic-laos](itt_mct/06_schematic_laos.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic Flow Curve | [itt_mct/07-isotropic-flow-curve](itt_mct/07_isotropic_flow_curve.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic Startup | [itt_mct/08-isotropic-startup-shear](itt_mct/08_isotropic_startup_shear.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic Relaxation | [itt_mct/09-isotropic-stress-relaxation](itt_mct/09_isotropic_stress_relaxation.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic Creep | [itt_mct/10-isotropic-creep](itt_mct/10_isotropic_creep.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic SAOS | [itt_mct/11-isotropic-saos](itt_mct/11_isotropic_saos.ipynb) | ITT-MCT | ✅ Complete |
| ITT-MCT Isotropic LAOS | [itt_mct/12-isotropic-laos](itt_mct/12_isotropic_laos.ipynb) | ITT-MCT | ✅ Complete |
| TNT SingleMode Flow Curve | [tnt/01-tnt-single-mode-flow-curve](tnt/01_tnt_single_mode_flow_curve.ipynb) | TNT | ✅ Complete |
| TNT SingleMode Startup | [tnt/02-tnt-single-mode-startup](tnt/02_tnt_single_mode_startup.ipynb) | TNT | ✅ Complete |
| TNT SingleMode Relaxation | [tnt/03-tnt-single-mode-relaxation](tnt/03_tnt_single_mode_relaxation.ipynb) | TNT | ✅ Complete |
| TNT SingleMode Creep | [tnt/04-tnt-single-mode-creep](tnt/04_tnt_single_mode_creep.ipynb) | TNT | ✅ Complete |
| TNT SingleMode SAOS | [tnt/05-tnt-single-mode-saos](tnt/05_tnt_single_mode_saos.ipynb) | TNT | ✅ Complete |
| TNT SingleMode LAOS | [tnt/06-tnt-single-mode-laos](tnt/06_tnt_single_mode_laos.ipynb) | TNT | ✅ Complete |
| TNT Cates Flow Curve | [tnt/07-tnt-cates-flow-curve](tnt/07_tnt_cates_flow_curve.ipynb) | TNT | ✅ Complete |
| TNT Cates Startup | [tnt/08-tnt-cates-startup](tnt/08_tnt_cates_startup.ipynb) | TNT | ✅ Complete |
| TNT Cates Relaxation | [tnt/09-tnt-cates-relaxation](tnt/09_tnt_cates_relaxation.ipynb) | TNT | ✅ Complete |
| TNT Cates Creep | [tnt/10-tnt-cates-creep](tnt/10_tnt_cates_creep.ipynb) | TNT | ✅ Complete |
| TNT Cates SAOS | [tnt/11-tnt-cates-saos](tnt/11_tnt_cates_saos.ipynb) | TNT | ✅ Complete |
| TNT Cates LAOS | [tnt/12-tnt-cates-laos](tnt/12_tnt_cates_laos.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge Flow Curve | [tnt/13-tnt-loop-bridge-flow-curve](tnt/13_tnt_loop_bridge_flow_curve.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge Startup | [tnt/14-tnt-loop-bridge-startup](tnt/14_tnt_loop_bridge_startup.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge Relaxation | [tnt/15-tnt-loop-bridge-relaxation](tnt/15_tnt_loop_bridge_relaxation.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge Creep | [tnt/16-tnt-loop-bridge-creep](tnt/16_tnt_loop_bridge_creep.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge SAOS | [tnt/17-tnt-loop-bridge-saos](tnt/17_tnt_loop_bridge_saos.ipynb) | TNT | ✅ Complete |
| TNT LoopBridge LAOS | [tnt/18-tnt-loop-bridge-laos](tnt/18_tnt_loop_bridge_laos.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies Flow Curve | [tnt/19-tnt-multi-species-flow-curve](tnt/19_tnt_multi_species_flow_curve.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies Startup | [tnt/20-tnt-multi-species-startup](tnt/20_tnt_multi_species_startup.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies Relaxation | [tnt/21-tnt-multi-species-relaxation](tnt/21_tnt_multi_species_relaxation.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies Creep | [tnt/22-tnt-multi-species-creep](tnt/22_tnt_multi_species_creep.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies SAOS | [tnt/23-tnt-multi-species-saos](tnt/23_tnt_multi_species_saos.ipynb) | TNT | ✅ Complete |
| TNT MultiSpecies LAOS | [tnt/24-tnt-multi-species-laos](tnt/24_tnt_multi_species_laos.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse Flow Curve | [tnt/25-tnt-sticky-rouse-flow-curve](tnt/25_tnt_sticky_rouse_flow_curve.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse Startup | [tnt/26-tnt-sticky-rouse-startup](tnt/26_tnt_sticky_rouse_startup.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse Relaxation | [tnt/27-tnt-sticky-rouse-relaxation](tnt/27_tnt_sticky_rouse_relaxation.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse Creep | [tnt/28-tnt-sticky-rouse-creep](tnt/28_tnt_sticky_rouse_creep.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse SAOS | [tnt/29-tnt-sticky-rouse-saos](tnt/29_tnt_sticky_rouse_saos.ipynb) | TNT | ✅ Complete |
| TNT StickyRouse LAOS | [tnt/30-tnt-sticky-rouse-laos](tnt/30_tnt_sticky_rouse_laos.ipynb) | TNT | ✅ Complete |

### Phase 11: Fluidity Models (NEW)

Comprehensive tutorials for the Fluidity model family for yield-stress fluids, including the Saramito elastoviscoplastic (EVP) model and non-local shear banding.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-fluidity-local-flow-curve.ipynb](fluidity/01_fluidity_local_flow_curve.ipynb)** | Flow curve | Real emulsion (6 φ) | Structure kinetics, yield stress, volume fraction sweep |
| **[02-fluidity-local-startup.ipynb](fluidity/02_fluidity_local_startup.ipynb)** | Startup | Synthetic (calibrated) | Stress overshoot, thixotropic structure breakdown |
| **[03-fluidity-local-creep.ipynb](fluidity/03_fluidity_local_creep.ipynb)** | Creep | Synthetic (calibrated) | Viscosity bifurcation, yield stress validation |
| **[04-fluidity-local-relaxation.ipynb](fluidity/04_fluidity_local_relaxation.ipynb)** | Relaxation | Real laponite clay | Thixotropic aging, accelerating relaxation |
| **[05-fluidity-local-saos.ipynb](fluidity/05_fluidity_local_saos.ipynb)** | SAOS | Real polystyrene | Linear viscoelasticity, Maxwell approximation |
| **[06-fluidity-local-laos.ipynb](fluidity/06_fluidity_local_laos.ipynb)** | LAOS | Synthetic (calibrated) | Nonlinear response, Lissajous curves, harmonics |
| **[07-fluidity-nonlocal-flow-curve.ipynb](fluidity/07_fluidity_nonlocal_flow_curve.ipynb)** | Flow curve | Real emulsion | Non-local diffusion, cooperativity length ξ, banding |
| **[08-fluidity-nonlocal-startup.ipynb](fluidity/08_fluidity_nonlocal_startup.ipynb)** | Startup | Synthetic | Fluidity profile f(y,t), shear banding detection |
| **[09-fluidity-nonlocal-creep.ipynb](fluidity/09_fluidity_nonlocal_creep.ipynb)** | Creep | Synthetic | Spatial creep compliance J(y,t), diffusion effects |
| **[10-fluidity-nonlocal-relaxation.ipynb](fluidity/10_fluidity_nonlocal_relaxation.ipynb)** | Relaxation | Synthetic | Fluidity homogenization, spatial G(t) decay |
| **[11-fluidity-nonlocal-saos.ipynb](fluidity/11_fluidity_nonlocal_saos.ipynb)** | SAOS | Synthetic | Spatial moduli G'(y), G''(y), diffusion effects |
| **[12-fluidity-nonlocal-laos.ipynb](fluidity/12_fluidity_nonlocal_laos.ipynb)** | LAOS | Synthetic | Spatial LAOS, f(y,t) oscillation, harmonics |
| **[13-saramito-local-flow-curve.ipynb](fluidity/13_saramito_local_flow_curve.ipynb)** | Flow curve | Real emulsion | Tensorial stress, EVP model, coupling modes |
| **[14-saramito-local-startup.ipynb](fluidity/14_saramito_local_startup.ipynb)** | Startup | Synthetic | Normal stress difference N₁, Weissenberg effect |
| **[15-saramito-local-creep.ipynb](fluidity/15_saramito_local_creep.ipynb)** | Creep | Synthetic | Elastic jump γₑ(0)=σ₀/G, Maxwell creep |
| **[16-saramito-local-relaxation.ipynb](fluidity/16_saramito_local_relaxation.ipynb)** | Relaxation | Synthetic | Tensorial relaxation, coupling mode comparison |
| **[17-saramito-local-saos.ipynb](fluidity/17_saramito_local_saos.ipynb)** | SAOS | Synthetic | Linear viscoelasticity, N₁ from oscillation |
| **[18-saramito-local-laos.ipynb](fluidity/18_saramito_local_laos.ipynb)** | LAOS | Synthetic | Tensorial LAOS, N₁ evolution during cycle |
| **[19-saramito-nonlocal-flow-curve.ipynb](fluidity/19_saramito_nonlocal_flow_curve.ipynb)** | Flow curve | Real emulsion | Full EVP + shear banding, N₁(y) localization |
| **[20-saramito-nonlocal-startup.ipynb](fluidity/20_saramito_nonlocal_startup.ipynb)** | Startup | Synthetic | Spatial N₁(y,t), stress localization |
| **[21-saramito-nonlocal-creep.ipynb](fluidity/21_saramito_nonlocal_creep.ipynb)** | Creep | Synthetic | Spatial creep, viscosity bifurcation |
| **[22-saramito-nonlocal-relaxation.ipynb](fluidity/22_saramito_nonlocal_relaxation.ipynb)** | Relaxation | Synthetic | Spatial τ(y,t) decay, N₁ homogenization |
| **[23-saramito-nonlocal-saos.ipynb](fluidity/23_saramito_nonlocal_saos.ipynb)** | SAOS | Synthetic | Spatial moduli, N₁(y) from oscillation |
| **[24-saramito-nonlocal-laos.ipynb](fluidity/24_saramito_nonlocal_laos.ipynb)** | LAOS | Synthetic | Full spatial tensorial LAOS, complete suite |

**Models:**
- **FluidityLocal**: Basic 0D thixotropic model (9 params)
- **FluidityNonlocal**: 1D spatial model with diffusion length ξ (10 params)
- **FluiditySaramitoLocal**: Tensorial EVP model with N₁ predictions
- **FluiditySaramitoNonlocal**: Full spatial tensorial model

**Key Physics:**
- **Structure Kinetics**: Competition between aging (f→f_eq) and rejuvenation (f→f_inf)
- **Yield Stress**: Arises naturally from f→0 limit (or explicit in Saramito)
- **Shear Banding**: Spatial localization due to non-monotonic constitutive curve + diffusion
- **Normal Stresses**: N₁ from tensorial nature (Saramito models only)

### Phase 12: IKH Isotropic-Kinematic Hardening Models

Comprehensive tutorials for the Isotropic-Kinematic Hardening (IKH) model family — Armstrong-Frederick kinematic hardening with thixotropic structure evolution for complex fluids (pastes, gels, colloidal suspensions).

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-mikh-flow-curve.ipynb](ikh/01_mikh_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Yield stress + thixotropic plateau, Herschel-Bulkley comparison |
| **[02-mikh-startup-shear.ipynb](ikh/02_mikh_startup_shear.ipynb)** | Startup | Real (PNAS) | Stress overshoot, Armstrong-Frederick backstress, Perzyna flow |
| **[03-mikh-stress-relaxation.ipynb](ikh/03_mikh_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB01) | Maxwell backbone + plasticity, stress decomposition |
| **[04-mikh-creep.ipynb](ikh/04_mikh_creep.ipynb)** | Creep | Real (ML-IKH) | Delayed yielding, viscosity bifurcation, Andrade regime |
| **[05-mikh-saos.ipynb](ikh/05_mikh_saos.ipynb)** | SAOS | Synthetic (NB01) | Linear viscoelastic moduli from Maxwell backbone |
| **[06-mikh-laos.ipynb](ikh/06_mikh_laos.ipynb)** | LAOS | Real (PNAS) | Lissajous figures, harmonic analysis, I₃/I₁ ratio |
| **[07-mlikh-flow-curve.ipynb](ikh/07_mlikh_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Multi-mode thixotropy, per_mode vs weighted_sum |
| **[08-mlikh-startup-shear.ipynb](ikh/08_mlikh_startup_shear.ipynb)** | Startup | Real (PNAS) | Multi-mode overshoot, mode decomposition |
| **[09-mlikh-stress-relaxation.ipynb](ikh/09_mlikh_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB07) | Prony-series-like decay, multi-exponential relaxation |
| **[10-mlikh-creep.ipynb](ikh/10_mlikh_creep.ipynb)** | Creep | Real (ML-IKH) | Multi-mode delayed yielding, distributed timescales |
| **[11-mlikh-saos.ipynb](ikh/11_mlikh_saos.ipynb)** | SAOS | Synthetic (NB07) | Broadened spectra, multi-Maxwell behavior |
| **[12-mlikh-laos.ipynb](ikh/12_mlikh_laos.ipynb)** | LAOS | Real (PNAS) | Multi-mode Lissajous, harmonic enrichment |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 03 and 05
2. **02-startup**, **04-creep**, and **06-laos** use independent real data (any order)
3. Complete with **07-mlikh-flow-curve** and multi-mode notebooks for advanced analysis

**Models:**
- **MIKH** (Single-Mode): 11 parameters — G, η, C, γ_dyn, m, σ_y0, Δσ_y, τ_thix, Γ, η_∞, μ_p
- **MLIKH** (Multi-Mode): Two yield formulations
  - **per_mode**: 7N + 1 params — each mode has independent yield surface
  - **weighted_sum**: 5 + 3N params — single global yield surface

**Key Physics:**
- **Armstrong-Frederick Kinematic Hardening**: α̇ = (2/3)C·ε̇_p - γ_dyn·α·|ε̇_p|
- **Thixotropic Structure**: λ̇ = (1-λ)/τ_thix - Γ·λ·|γ̇| (structure parameter evolution)
- **Perzyna Regularization**: Continuous plastic flow, rate-dependent yielding
- **Maxwell Backbone**: Viscoelastic response with plasticity

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data Sources:**
- Real: ML-IKH Excel (Wei et al. 2018 J. Rheol), PNAS Digital Rheometer Twin (2022)
- Synthetic: Relaxation and SAOS from calibrated flow curve parameters (3% noise)

### Phase 13: FIKH Fractional Isotropic-Kinematic Hardening Models

Extension of IKH with **Caputo fractional derivative** for power-law memory in thixotropic structure evolution. The fractional order α controls the transition between strong power-law memory (slow recovery) and classical exponential behavior.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-fikh-flow-curve.ipynb](fikh/01_fikh_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Fractional thixotropy, alpha sweep, memory kernel decay |
| **[02-fikh-startup-shear.ipynb](fikh/02_fikh_startup_shear.ipynb)** | Startup | Real (PNAS) | Stress overshoot, alpha effect on peak timing |
| **[03-fikh-stress-relaxation.ipynb](fikh/03_fikh_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB01) | Power-law vs exponential tails, Mittag-Leffler |
| **[04-fikh-creep.ipynb](fikh/04_fikh_creep.ipynb)** | Creep | Real (ML-IKH) | Delayed yielding, alpha effect on creep acceleration |
| **[05-fikh-saos.ipynb](fikh/05_fikh_saos.ipynb)** | SAOS | Synthetic (NB01) | G'/G'' vs frequency, alpha effect on moduli |
| **[06-fikh-laos.ipynb](fikh/06_fikh_laos.ipynb)** | LAOS | Real (PNAS) | Lissajous curves, intra-cycle structure evolution |
| **[07-fmlikh-flow-curve.ipynb](fikh/07_fmlikh_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Multi-mode fractional thixotropy, mode contributions |
| **[08-fmlikh-startup-shear.ipynb](fikh/08_fmlikh_startup_shear.ipynb)** | Startup | Real (PNAS) | Multi-mode overshoot, mode decomposition |
| **[09-fmlikh-stress-relaxation.ipynb](fikh/09_fmlikh_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB07) | Multi-exponential with fractional modifications |
| **[10-fmlikh-creep.ipynb](fikh/10_fmlikh_creep.ipynb)** | Creep | Real (ML-IKH) | Multi-mode delayed yielding, distributed timescales |
| **[11-fmlikh-saos.ipynb](fikh/11_fmlikh_saos.ipynb)** | SAOS | Synthetic (NB07) | Broadened spectra, multi-Maxwell with fractional order |
| **[12-fmlikh-laos.ipynb](fikh/12_fmlikh_laos.ipynb)** | LAOS | Real (PNAS) | Multi-mode Lissajous, harmonic enrichment |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 03 and 05
2. **02-startup**, **04-creep**, and **06-laos** use independent real data (any order)
3. Complete with **07-fmlikh-flow-curve** and multi-mode notebooks for advanced analysis

**Models:**
- **FIKH** (Single-Mode): 12 parameters including alpha_structure (0 < α < 1)
- **FMLIKH** (Multi-Mode): n_modes×4 + 5 shared parameters with optional per-mode alpha

**Key Innovation — `alpha_structure` (0 < α < 1):**
- α → 0: Strong power-law memory, very slow structure recovery
- α 0.4-0.6: Moderate fractional behavior
- α 0.6-0.85: Weak fractional effects
- α → 1: Classical IKH limit (exponential memory)

**Key Physics:**
- **Caputo Fractional Derivative**: D^α_C λ = (1-λ)/τ_thix - Γλ|γ̇ᵖ| for structure evolution
- **Power-Law Memory Kernel**: K(t) = t^(-α)/Γ(1-α) vs exponential in IKH
- **Mittag-Leffler Relaxation**: E_α(-(t/τ)^α) generalizes exponential decay
- **Alpha Exploration**: Each notebook includes alpha sweep visualization

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)
- Phase 12 IKH notebooks (recommended for classical IKH comparison)

**Data Sources:**
- Real: ML-IKH Excel (Wei et al. 2018 J. Rheol), PNAS Digital Rheometer Twin (2022)
- Synthetic: Relaxation and SAOS from calibrated flow curve parameters (3% noise)

### Phase 14: ITT-MCT Mode-Coupling Theory Models

Comprehensive tutorials for the Integration Through Transients Mode-Coupling Theory (ITT-MCT) models — microscopic MCT-based approach for dense colloidal suspensions and glassy materials with cage dynamics and glass transition physics.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-schematic-flow-curve.ipynb](itt_mct/01_schematic_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | F₁₂ memory kernel, v₂ vertex, glass transition at v₂=4 |
| **[02-schematic-startup-shear.ipynb](itt_mct/02_schematic_startup_shear.ipynb)** | Startup | Real (PNAS) | Stress overshoot, cage breaking, h(γ) decorrelation |
| **[03-schematic-stress-relaxation.ipynb](itt_mct/03_schematic_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB01) | Two-step β/α relaxation, non-ergodicity parameter f |
| **[04-schematic-creep.ipynb](itt_mct/04_schematic_creep.ipynb)** | Creep | Synthetic (NB01) | Delayed yielding, σ_y estimation, arrested creep |
| **[05-schematic-saos.ipynb](itt_mct/05_schematic_saos.ipynb)** | SAOS | Synthetic (NB01) | G' plateau G∞f², glass vs fluid moduli |
| **[06-schematic-laos.ipynb](itt_mct/06_schematic_laos.ipynb)** | LAOS | Real (PNAS) | Fourier harmonics, get_laos_harmonics(), I₃/I₁ |
| **[07-isotropic-flow-curve.ipynb](itt_mct/07_isotropic_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | ISM k-resolved, Percus-Yevick S(k), φ_MCT=0.516 |
| **[08-isotropic-startup-shear.ipynb](itt_mct/08_isotropic_startup_shear.ipynb)** | Startup | Real (PNAS) | k-resolved cage breaking, precompile() |
| **[09-isotropic-stress-relaxation.ipynb](itt_mct/09_isotropic_stress_relaxation.ipynb)** | Relaxation | Synthetic (NB07) | k-resolved two-step relaxation |
| **[10-isotropic-creep.ipynb](itt_mct/10_isotropic_creep.ipynb)** | Creep | Synthetic (NB07) | k-resolved delayed yielding |
| **[11-isotropic-saos.ipynb](itt_mct/11_isotropic_saos.ipynb)** | SAOS | Synthetic (NB07) | S(k) weighted moduli, k-resolved plateau |
| **[12-isotropic-laos.ipynb](itt_mct/12_isotropic_laos.ipynb)** | LAOS | Real (PNAS) | k-resolved LAOS harmonics |

**Recommended Order:**
1. Start with **01-flow-curve** — calibrates parameters for Notebooks 03, 04, 05
2. **02-startup** and **06-laos** use independent real data (any order)
3. Continue with **07-isotropic-flow-curve** for full k-resolved analysis
4. Complete with synthetic notebooks (03-05, 09-11) using calibrated parameters

**Models:**
- **ITTMCTSchematic** (F₁₂): 5 parameters — v₂, Γ, γc, G∞ (v₁=0 fixed)
- **ITTMCTIsotropic** (ISM): 5 parameters — φ, σ_d, D₀, k_BT, γc

**Key Physics:**
- **Glass Transition**: Schematic at v₂=4, ISM at φ_MCT ≈ 0.516
- **Non-Ergodicity Parameter f**: Long-time correlator plateau in glass state
- **Two-Step Relaxation**: Fast β-process (cage vibration) + slow α-process (cage rearrangement)
- **Strain Decorrelation**: h(γ) = exp(-(γ/γc)²) for cage breaking
- **Structure Factor**: Percus-Yevick S(k) for hard-sphere predictions (ISM only)

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data Sources:**
- Real: ML-IKH carbopol flow curves, PNAS Digital Rheometer Twin startup/LAOS
- Synthetic: Relaxation, creep, and SAOS from calibrated flow curve parameters (2% noise)

### Phase 15: TNT Transient Network Theory Models

Comprehensive tutorials for the Transient Network Theory (TNT) model family — constitutive models for associative polymers, physical gels, and reversibly crosslinked networks based on conformation tensor evolution with reversible bond kinetics.

| Notebook | Protocol | Data | Key Topics |
|----------|----------|------|------------|
| **[01-tnt-single-mode-flow-curve.ipynb](tnt/01_tnt_single_mode_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Weissenberg analysis, N₁ prediction, constant vs bell vs fene overlay |
| **[02-tnt-single-mode-startup.ipynb](tnt/02_tnt_single_mode_startup.ipynb)** | Startup | Real (PNAS) | Conformation tensor S evolution, multi-rate predictions, overshoot |
| **[03-tnt-single-mode-relaxation.ipynb](tnt/03_tnt_single_mode_relaxation.ipynb)** | Relaxation | Real laponite clay | Exponential decay, τ_b extraction, log-log plot |
| **[04-tnt-single-mode-creep.ipynb](tnt/04_tnt_single_mode_creep.ipynb)** | Creep | Real (ML-IKH) | Compliance J(t), viscosity evolution, strain integration |
| **[05-tnt-single-mode-saos.ipynb](tnt/05_tnt_single_mode_saos.ipynb)** | SAOS | Real metal network | Cole-Cole plot, crossover ω=1/τ_b, tan(δ) |
| **[06-tnt-single-mode-laos.ipynb](tnt/06_tnt_single_mode_laos.ipynb)** | LAOS | Real (PNAS) | Lissajous, FFT harmonics I₃/I₁, Bell nonlinearity comparison |
| **[07-tnt-cates-flow-curve.ipynb](tnt/07_tnt_cates_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | τ_d = √(τ_rep·τ_break), fast-breaking limit, non-monotonic check |
| **[08-tnt-cates-startup.ipynb](tnt/08_tnt_cates_startup.ipynb)** | Startup | Real (PNAS) | Cates-specific overshoot, scission dynamics during startup |
| **[09-tnt-cates-relaxation.ipynb](tnt/09_tnt_cates_relaxation.ipynb)** | Relaxation | Real laponite clay | Single-exponential with τ_d, comparison with TE (NB03) |
| **[10-tnt-cates-creep.ipynb](tnt/10_tnt_cates_creep.ipynb)** | Creep | Real (ML-IKH) | UCM-like creep, τ_d-governed compliance |
| **[11-tnt-cates-saos.ipynb](tnt/11_tnt_cates_saos.ipynb)** | SAOS | Real metal network | Cole-Cole semicircle diagnostic (Cates signature), ζ = τ_break/τ_rep |
| **[12-tnt-cates-laos.ipynb](tnt/12_tnt_cates_laos.ipynb)** | LAOS | Real (PNAS) | Nonlinear Cates response, shear banding threshold |
| **[13-tnt-loop-bridge-flow-curve.ipynb](tnt/13_tnt_loop_bridge_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Bridge fraction f_B vs γ̇, shear-thinning from force-dependent unbinding |
| **[14-tnt-loop-bridge-startup.ipynb](tnt/14_tnt_loop_bridge_startup.ipynb)** | Startup | Real (PNAS) | f_B evolution during startup, force-dependent overshoot |
| **[15-tnt-loop-bridge-relaxation.ipynb](tnt/15_tnt_loop_bridge_relaxation.ipynb)** | Relaxation | Real laponite clay | Bridge re-equilibration dynamics, τ_a/τ_b ratio effects |
| **[16-tnt-loop-bridge-creep.ipynb](tnt/16_tnt_loop_bridge_creep.ipynb)** | Creep | Real (ML-IKH) | Stress-dependent bridge fraction, delayed yielding |
| **[17-tnt-loop-bridge-saos.ipynb](tnt/17_tnt_loop_bridge_saos.ipynb)** | SAOS | Real metal network | Effective modulus G_eff = f_B_eq·G, linearized Maxwell |
| **[18-tnt-loop-bridge-laos.ipynb](tnt/18_tnt_loop_bridge_laos.ipynb)** | LAOS | Real (PNAS) | Bridge fraction oscillation, nonlinear f_B dynamics |
| **[19-tnt-multi-species-flow-curve.ipynb](tnt/19_tnt_multi_species_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Per-species stress decomposition, species-resolved thinning |
| **[20-tnt-multi-species-startup.ipynb](tnt/20_tnt_multi_species_startup.ipynb)** | Startup | Real (PNAS) | Multi-species overshoot (fast species peaks first) |
| **[21-tnt-multi-species-relaxation.ipynb](tnt/21_tnt_multi_species_relaxation.ipynb)** | Relaxation | Real laponite clay | Bi-exponential decay, spectrum resolution from data |
| **[22-tnt-multi-species-creep.ipynb](tnt/22_tnt_multi_species_creep.ipynb)** | Creep | Real (ML-IKH) | Multi-mode compliance, sequential species yielding |
| **[23-tnt-multi-species-saos.ipynb](tnt/23_tnt_multi_species_saos.ipynb)** | SAOS | Real metal network | Multi-mode Maxwell superposition, spectrum fitting quality |
| **[24-tnt-multi-species-laos.ipynb](tnt/24_tnt_multi_species_laos.ipynb)** | LAOS | Real (PNAS) | Species-resolved nonlinear contributions |
| **[25-tnt-sticky-rouse-flow-curve.ipynb](tnt/25_tnt_sticky_rouse_flow_curve.ipynb)** | Flow curve | Real (ML-IKH) | Effective time analysis, sticker-limited plateau regime |
| **[26-tnt-sticky-rouse-startup.ipynb](tnt/26_tnt_sticky_rouse_startup.ipynb)** | Startup | Real (PNAS) | Mode-by-mode buildup, sticker-dominated initial response |
| **[27-tnt-sticky-rouse-relaxation.ipynb](tnt/27_tnt_sticky_rouse_relaxation.ipynb)** | Relaxation | Real laponite clay | Multi-exponential with τ_eff, sticker-truncated spectrum |
| **[28-tnt-sticky-rouse-creep.ipynb](tnt/28_tnt_sticky_rouse_creep.ipynb)** | Creep | Real (ML-IKH) | Multi-mode compliance, fast/slow mode separation |
| **[29-tnt-sticky-rouse-saos.ipynb](tnt/29_tnt_sticky_rouse_saos.ipynb)** | SAOS | Real metal network | Mode spectrum visualization, sticker plateau in G'(ω) |
| **[30-tnt-sticky-rouse-laos.ipynb](tnt/30_tnt_sticky_rouse_laos.ipynb)** | LAOS | Real (PNAS) | Mode-resolved harmonics, sticker nonlinearity |

**Recommended Order:**
1. Start with **01-06** (TNTSingleMode) — establishes TNT conformation tensor physics and all protocols
2. Continue with **07-12** (TNTCates) — living polymer scission/recombination with Cole-Cole diagnostics
3. Try **13-18** (TNTLoopBridge) — telechelic polymer loop↔bridge kinetics (most parameters: 6)
4. Explore **19-24** (TNTMultiSpecies) — polydisperse networks with species-resolved stress
5. Complete with **25-30** (TNTStickyRouse) — ionomer sticker kinetics with Rouse mode hierarchy

**Models:**
- **TNTSingleMode** (`breakage="constant"`): Tanaka-Edwards conformation tensor — G, τ_b, η_s (3 params)
- **TNTSingleMode** (`breakage="bell"`): Bell force-dependent breakage — G, τ_b, η_s, ν (4 params)
- **TNTCates**: Living polymers (wormlike micelles) — G_0, τ_rep, τ_break, η_s (4 params)
- **TNTLoopBridge**: Telechelic polymer loop↔bridge kinetics — G, τ_b, τ_a, ν, f_B_eq, η_s (6 params)
- **TNTMultiSpecies** (`n_species=2`): Independent bond species — G_0, τ_b_0, G_1, τ_b_1, η_s (5 params)
- **TNTStickyRouse** (`n_modes=3`): Rouse modes + sticker lifetime — G_0, τ_R_0, ..., τ_s, η_s (8 params)

**Key Physics:**
- **Conformation tensor S**: dS/dt = L·S + S·L^T + g₀·I - β(S)·S
- **Bond kinetics**: Reversible crosslinks with creation rate g₀ and breakage rate β(S)
- **Bell mechanism**: β(λ) = (1/τ_b)·exp(ν(λ-1)) for force-dependent breakage
- **Cates τ_d**: τ_d = √(τ_rep·τ_break) for living polymer relaxation
- **Sticky Rouse**: τ_eff_k = max(τ_R_k, τ_s) sets sticker-dominated plateau

**Prerequisites:**
- Phase 1 basic/ notebooks (model fitting)
- Phase 3 bayesian/ notebooks (Bayesian inference fundamentals)

**Data Sources:**
- Real: ML-IKH carbopol flow curves/creep, PNAS startup/LAOS, metal-organic network SAOS, laponite clay relaxation
- Note: TNT models target associative polymer networks; carbopol/laponite data used for workflow demonstration

- **Pipeline API** (Easiest): `pipeline.load().fit().plot().save()` - Start here
- **Modular API** (Medium): `model.fit()` with explicit control
- **Core API** (Advanced): Direct JAX operations for custom workflows

## How to Run Notebooks

### Option 1: Google Colab (Easiest - No Installation Required!)

All notebooks are Colab-compatible and include automatic setup:

1. Go to [Google Colab](https://colab.research.google.com/)
2. File → Upload notebook (or use GitHub integration)
3. Run the first code cell (Colab setup - installs rheojax automatically)
4. Continue with the rest of the notebook

The setup cell automatically:
- Installs rheojax and all dependencies
- Enables float64 precision for numerical stability
- Skips when running locally

### Option 2: Jupyter Lab (Recommended for Local)

```bash
cd /Users/b80985/Projects/rheojax/examples
jupyter lab
```

Then open any `.ipynb` file from the browser interface.

### Option 2: Jupyter Notebook

```bash
cd /Users/b80985/Projects/rheojax/examples
jupyter notebook
```

### Option 3: VSCode with Jupyter Extension

- Install "Jupyter" extension in VSCode
- Open any `.ipynb` file
- Click "Run All" or execute cells individually

### Option 4: Command Line Execution (for testing)

```bash
# Run a single notebook
jupyter nbconvert --to notebook --execute example.ipynb --output example_executed.ipynb

# Run all notebooks in a directory
for nb in basic/*.ipynb; do
  jupyter nbconvert --to notebook --execute "$nb"
done
```

## Troubleshooting

### "Module not found" errors

**Problem:** `ImportError: No module named 'rheojax'`

**Solution:** Install the package in development mode:
```bash
cd /Users/b80985/Projects/rheojax
uv sync
```

### "JAX is float32 instead of float64"

**Problem:** Numerical results are inaccurate

**Solution:** JAX requires safe import order. The notebook template includes:
```python
from rheojax.core.jax_config import safe_import_jax
jax, jnp = safe_import_jax()  # Must be called before any JAX operations
```

If you see this error, ensure you're using this pattern, not direct imports.

### Bayesian examples won't converge (R-hat > 1.01)

**Problem:** MCMC sampling hasn't converged

**Solutions:**
1. Increase num_warmup: `fit_bayesian(num_warmup=2000)`
2. Increase num_samples: `fit_bayesian(num_samples=5000)`
3. Check data quality and model appropriateness
4. Call `model.fit(...)` before `fit_bayesian`: NUTS then starts from the fitted values. Without it NUTS starts cold, emits a `RuntimeWarning`, and can report good R-hat for a posterior far from the data.

### Optimization is too slow

**Problem:** Fitting takes too long

**Solutions:**
1. Enable GPU: Install JAX with CUDA support
2. Check data size and consider resampling
3. Use better initial parameter guesses
4. Consider model simplification

### GPU not detected

**Problem:** `jax.devices()` shows CPU only

**Solution:** GPU requires Linux + CUDA 12+ or 13+. See [CLAUDE.md](../CLAUDE.md) for GPU installation:
```bash
make install-jax-gpu
```

## Data Sources

Example datasets are organized in the `data/` directory:
- **Synthetic data** - Generated programmatically within notebooks (reproducible, known parameters)
- **data/experimental/** - Real instrument files (TRIOS format, CSV)

See [data/README.md](data/README.md) for detailed dataset descriptions.

## Contributing

Found an error or have a suggestion? Please:

1. Open an issue on GitHub: https://github.com/imewei/rheojax/issues
2. Include the notebook name and specific section
3. Provide error message or unexpected behavior
4. Suggest improvements for clarity or pedagogy

## Next Steps After Examples

Once you've completed these examples:

1. **Read the Documentation:** https://rheojax.readthedocs.io/
2. **Explore Source Code:** `/Users/b80985/Projects/rheojax/rheojax/`
3. **Run Tests:** `make test` to verify your installation
4. **Contribute:** Help improve RheoJAX or add new examples

## Key Concepts Reference

### Notation and Units

- **G** = Modulus (Pa)
- **G0** = Initial/Storage modulus (Pa)
- **Gp** = Loss modulus (Pa)
- **eta** = Viscosity (Pa·s)
- **tau** = Relaxation time (s)
- **omega** = Frequency (rad/s)
- **gamma** = Strain (dimensionless)
- **gamma_dot** = Shear rate (1/s)
- **sigma** = Stress (Pa)

### Test Modes

- **Oscillation** (SAOS): Small-amplitude oscillatory shear - frequency domain
- **Relaxation** (SR): Stress relaxation after step strain
- **Creep** (SC): Strain evolution under constant stress
- **Rotation** (SS): Steady shear (viscosity) at various shear rates

### Modern RheoJAX Advantages

- **NLSQ Optimization:** 5-270x faster than scipy
- **JAX Acceleration:** 20-100x speedup on GPU
- **Bayesian Inference:** Full uncertainty quantification
- **ArviZ Integration:** Comprehensive MCMC diagnostics
- **Safe JAX Imports:** Guaranteed float64 precision

---

**Last Updated:** [Date]
**Examples Version:** 1.0
**RheoJAX Version:** [Check with `import rheojax; print(rheojax.__version__)`]
