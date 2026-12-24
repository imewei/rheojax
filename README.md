# RheoJAX - JAX-Powered Rheological Analysis

[![PyPI version](https://badge.fury.io/py/rheojax.svg)](https://badge.fury.io/py/rheojax)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://rheojax.readthedocs.io)

> **Disclaimer:** RheoJAX is pre-release software under active development and testing. APIs, model implementations, and numerical results may change without notice. Outputs have not been independently validated for all use cases. Use at your own risk and verify critical results against established reference data before relying on them in research or industrial applications.

JAX-accelerated package for rheological data analysis. Provides 53 rheological models across 22 families (including TNT, VLB, HVM, HVNM, Giesekus, DMT, ITT-MCT, EPM, SGR, STZ, Fluidity-Saramito, IKH, FIKH, and SPP), 11 data transforms (FFT, Mastercurve/TTS, SRFS, SPP, OWChirp, Cox-Merz, Prony conversion, spectrum inversion, LVE envelope, mutation number, smooth derivative), Bayesian inference via NumPyro, and 218 tutorial notebooks across 20 categories.

## Features

Rheological analysis toolkit with Bayesian inference and parameter optimization:

### Core Capabilities
- **53 Rheological Models** across 22 families: Classical (3), Flow (6), Fractional Maxwell (4), Fractional Zener (4), Fractional Advanced (3), Multi-Mode (1), SGR (2), STZ (1), EPM (2), Fluidity (2), Fluidity-Saramito (2), IKH (2), FIKH (2), Hébraud-Lequeux (1), SPP LAOS (1), Giesekus (2), DMT (2), ITT-MCT (2), TNT (5), VLB (4), HVM (1), HVNM (1). The registry lists 59 names for these 53 classes because six classes are registered under two names.
- **11 Data Transforms**: FFT, Mastercurve (TTS), Mutation Number, OWChirp (LAOS), Smooth Derivative, SRFS (Strain-Rate Frequency Superposition), SPP (Sequence of Physical Processes), Cox-Merz, Prony Conversion, Spectrum Inversion, LVE Envelope
- **Model-Data Compatibility Checking**: Detects when models are inappropriate for data based on physics (exponential vs power-law decay, material type classification)
- **Bayesian Inference**: NumPyro NUTS with NLSQ warm-start for supported models and protocols. ITT-MCT Isotropic uses deterministic fitting.
- **Pipeline API**: Fluent interface for load → fit → plot → save workflows
- **Automatic Initialization**: Parameter initialization for fractional models in oscillation mode
- **JAX-First Architecture**: 5-270x performance improvement with automatic differentiation and GPU support

### Model Protocol Support Matrix

The matrix covers the registered model classes. The registry holds 59
names for 53 classes, because six classes are registered under two names
(`giesekus`/`giesekus_single`, `giesekus_multi`/`giesekus_multimode`,
`vlb`/`vlb_local`, `hvm`/`hvm_local`, `hvnm`/`hvnm_local`,
`tnt`/`tnt_single_mode`). The three Fractional Zener models share one row.

**Legend.** ✅ means the registry declares the protocol and the public
`predict` path returned finite output at default parameters, with the
protocol arguments given below, in the 2026-12-04 smoke check. It shows that
the path runs. It does not establish numerical convergence, parameter
identifiability, physical accuracy or that the model can be fitted to your
data. ✅ ⁴ means the registry declares the protocol but `predict` is not
implemented; use the dedicated simulation methods named in note 4. ⚠ means
the output was non-finite in the same check; the cause was not determined.
❌ means the registry does not declare the protocol, and `predict` raises
`ValueError` when you pass that `test_mode` explicitly. One exception:
SPP Yield Stress accepts `oscillation` as a legacy spelling of its LAOS
amplitude sweep (its registry declares both); that is not a linear SAOS
prediction, which is why its SAOS cell is ❌.

| Model Type | Model Name | Flow Curve (Steady Shear) | Creep | Relaxation | Start-up | SAOS (Oscillation) | LAOS (Large Amplitude) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical** | **Maxwell** | ✅ (Newtonian) | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Zener (SLS)** | Maxwell branch only | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **SpringPot** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
| **Flow** | **Carreau** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
|  | **Carreau–Yasuda** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
|  | **Power Law** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
|  | **Herschel-Bulkley** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
|  | **Bingham** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
|  | **Cross** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Fractional** | **Fractional Maxwell (Model)** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Maxwell Gel** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Maxwell Liquid** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Kelvin-Voigt** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional KV-Zener** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Poynting-Thomson** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Zener SS / SL / LL** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Burgers** | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ |
|  | **Fractional Jeffreys** | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ |
| **Multi-mode** | **Generalized Maxwell** | ✅ (liquid limit, viscosity) | ✅ | ✅ | ✅ (stress-growth coefficient) | ✅ | ✅ (linear response) |
| **SGR** | **SGR Conventional** | ✅ (viscosity) | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **SGR Generic** | ✅ (stress) | ✅ | ✅ | ✅ | ✅ | ✅ |
| **STZ** | **STZ Conventional** | ✅ | ✅ | ⚠ | ⚠ | ✅ | ⚠ |
| **EPM** | **Lattice EPM** | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
|  | **Tensorial EPM** | ✅ (+ N₁) | ✅ | ✅ | ✅ | ✅ | ❌ |
| **Fluidity** | **Fluidity Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **Fluidity Nonlocal** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **IKH** | **MIKH** | ✅ | ✅ | ✅ | ✅ | ✅ ² | ✅ ² |
|  | **ML-IKH** | ✅ | ✅ | ✅ | ✅ | ✅ ² | ✅ ² |
| **SPP** | **SPP Yield Stress** | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ (yield markers vs. strain amplitude) |
| **Fluidity-Saramito** | **F-S Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ ³ |
|  | **F-S Nonlocal** | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ |
| **FIKH** | **FIKH** | ✅ | ✅ | ✅ | ✅ ² | ✅ | ✅ ² |
|  | **FMLIKH** | ✅ | ✅ | ✅ | ✅ ² | ✅ | ✅ ² |
| **HL** | **Hébraud-Lequeux** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Giesekus** | **Single-Mode** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **Multi-Mode** | ✅ | ❌ | ❌ | ✅ | ✅ | ❌ |
| **DMT** | **DMT Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **DMT Nonlocal** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **ITT-MCT** | **F₁₂ Schematic** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **ISM Isotropic** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **TNT** | **Single-Mode** | ✅ | ✅ | ✅ ¹ | ✅ | ✅ | ✅ |
|  | **Loop-Bridge** | ✅ | ✅ | ✅ ¹ | ✅ | ✅ | ✅ |
|  | **Sticky Rouse** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **Cates** | ✅ | ✅ | ✅ ¹ | ✅ | ✅ | ✅ |
|  | **Multi-Species** | ✅ | ✅ | ✅ ¹ | ✅ | ✅ | ✅ |
| **VLB** | **VLB Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **VLB Multi-Network** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **VLB Variant** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
|  | **VLB Nonlocal** | ✅ ⁴ | ✅ ⁴ | ❌ | ✅ ⁴ | ❌ | ❌ |
| **HVM** | **HVM Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **HVNM** | **HVNM Local** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

**Quantity returned by each protocol.**

- **Flow curve** (values returned directly by `predict`): steady shear stress
  (Pa) against shear rate, except apparent viscosity (Pa·s) for Power Law, Carreau, Carreau–Yasuda, Cross, SGR
  Conventional, Fractional Jeffreys and Generalized Maxwell. Zener and
  Generalized Maxwell return the Maxwell-branch result, which is a finite
  steady state only in the liquid limit (a solid with a non-zero equilibrium
  modulus has stress that grows without bound under constant rate). SGR
  steady flow uses a power-law approximation: viscosity proportional to
  the rate to the power x − 2 on the fluid branch 1 < x < 2, a constant
  (Newtonian) viscosity for x ≥ 2 (a clipped branch, continuous at x = 2),
  and a yield-stress branch for x < 1. The
  DMT Local steady stress with its default exponential closure is not
  monotonic at the default parameters: it rises to a maximum near
  0.085 s⁻¹, falls until about 11.7 s⁻¹ and then rises again (the S-shaped
  curve of a viscosity bifurcation). In the homogeneous scalar structure
  kinetics the decreasing branch is unstable under imposed stress, so a
  stress-controlled test cannot follow it. The
  `flow_quantity` attribute of Fractional Jeffreys and Generalized Maxwell
  reads `viscosity`; do not use it to infer what their `predict` returns for
  other protocols.
- **Relaxation and creep:** relaxation is a stress response, returned either
  as a modulus G(t) in Pa (a stress normalized by the strain step) or as a
  stress; creep is a strain response, returned either as a compliance J(t) in
  1/Pa (normalized by the applied stress) or as a strain. The Maxwell family,
  SpringPot, the fractional models, Generalized Maxwell and SGR return G(t)
  and J(t). Both EPM classes return a normalized relaxation modulus but an
  unnormalized creep strain, so the returned quantity cannot be inferred from
  a model being linear or nonlinear; check the model docstring. Creep takes
  the applied stress as `sigma_applied`, `sigma_0` or `stress_target`,
  whichever the model expects.
- **Start-up:** stress growth at the imposed shear rate (`gamma_dot`), except
  SGR Conventional, SGR Generic and Generalized Maxwell, whose default array
  start-up path returns the stress-growth coefficient η⁺ in Pa·s (the SGR
  variants can convert to stress when the fit records a stress layout).
- **SAOS:** the complex modulus G* in Pa against angular frequency in rad/s,
  or an (N, 2) array of G′ and G″, for most models, and a complex array on the
  frequency grid for FIKH and FMLIKH. Both EPM classes, MIKH and ML-IKH
  instead return the real time-domain shear stress on the time samples you
  pass (note 2 and note 6 give their inputs).
- **LAOS:** the time-domain stress response for the given `gamma_0` and
  `omega`. SPP Yield Stress fits yield markers against strain amplitude; it
  does not predict a raw waveform.

**Notes.**

1. Relaxation of TNT Single-Mode, Loop-Bridge, Cates and Multi-Species is
   stress relaxation after steady shear at `gamma_dot`, which must be
   supplied. Sticky Rouse relaxation needs no pre-shear: it starts from an
   initial stress `sigma_0` shared across its modes, which defaults to
   1000 Pa when none is stored or passed.
2. The IKH-family models take the strain history with the time axis
   (`X=time` and `strain=...`) for start-up and LAOS, and MIKH and ML-IKH take
   it for SAOS as well, returning the time-domain stress; FIKH and FMLIKH
   accept an angular-frequency grid for SAOS.
3. F-S Local LAOS prediction takes `gamma_0` and `omega` from the call, or
   from the values stored by `fit(..., test_mode='laos')` or `simulate_laos`;
   without either it raises an error.
4. VLB Nonlocal does not implement `predict`. Its flow, creep and start-up
   cells refer to the dedicated simulation methods `simulate_steady_shear`,
   `simulate_creep` and `simulate_startup`, which return a dictionary with the
   stress time trace and the spatial fields at one imposed rate or stress. A
   flow curve needs a rate sweep and a steady-state criterion that you supply.
5. In the 2026-12-04 smoke check STZ relaxation, LAOS and (standard and full
   variants) start-up returned non-finite values at default parameters, and
   fitting the standard variant to a start-up curve did not complete (a JAX
   forward-mode differentiation error followed by a stall). After the merge
   with main's solver fix, `predict` at default parameters is finite for all
   three variants in start-up, relaxation and LAOS on a 20-point grid; the
   ⚠ cells record the historical check, and the fitting limitation was not
   re-run.
6. The EPM classes return a `RheoData`. Pass the time axis as a `RheoData`
   with the protocol input in its metadata: `gamma0` and `omega` for
   oscillation, `gamma_dot` for start-up, `gamma` for the relaxation step and
   `stress` for creep. Tensorial EPM flow returns the shear stress in `.y` and
   the first normal stress difference in `.metadata['N1']`. All five declared
   protocols returned finite output with a 16×16 lattice at default
   parameters.

### Data & I/O
- **Data Support**: Automatic test mode detection (relaxation, creep, oscillation, rotation)
- **File Formats**: TRIOS, CSV, Excel, Anton Paar with format auto-detection
- **Parameter System**: Type-safe parameter management with bounds and constraints

### Visualization & Diagnostics
- **Visualization**: Three built-in styles (default, publication, presentation)
- **ArviZ Diagnostic Suite**: 6 plot types (pair, forest, energy, autocorr, rank, ESS) for MCMC quality
- **Plugin System**: Support for custom models and transforms

### Tutorial Notebooks & Examples
- **218 Tutorial Notebooks**: Organized in 20 categories
  - `examples/basic/` - 5 notebooks covering fundamental models
  - `examples/transforms/` - 13 notebooks for data transforms and analysis (FFT, TTS, SRFS, OWChirp, Cox-Merz, Prony, Spectrum Inversion, LVE Envelope, SPP)
  - `examples/bayesian/` - 9 notebooks for Bayesian inference workflows (including SPP LAOS)
  - `examples/advanced/` - 10 notebooks for production patterns (including SGR and SPP)
  - `examples/io/` - 1 notebook for TRIOS complex modulus handling
  - `examples/dmt/` - 6 notebooks: DMT thixotropic model (6 protocols)
  - `examples/epm/` - 6 notebooks: Elasto-plastic models (5 protocols + visualization)
  - `examples/fikh/` - 12 notebooks: FIKH + FMLIKH models (6 protocols each)
  - `examples/fluidity/` - 24 notebooks: Fluidity local/nonlocal + Saramito local/nonlocal (6 protocols each)
  - `examples/giesekus/` - 7 notebooks: Giesekus model (6 protocols + normal stresses)
  - `examples/hl/` - 6 notebooks: Hebraud-Lequeux model (6 protocols)
  - `examples/hvm/` - 8 notebooks: Hybrid Vitrimer Model (per-protocol forward + NLSQ/NUTS fit, plus overview and multi-protocol demo)
  - `examples/hvnm/` - 9 notebooks: Hybrid Vitrimer Nanocomposite (per-protocol forward + NLSQ/NUTS, plus limiting-cases, data intake, multi-protocol)
  - `examples/ikh/` - 12 notebooks: MIKH + MLIKH models (6 protocols each)
  - `examples/itt_mct/` - 12 notebooks: ITT-MCT Schematic + Isotropic (6 protocols each)
  - `examples/sgr/` - 6 notebooks: Soft Glassy Rheology (6 protocols)
  - `examples/stz/` - 6 notebooks: Shear Transformation Zone (6 protocols)
  - `examples/tnt/` - 30 notebooks: 5 TNT sub-models (6 protocols each)
  - `examples/vlb/` - 16 notebooks: 6 protocols + Bayesian + Bell + FENE + Nonlocal + 6 NLSQ-to-NUTS
  - `examples/verification/` - 20 notebooks: Cross-model validation (index + 6 protocol validators + 13 material-specific case studies)

## Installation

### Requirements

- Python 3.12 or later (3.8-3.11 are NOT supported due to JAX 0.8.0 requirements)
- JAX and jaxlib for acceleration
- NLSQ for GPU-accelerated optimization
- NumPyro for Bayesian inference
- ArviZ for Bayesian diagnostics

### Basic Installation

```bash
pip install rheojax
```

### Development Installation

```bash
git clone https://github.com/imewei/rheojax.git
cd rheojax
uv sync              # Install all dependencies from uv.lock
pre-commit install   # Set up pre-commit hooks
```

### GPU Installation (Linux + System CUDA)

**Performance Impact:** 20-100x speedup for large datasets (>10K points)

**Prerequisites:**
- NVIDIA GPU with SM >= 5.2 (Maxwell or newer)
- System CUDA 12.x or 13.x installed
- `nvcc` in PATH

#### Verify Prerequisites

```bash
# Check CUDA installation
nvcc --version
# Should show: Cuda compilation tools, release 12.x or 13.x

# Check GPU
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
# Should show: GPU name and SM version (e.g., "8.9" for RTX 4090)
```

#### Option 1: Quick Install via Makefile (Recommended)

```bash
git clone https://github.com/imewei/rheojax.git
cd rheojax

# Auto-detect system CUDA version and install matching JAX
make install-jax-gpu

# Or explicitly choose CUDA version:
make install-jax-gpu-cuda13  # Requires system CUDA 13.x + SM >= 7.5
make install-jax-gpu-cuda12  # Requires system CUDA 12.x + SM >= 5.2
```

This:
- Detects your system CUDA version (via nvcc)
- Validates GPU compatibility
- Installs the matching `jax[cudaXX-local]` package
- Verifies GPU detection

#### Option 2: Manual Installation

```bash
# 1. Check your CUDA version
nvcc --version    # Note: release 12.x or 13.x

# 2. Remove ALL existing JAX/CUDA packages (prevents plugin conflicts)
pip uninstall -y jax jaxlib \
    jax-cuda13-plugin jax-cuda13-pjrt \
    jax-cuda12-plugin jax-cuda12-pjrt

# 3. Install matching package
pip install "jax[cuda13-local]"   # For CUDA 13.x (SM >= 7.5)
pip install "jax[cuda12-local]"   # For CUDA 12.x (SM >= 5.2)

# 4. Verify
python -c "import jax; print(jax.default_backend(), jax.devices())"
# Expected: gpu [CudaDevice(id=0)]
```

**Important:** Never install both cuda12 and cuda13 plugins simultaneously — only ONE CUDA plugin set can be active.

#### GPU Compatibility Guide

| GPU Generation | Example GPUs | SM Version | CUDA 13 | CUDA 12 |
|----------------|--------------|------------|---------|---------|
| Blackwell | B100, B200 | 10.0 | Yes | Yes |
| Hopper | H100, H200 | 9.0 | Yes | Yes |
| Ada Lovelace | RTX 40xx, L40 | 8.9 | Yes | Yes |
| Ampere | RTX 30xx, A100 | 8.x | Yes | Yes |
| Turing | RTX 20xx, T4 | 7.5 | Yes | Yes |
| Volta | V100, Titan V | 7.0 | No | Yes |
| Pascal | GTX 10xx, P100 | 6.x | No | Yes |
| Maxwell | GTX 9xx, Titan X | 5.x | No | Yes |
| Kepler | GTX 7xx, K80 | 3.x | No | No |

**Recommendation:** SM >= 7.5 (RTX 20xx or newer) → install CUDA 13 for best performance. SM 5.2–7.4 (GTX 9xx/10xx, V100) → install CUDA 12.

#### GPU Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `plugin version X is not compatible with jaxlib Y` | Plugin/jaxlib version mismatch | Uninstall all, reinstall: `make install-jax-gpu` |
| `PJRT_Api already exists for device type cuda` | Both cuda12 and cuda13 plugins installed | Uninstall all, reinstall only ONE |
| `nvcc not found` | CUDA toolkit missing or not in PATH | `sudo apt install nvidia-cuda-toolkit` or `export PATH=/usr/local/cuda/bin:$PATH` |
| `Backend: cpu` (GPU exists) | GPU JAX packages not installed | `make install-jax-gpu` |
| `libcuda.so not found` | CUDA libs not in LD_LIBRARY_PATH | `export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH` |
| `JaxRuntimeError: NOT_FOUND: cusolver_*` | Plugin/jaxlib version mismatch | Same as first row |

#### Platform Support

| Platform | GPU Support | Notes |
|----------|-------------|-------|
| Linux x86_64/aarch64 | Full | Requires system CUDA 12.x or 13.x |
| Windows WSL2 | Experimental | Use Linux wheels |
| macOS (any) | CPU-only | No NVIDIA support |
| Windows native | CPU-only | No pre-built wheels |

**Requirements (Linux GPU):**
- System CUDA 12.1+ or 13.x pre-installed
- NVIDIA driver >= 525 (CUDA 12) or >= 560 (CUDA 13)
- Linux x86_64 or aarch64

#### Conda/Mamba Users

The package works in conda environments using pip:

```bash
conda create -n rheojax python=3.12
conda activate rheojax
pip install rheojax

# For GPU acceleration (Linux only)
git clone https://github.com/imewei/rheojax.git
cd rheojax
make install-jax-gpu
```

**Note:** Conda extras syntax (`conda install rheojax[gpu]`) is not supported. Use the Makefile or manual pip installation method above.

## Quick Start

### Example Data

The examples below run in order in one Python session. This block creates
the small synthetic data they use: a relaxation modulus (also written to
`stress_relaxation.txt` and `data.csv`), an oscillatory sweep, and a steady
flow curve. It overwrites files with these names in the working directory.
Replace the arrays with your own measurements.

```python
import numpy as np
from rheojax.models import SGRConventional

rng = np.random.default_rng(0)

# Relaxation modulus G(t) = G0 exp(-t/tau), 2 % relative noise (s, Pa)
t = np.logspace(-4, -1, 80)
G_t = 1e5 * np.exp(-t / 0.01) * (1 + 0.02 * rng.standard_normal(t.size))
with open("stress_relaxation.txt", "w") as f:
    f.write("Time,Relaxation Modulus\n" + "\n".join(
        f"{a:.8g},{b:.8g}" for a, b in zip(t, G_t)))
with open("data.csv", "w") as f:
    f.write("time,relaxation_modulus\n" + "\n".join(
        f"{a:.8g},{b:.8g}" for a, b in zip(t, G_t)))

# Oscillatory sweep: complex modulus G* (Pa) at angular frequency omega (rad/s)
omega = np.logspace(-2, 2, 40)
truth = SGRConventional()
truth.parameters.set_values({"x": 1.5, "G0": 1e3, "tau0": 1e-2})
G_exact = truth.predict(omega, test_mode="oscillation")
G_star = (G_exact.real * (1 + 0.02 * rng.standard_normal(omega.size))
          + 1j * G_exact.imag * (1 + 0.02 * rng.standard_normal(omega.size)))

# Steady flow curve (Herschel-Bulkley-like): shear rate (1/s), stress (Pa)
shear_rate = np.logspace(-2, 2, 30)
stress = (10 + 5 * shear_rate ** 0.5) * (1 + 0.02 * rng.standard_normal(30))
gamma_dot, sigma = shear_rate, stress
```

### Loading and Visualizing Data

```python
from rheojax.io.readers import auto_load
from rheojax.visualization import plot_rheo_data
import matplotlib.pyplot as plt

# Load data (auto-detect format)
data = auto_load("stress_relaxation.txt")

# Check detected test mode
print(f"Test mode: {data.test_mode}")  # Output: relaxation

# Visualize
fig, ax = plot_rheo_data(data, style='publication')
plt.show()
```

### Basic Model Fitting

```python
from rheojax.models import Maxwell
import numpy as np

# Generate or load data
t = np.logspace(-4, -1, 80)  # s
rng = np.random.default_rng(42)
G_data = 1e5 * np.exp(-t / 0.01) + rng.normal(0, 1e3, t.size)  # Pa

# Fit with NLSQ (5-270x faster than scipy)
model = Maxwell()
model.fit(t, G_data, test_mode='relaxation')

print(f"G0 = {model.parameters.get_value('G0'):.3e} Pa")
print(f"eta = {model.parameters.get_value('eta'):.3e} Pa·s")
```

### Bayesian Inference Workflow

```python
from rheojax.models import Maxwell
import numpy as np

# Create model and data
model = Maxwell()
t = np.logspace(-4, -1, 80)  # s
rng = np.random.default_rng(42)
G_data = 1e5 * np.exp(-t / 0.01) + rng.normal(0, 1e3, t.size)  # Pa

# Step 1: NLSQ optimization (fast point estimate)
model.fit(t, G_data, test_mode='relaxation')
print(f"NLSQ: G0={model.parameters.get_value('G0'):.3e}")

# Step 2: Bayesian inference with warm-start (4 chains by default)
result = model.fit_bayesian(
    t, G_data,
    num_warmup=1000,
    num_samples=2000,
    # num_chains=4 (default), use num_chains=1 for quick demos
    # seed=42 for reproducibility
)

# Step 3: Analyze results
print(f"Posterior mean: G0={result.summary['G0']['mean']:.3e} ± {result.summary['G0']['std']:.3e}")
print(f"Convergence: R-hat={result.diagnostics['r_hat']['G0']:.4f}, ESS={result.diagnostics['ess']['G0']:.0f}")

# Get credible intervals
intervals = model.get_credible_intervals(result.posterior_samples, credibility=0.95)
print(f"G0 95% CI: [{intervals['G0'][0]:.3e}, {intervals['G0'][1]:.3e}]")
```

### Bayesian Pipeline with ArviZ Diagnostics

```python
from rheojax.pipeline.bayesian import BayesianPipeline

pipeline = BayesianPipeline()

# Fluent API: load → fit_nlsq → fit_bayesian → plot → save
(pipeline
    .load('data.csv', x_col='time', y_col='relaxation_modulus')
    .fit_nlsq('maxwell')
    .fit_bayesian(num_samples=2000, num_warmup=1000)  # num_chains=4 by default
    .plot_posterior()
    .plot_trace()
    .save('results.hdf5'))

# ArviZ diagnostic plots (MCMC quality assessment)
(pipeline
    .plot_pair(divergences=True)        # Parameter correlations with divergences
    .plot_forest(hdi_prob=0.95)         # Credible intervals comparison
    .plot_energy()                       # NUTS energy diagnostic
    .plot_autocorr()                     # Mixing diagnostic
    .plot_rank()                         # Convergence diagnostic
    .plot_ess(kind='local'))            # Effective sample size
```

**Reference:** See [Bayesian Inference Guide](docs/source/user_guide/03_advanced_topics/bayesian_inference.rst) for:
- When and why to use Bayesian inference
- NLSQ → NUTS → ArviZ workflow walkthrough
- Troubleshooting convergence issues
- Best practices checklist

### Model-Data Compatibility Checking

RheoJAX detects when models are inappropriate for data based on physics:

```python
from rheojax.models import FractionalZenerSolidSolid
from rheojax.utils.compatibility import check_model_compatibility, format_compatibility_message
import numpy as np

# Generate exponential decay data
t = np.logspace(-2, 2, 50)
G_t = 1e5 * np.exp(-t / 1.0)

# Check compatibility before fitting
model = FractionalZenerSolidSolid()
compat = check_model_compatibility(
    model, t=t, G_t=G_t, test_mode='relaxation'
)

# Get report
print(format_compatibility_message(compat))
# Output:
# ⚠ Model may not be appropriate for this data
#   Confidence: 90%
#   Detected decay: exponential
#   Material type: viscoelastic_liquid
#
# Warnings:
#   • FZSS model expects Mittag-Leffler (power-law) relaxation, but data shows exponential decay.
#
# Recommended alternative models:
#   • Maxwell
#   • Zener

# Or enable checking during fit
model.fit(t, G_t, check_compatibility=True)  # Warns if incompatible
```

**Features:**
- Screens the decay type (exponential, power-law, stretched, Mittag-Leffler)
- Classifies the material type (solid, liquid, gel, viscoelastic) from the data window
- Suggests alternative models when the data look incompatible
- Error messages explain physics mismatches

The reported percentage is a heuristic score assigned by the classifier
branch, not a statistical confidence. Treat the result as screening: a finite
time window, or the limit between fractional and integer-order response, can
make the decay type ambiguous.

**Reference:** [Model Selection Guide](docs/source/user_guide/02_model_usage/model_selection.rst) for decision flowcharts and model characteristics.

### Working with Parameters

```python
from rheojax.core import ParameterSet

# Create parameter set
params = ParameterSet()
params.add("E", value=1000.0, bounds=(100, 10000), units="Pa")
params.add("tau", value=1.0, bounds=(0.1, 100), units="s")

# Get/set values
E = params.get_value("E")
params.set_value("tau", 2.5)
```

### Data Transforms

```python
from rheojax.transforms import FFTAnalysis, Mastercurve, MutationNumber

# Inputs: a 2 Hz sinusoid sampled at 100 Hz, relaxation data G(t), and
# Maxwell sweeps at three temperatures (K) built with WLF shifts
from rheojax.core.data import RheoData
time = np.arange(0, 10, 0.01)
time_signal = RheoData(x=time, y=np.sin(2 * np.pi * 2 * time), x_units="s",
                       y_units="Pa", domain="time")
relaxation_data = RheoData(x=t, y=1e5 * np.exp(-t / 0.01), x_units="s",
                           y_units="Pa", domain="time",
                           metadata={"test_mode": "relaxation"})

def sweep(T):  # Maxwell sweep shifted by WLF a_T about 298.15 K
    a_T = 10 ** (-17.44 * (T - 298.15) / (51.6 + (T - 298.15)))
    w = np.logspace(-2, 2, 40)
    return RheoData(x=w, y=1e5 * 1j * w * a_T / (1 + 1j * w * a_T),
                    x_units="rad/s", y_units="Pa", domain="frequency",
                    metadata={"temperature": T, "test_mode": "oscillation"})

datasets = [sweep(T) for T in (288.15, 298.15, 308.15)]

# Analyze a regularly sampled signal. The frequency axis is in Hz.
fft = FFTAnalysis(window='hann', detrend=True)
freq_data = fft.transform(time_signal)
dominant_period = fft.get_characteristic_time(freq_data)

# Time-temperature superposition (mastercurves)
# WLF constants are material-specific; supply them or fit them from the data
mc = Mastercurve(reference_temp=298.15, method='wlf', C1=8.0, C2=90.0)
# or: mc.optimize_wlf_parameters(datasets)  # needs >= 3 measured curve temperatures,
#     one of which may be the reference (curves must form a connected overlap chain)

# Option 1: Create mastercurve (basic)
mastercurve = mc.create_mastercurve(datasets)

# Option 2: Transform with shift factors (for plotting)
mastercurve, shift_factors = mc.transform(datasets)

# Get parameters and arrays for analysis
wlf_params = mc.get_wlf_parameters()
temps, shifts = mc.get_shift_factors_array()

# Plateau-subtracted relaxation moment ratio. Use G(t) versus time.
mn = MutationNumber()
delta = mn.calculate(relaxation_data)
```

### Soft Glassy Rheology (SGR) Models

```python
from rheojax.models import SGRConventional, SGRGeneric

# Conventional SGR model (Sollich 1998)
# For soft glassy materials: foams, emulsions, pastes, colloidal suspensions
sgr = SGRConventional()
sgr.fit(omega, G_star, test_mode='oscillation')
# Parameters: x (noise temp 0.5-3), G0 (modulus), tau0 (attempt time)
# Canonical model: x < 1 glass, 1 < x < 2 power-law low-frequency response,
# x > 2 finite zero-shear viscosity; x = 1 and x = 2 are marginal cases.
# The oscillation kernel follows G' ~ G'' ~ omega^(x-1) at low frequency for
# 1 < x < 2 and for x > 2 has G'' ~ omega and G' ~ omega^min(x-1, 2)
# (logarithmic corrections at x = 2 and x = 3).
# The steady-flow prediction is a clipped power-law surrogate: viscosity ~
# rate^(x-2) for 1 < x < 2 and constant for x >= 2. For x < 1 (glass) the
# surrogate returns a nearly constant, weakly rising stress (an apparent yield
# stress: 815 to 1122 Pa over 1e-6 to 10 1/s at x = 0.8 with the default G0,
# tau0; the default x is 1.5). Note that
# SGRConventional flow_curve output is the viscosity (stress / rate), so it
# falls as ~1/rate there; multiply by the rate to compare with a stress.

# GENERIC framework SGR (thermodynamically consistent, Fuereder & Ilg 2013)
sgr_gen = SGRGeneric()
sgr_gen.fit(omega, G_star, test_mode='oscillation')
```

### Elasto-Plastic Models (EPM)

```python
from rheojax.models import LatticeEPM, TensorialEPM

# Lattice EPM for amorphous solids (mesoscopic simulation)
# Spatial heterogeneity, avalanches, shear banding
epm = LatticeEPM(L=32)

# Fit steady-state flow curve (shear rate in 1/s, stress in Pa)
epm.fit(shear_rate, stress, test_mode='rotation')

# Transient creep: simulate the strain response to an applied stress
t_creep = np.linspace(0.1, 5.0, 30)
strain = epm.predict(t_creep, test_mode='creep', sigma_applied=1.5).y

# Tensorial EPM for normal stress predictions
# Full stress tensor [σ_xx, σ_yy, σ_xy] with N₁, N₂ predictions
tensorial = TensorialEPM(L=16, yield_criterion='von_mises')

# Predict a flow curve with normal stresses
result = tensorial.predict(np.logspace(-1, 0, 4), test_mode='flow_curve')
sigma_xy = result.y  # Shear stress
N1 = result.metadata['N1']  # First normal stress difference

# rheojax.visualization.epm_plots.plot_lattice_fields(stress, thresholds) and
# plot_normal_stress_field(stress, nu) draw (L, L) field arrays taken from
# your own simulation state.
```

### Strain-Rate Frequency Superposition (SRFS)

```python
from rheojax.core.data import RheoData
from rheojax.transforms import SRFS, detect_shear_banding

# Each frequency sweep stores its fixed oscillatory rate amplitude (s^-1)
# in metadata["reference_gamma_dot"]. These synthetic sweeps are SGR data
# (x = 1.5) shifted along frequency by (rate / reference rate)^(2 - x).
sweeps = [
    RheoData(x=omega,
             y=truth.predict(omega * rate ** 0.5, test_mode="oscillation"),
             x_units="rad/s", y_units="Pa", domain="frequency",
             metadata={"reference_gamma_dot": rate, "test_mode": "oscillation"})
    for rate in (0.1, 1.0, 10.0)
]
srfs = SRFS(reference_gamma_dot=1.0)
master_curve, shifts = srfs.transform(sweeps, x=1.5, tau0=0.01, return_shifts=True)

# Screen a separate steady constitutive curve for decreasing branches.
has_decreasing_branch, details = detect_shear_banding(shear_rate, stress)
```

### Fluidity Models (Cooperative Flow)

```python
from rheojax.models import FluidityLocal, FluidityNonlocal

# Local fluidity model (Picard et al. 2002)
# For yield stress fluids with cooperative rearrangements
fluidity = FluidityLocal()
fluidity.fit(gamma_dot, sigma, test_mode='flow_curve')
# The steady curve constrains tau_y (Pa), K (Pa·s^n_flow), and n_flow.

# Nonlocal fluidity model with spatial correlations
# For shear-banding and spatial heterogeneity in YSFs
nonlocal_model = FluidityNonlocal(gap_width=1e-3)
nonlocal_model.parameters.set_value("xi", 1e-5)  # Cooperativity length (m)
nonlocal_model.fit(gamma_dot, sigma, test_mode='flow_curve')
```

### Isotropic-Kinematic Hardening (IKH) Models

```python
from rheojax.models import MIKH, MLIKH

# MIKH: Maxwell-Isotropic-Kinematic Hardening (Dimitriou & McKinley 2014)
# For thixotropic elasto-viscoplastic materials: waxy crude oils, drilling fluids
# Synthetic start-up curve at rate 1 1/s (time in s, stress in Pa)
t_su = np.linspace(0.01, 10.0, 60)
sigma_su = np.asarray(MIKH().predict_startup(t_su, gamma_dot=1.0))

mikh = MIKH()
mikh.fit(t_su, sigma_su, test_mode='startup', gamma_dot=1.0)
# Parameters: G (modulus), eta (Maxwell viscosity), C (kinematic hardening),
#             sigma_y0 (yield stress), tau_thix (thixotropic time), etc.

# Predict stress overshoot in startup flow
sigma_startup = mikh.predict_startup(t_su, gamma_dot=1.0)

# ML-IKH: Multi-mode extension for distributed thixotropic timescales
# Captures stretched-exponential recovery
mlikh = MLIKH(n_modes=3, yield_mode='weighted_sum')
mlikh.fit(t_su, sigma_su, test_mode='startup', gamma_dot=1.0)
```

### Shear Transformation Zone (STZ) Model

```python
from rheojax.models import STZConventional

# STZ model for amorphous solids: metallic glasses, colloidal suspensions
# Based on Langer 2008 effective temperature formulation
stz = STZConventional(variant='standard')  # 'minimal', 'standard', or 'full'

# Steady-state flow curve fitting
stz.fit(gamma_dot, sigma, test_mode='rotation')

# Transient start-up flow (stress overshoot): the start-up prediction is
# available, but fitting the 'standard' variant to a start-up curve did not
# complete in the 2026-12-04 check (JAX forward-mode differentiation error),
# so no start-up fit is shown here.

# Small-amplitude oscillatory shear (SAOS)
stz.fit(omega, G_star, test_mode='oscillation')

# Large-amplitude oscillatory shear (LAOS) simulation
strain, stress_laos = stz.simulate_laos(gamma_0=0.1, omega=1.0, n_cycles=5)
harmonics = stz.extract_harmonics(stress_laos)
```

**Key Features:**
- Three variants: minimal (steady-state), standard (aging/thixotropy), full (LAOS/back-stress)
- Captures yield stress, stress overshoot, aging, and rejuvenation
- State variables: effective temperature (χ), STZ density (Λ), orientation (m)

### Sequence of Physical Processes (SPP) for LAOS Analysis

```python
from rheojax.core.data import RheoData
from rheojax.transforms import SPPDecomposer
from rheojax.models import SPPYieldStress

# A synthetic nonlinear stress waveform: 4 cycles at 1 rad/s, 200 points per cycle
t_w = np.linspace(0.0, 8 * np.pi, 800, endpoint=False)
rheo_data = RheoData(x=t_w, y=40.0 * np.tanh(3.0 * np.sin(t_w)),
                     x_units="s", y_units="Pa", domain="time",
                     metadata={"test_mode": "oscillation"})

# Analyze a time-domain stress waveform using Fourier reconstruction.
spp = SPPDecomposer(
    omega=1.0,          # Angular frequency (rad/s)
    gamma_0=1.0,        # Strain amplitude
    n_harmonics=39,     # Rogers-parity default
)
spp.transform(rheo_data)

# Extract SPP quantities
result = spp.get_results()
G_cage = result["G_cage"]  # Time-resolved apparent cage modulus, Pa
sigma_y_static = result["sigma_sy"]  # Operational stress marker, Pa
sigma_y_dynamic = result["sigma_dy"]  # Operational stress marker, Pa

# Yield markers versus strain amplitude (synthetic values, Pa)
gamma_0_array = np.logspace(-1, 1, 12)
sigma_y_data = 20.0 + 5.0 * gamma_0_array ** 0.5

# Fit the yield stress model, then a demonstration-sized Bayesian run
# (one short chain: it shows the call, it does not establish convergence)
model = SPPYieldStress()
model.fit(gamma_0_array, sigma_y_data, test_mode='oscillation')
bayes_result = model.fit_bayesian(gamma_0_array, sigma_y_data, num_warmup=200,
                                  num_samples=200, num_chains=1, seed=0)
```

### TNT Transient Network Models

```python
from rheojax.models import TNTSingleMode, TNTCates

# Single-mode transient network
tnt = TNTSingleMode()
tnt.fit(omega, G_star, test_mode='oscillation')

# Cates living polymer model (wormlike micelles)
cates = TNTCates()
cates.fit(omega, G_star, test_mode='oscillation')

# Startup shear with stress overshoot
result = cates.simulate_startup(t, gamma_dot=1.0)
```

### VLB Transient Network Models

```python
from rheojax.models import VLBLocal, VLBVariant, VLBNonlocal

# Basic VLB transient network
vlb = VLBLocal()
vlb.fit(omega, G_star, test_mode='oscillation')

# VLB Variant with Bell force-activated dissociation
vlb_bell = VLBVariant(breakage="bell")
vlb_bell.parameters.set_value("nu", 3.0)  # Force sensitivity of the breakage rate

# VLB Nonlocal: spatially resolved profiles across the gap
vlb_nl = VLBNonlocal(n_points=51)
result = vlb_nl.simulate_steady_shear(gamma_dot_avg=10.0)
```

### HVM (Hybrid Vitrimer Model)

```python
from rheojax.models import HVMLocal

# Full HVM: permanent + exchangeable + dissociative networks
model = HVMLocal(kinetics="stress", include_dissociative=True)
model.parameters.set_value("G_P", 5000.0)   # Permanent (covalent)
model.parameters.set_value("G_E", 3000.0)   # Exchangeable (vitrimer BER)
model.parameters.set_value("G_D", 1000.0)   # Dissociative (physical)

# SAOS: two Maxwell modes + G_P plateau
omega = np.logspace(-3, 3, 100)
G_prime, G_double_prime = model.predict_saos(omega)

# Factory methods for limiting cases
partial = HVMLocal.partial_vitrimer(G_P=5000, G_E=3000, nu_0=1e10, E_a=80e3)
```

### HVNM (Hybrid Vitrimer Nanocomposite Model)

```python
from rheojax.models import HVNMLocal

# Full HVNM: 4 subnetworks (P + E + D + I interphase)
model = HVNMLocal(kinetics="stress", include_dissociative=True)
model.parameters.set_value("phi", 0.1)      # NP volume fraction
model.parameters.set_value("beta_I", 3.0)   # Interphase reinforcement

# Guth-Gold strain amplification: X(phi) = 1 + 2.5*phi + 14.1*phi^2
omega = np.logspace(-3, 3, 100)
G_prime, G_double_prime = model.predict_saos(omega)

# phi=0 recovers HVM exactly
unfilled = HVNMLocal.unfilled_vitrimer(G_P=5000, G_E=3000, G_D=1000)
```

## Tutorial Notebooks

218 tutorial notebooks organized by topic:

```
examples/
├── basic/                       # 5 notebooks: Fundamental models
│   ├── 01-maxwell-fitting.ipynb
│   ├── 02-zener-fitting.ipynb
│   ├── 03-springpot-fitting.ipynb
│   ├── 04-bingham-fitting.ipynb
│   └── 05-power-law-fitting.ipynb
├── transforms/                  # 13 notebooks: Data analysis workflows
│   ├── 01-fft-analysis.ipynb
│   ├── 02-mastercurve-tts.ipynb
│   ├── 02b-mastercurve-wlf-validation.ipynb
│   ├── 03-mutation-number.ipynb
│   ├── 04-owchirp-laos-analysis.ipynb
│   ├── 05-smooth-derivative.ipynb
│   ├── 06-mastercurve_auto_shift.ipynb
│   ├── 07-srfs-strain-rate-superposition.ipynb
│   ├── 08-cox-merz-validation.ipynb
│   ├── 09-prony-conversion.ipynb
│   ├── 10-spectrum-inversion.ipynb
│   ├── 11-lve-envelope.ipynb
│   └── 12-spp-decomposition.ipynb
├── bayesian/                    # 9 notebooks: Bayesian inference (including SPP)
│   ├── 01-bayesian-basics.ipynb
│   ├── 02-prior-selection.ipynb
│   ├── 03-convergence-diagnostics.ipynb
│   ├── 04-model-comparison.ipynb
│   ├── 05-uncertainty-propagation.ipynb
│   ├── 06-bayesian_workflow_demo.ipynb
│   ├── 07-gmm_bayesian_workflow.ipynb
│   ├── 08-spp-laos.ipynb
│   └── 09-spp-rheojax-workflow.ipynb
├── advanced/                    # 10 notebooks: Production patterns
│   ├── 01-multi-technique-fitting.ipynb
│   ├── 02-batch-processing.ipynb
│   ├── 03-custom-models.ipynb
│   ├── 04-fractional-models-deep-dive.ipynb
│   ├── 05-performance-optimization.ipynb
│   ├── 06-frequentist-model-selection.ipynb
│   ├── 07-trios_chunked_reading_example.ipynb
│   ├── 08-generalized_maxwell_fitting.ipynb
│   ├── 09-sgr-soft-glassy-rheology.ipynb
│   └── 10-spp-laos-tutorial.ipynb
├── io/                          # 1 notebook: I/O demonstrations
│   └── plot_trios_complex_modulus.ipynb
├── dmt/                         # 6 notebooks: DMT thixotropic model
│   ├── 01_dmt_flow_curve.ipynb
│   ├── 02_dmt_startup_shear.ipynb
│   ├── 03_dmt_stress_relaxation.ipynb
│   ├── 04_dmt_creep.ipynb
│   ├── 05_dmt_saos.ipynb
│   └── 06_dmt_laos.ipynb
├── epm/                         # 6 notebooks: Elasto-plastic models
│   ├── 01_epm_flow_curve.ipynb
│   ├── 02_epm_saos.ipynb
│   ├── 03_epm_startup.ipynb
│   ├── 04_epm_creep.ipynb
│   ├── 05_epm_relaxation.ipynb
│   └── 06_epm_visualization.ipynb
├── fikh/                        # 12 notebooks: FIKH + FMLIKH models
│   ├── 01_fikh_flow_curve.ipynb
│   ├── 02_fikh_startup_shear.ipynb
│   ├── 03_fikh_stress_relaxation.ipynb
│   ├── 04_fikh_creep.ipynb
│   ├── 05_fikh_saos.ipynb
│   ├── 06_fikh_laos.ipynb
│   ├── 07_fmlikh_flow_curve.ipynb
│   ├── 08_fmlikh_startup_shear.ipynb
│   ├── 09_fmlikh_stress_relaxation.ipynb
│   ├── 10_fmlikh_creep.ipynb
│   ├── 11_fmlikh_saos.ipynb
│   └── 12_fmlikh_laos.ipynb
├── fluidity/                    # 24 notebooks: Fluidity + Saramito (local & nonlocal)
│   ├── 01_fluidity_local_flow_curve.ipynb
│   ├── 02_fluidity_local_startup.ipynb
│   ├── 03_fluidity_local_creep.ipynb
│   ├── 04_fluidity_local_relaxation.ipynb
│   ├── 05_fluidity_local_saos.ipynb
│   ├── 06_fluidity_local_laos.ipynb
│   ├── 07_fluidity_nonlocal_flow_curve.ipynb
│   ├── 08_fluidity_nonlocal_startup.ipynb
│   ├── 09_fluidity_nonlocal_creep.ipynb
│   ├── 10_fluidity_nonlocal_relaxation.ipynb
│   ├── 11_fluidity_nonlocal_saos.ipynb
│   ├── 12_fluidity_nonlocal_laos.ipynb
│   ├── 13_saramito_local_flow_curve.ipynb
│   ├── 14_saramito_local_startup.ipynb
│   ├── 15_saramito_local_creep.ipynb
│   ├── 16_saramito_local_relaxation.ipynb
│   ├── 17_saramito_local_saos.ipynb
│   ├── 18_saramito_local_laos.ipynb
│   ├── 19_saramito_nonlocal_flow_curve.ipynb
│   ├── 20_saramito_nonlocal_startup.ipynb
│   ├── 21_saramito_nonlocal_creep.ipynb
│   ├── 22_saramito_nonlocal_relaxation.ipynb
│   ├── 23_saramito_nonlocal_saos.ipynb
│   └── 24_saramito_nonlocal_laos.ipynb
├── giesekus/                    # 7 notebooks: Giesekus constitutive model
│   ├── 01_giesekus_flow_curve.ipynb
│   ├── 02_giesekus_saos.ipynb
│   ├── 03_giesekus_startup.ipynb
│   ├── 04_giesekus_normal_stresses.ipynb
│   ├── 05_giesekus_creep.ipynb
│   ├── 06_giesekus_relaxation.ipynb
│   └── 07_giesekus_laos.ipynb
├── hl/                          # 6 notebooks: Hebraud-Lequeux model
│   ├── 01_hl_flow_curve.ipynb
│   ├── 02_hl_relaxation.ipynb
│   ├── 03_hl_creep.ipynb
│   ├── 04_hl_saos.ipynb
│   ├── 05_hl_startup.ipynb
│   └── 06_hl_laos.ipynb
├── hvm/                         # 8 notebooks: Hybrid Vitrimer Model (Part A forward + Part B fit)
│   ├── 01_hvm_saos.ipynb                   # SAOS: forward + NLSQ/NUTS
│   ├── 02_hvm_stress_relaxation.ipynb      # Relaxation: forward + NLSQ/NUTS
│   ├── 03_hvm_startup_shear.ipynb          # Startup: forward + NLSQ/NUTS
│   ├── 04_hvm_creep.ipynb                  # Creep: forward + NLSQ/NUTS
│   ├── 05_hvm_flow_curve.ipynb             # Flow curve: forward + NLSQ/NUTS
│   ├── 06_hvm_laos.ipynb                   # LAOS: forward + NLSQ/NUTS
│   ├── 07_hvm_overview.ipynb               # Architecture overview + Epstein SAOS fit
│   └── 08_hvm_fit_demo.ipynb               # Multi-protocol positive-control demo
├── hvnm/                        # 9 notebooks: Hybrid Vitrimer Nanocomposite (Part A forward + Part B fit)
│   ├── 01_hvnm_saos.ipynb                  # SAOS: forward + NLSQ/NUTS
│   ├── 02_hvnm_stress_relaxation.ipynb     # Relaxation: forward + NLSQ/NUTS
│   ├── 03_hvnm_startup_shear.ipynb         # Startup: forward + NLSQ/NUTS
│   ├── 04_hvnm_creep.ipynb                 # Creep: forward + NLSQ/NUTS
│   ├── 05_hvnm_flow_curve.ipynb            # Flow curve: forward + NLSQ/NUTS
│   ├── 06_hvnm_laos.ipynb                  # LAOS: forward + NLSQ/NUTS
│   ├── 07_hvnm_limiting_cases.ipynb        # phi=0 → HVM recovery
│   ├── 08_data_intake_and_qc.ipynb         # Real-data intake & QC tutorial
│   └── 09_global_multi_protocol.ipynb      # Multi-protocol joint fit
├── ikh/                         # 12 notebooks: MIKH + MLIKH models
│   ├── 01_mikh_flow_curve.ipynb
│   ├── 02_mikh_startup_shear.ipynb
│   ├── 03_mikh_stress_relaxation.ipynb
│   ├── 04_mikh_creep.ipynb
│   ├── 05_mikh_saos.ipynb
│   ├── 06_mikh_laos.ipynb
│   ├── 07_mlikh_flow_curve.ipynb
│   ├── 08_mlikh_startup_shear.ipynb
│   ├── 09_mlikh_stress_relaxation.ipynb
│   ├── 10_mlikh_creep.ipynb
│   ├── 11_mlikh_saos.ipynb
│   └── 12_mlikh_laos.ipynb
├── itt_mct/                     # 12 notebooks: ITT-MCT Schematic + Isotropic
│   ├── 01_schematic_flow_curve.ipynb
│   ├── 02_schematic_startup_shear.ipynb
│   ├── 03_schematic_stress_relaxation.ipynb
│   ├── 04_schematic_creep.ipynb
│   ├── 05_schematic_saos.ipynb
│   ├── 06_schematic_laos.ipynb
│   ├── 07_isotropic_flow_curve.ipynb
│   ├── 08_isotropic_startup_shear.ipynb
│   ├── 09_isotropic_stress_relaxation.ipynb
│   ├── 10_isotropic_creep.ipynb
│   ├── 11_isotropic_saos.ipynb
│   └── 12_isotropic_laos.ipynb
├── sgr/                         # 6 notebooks: Soft Glassy Rheology
│   ├── 01_sgr_flow_curve.ipynb
│   ├── 02_sgr_stress_relaxation.ipynb
│   ├── 03_sgr_saos.ipynb
│   ├── 04_sgr_creep.ipynb
│   ├── 05_sgr_startup.ipynb
│   └── 06_sgr_laos.ipynb
├── stz/                         # 6 notebooks: Shear Transformation Zone
│   ├── 01_stz_flow_curve.ipynb
│   ├── 02_stz_startup_shear.ipynb
│   ├── 03_stz_stress_relaxation.ipynb
│   ├── 04_stz_creep.ipynb
│   ├── 05_stz_saos.ipynb
│   └── 06_stz_laos.ipynb
├── tnt/                         # 30 notebooks: 5 TNT sub-models × 6 protocols
│   ├── 01-06: SingleMode (flow, startup, relaxation, creep, SAOS, LAOS)
│   ├── 07-12: Cates (flow, startup, relaxation, creep, SAOS, LAOS)
│   ├── 13-18: LoopBridge (flow, startup, relaxation, creep, SAOS, LAOS)
│   ├── 19-24: MultiSpecies (flow, startup, relaxation, creep, SAOS, LAOS)
│   └── 25-30: StickyRouse (flow, startup, relaxation, creep, SAOS, LAOS)
├── vlb/                         # 16 notebooks: VLB transient network models
│   ├── 01_vlb_flow_curve.ipynb
│   ├── 02_vlb_startup_shear.ipynb
│   ├── 03_vlb_stress_relaxation.ipynb
│   ├── 04_vlb_creep.ipynb
│   ├── 05_vlb_saos.ipynb
│   ├── 06_vlb_laos.ipynb
│   ├── 07_vlb_bayesian_workflow.ipynb       # Bayesian inference
│   ├── 08_vlb_bell_shear_thinning.ipynb     # Bell model extension
│   ├── 09_vlb_fene_extensional.ipynb        # FENE extensibility
│   ├── 10_vlb_nonlocal_banding.ipynb        # Nonlocal PDE
│   ├── 11_vlb_flow_curve_nlsq_to_nuts.ipynb # NLSQ → NUTS workflows
│   ├── 12_vlb_creep_nlsq_to_nuts.ipynb
│   ├── 13_vlb_stress_relaxation_nlsq_to_nuts.ipynb
│   ├── 14_vlb_startup_shear_nlsq_to_nuts.ipynb
│   ├── 15_vlb_saos_nlsq_to_nuts.ipynb
│   └── 16_vlb_laos_nlsq_to_nuts.ipynb
└── verification/                # 20 notebooks: Cross-model validation
    ├── 00_verification_index.ipynb
    ├── 01-06: Protocol validators (flow curve, creep, stress relaxation, startup shear, SAOS, LAOS)
    ├── creep/                   # 3 notebooks (mucus, perihepatic abscess, polystyrene)
    ├── flow_curve/              # 1 notebook (emulsion)
    ├── saos/                    # 3 notebooks (chia pudding, metal network, model evaluator)
    └── stress_relaxation/       # 6 notebooks (fish muscle, laponite, liquid foam, polyethylene, polypropylene, polystyrene)
```

See `examples/README.md` for learning path guide.

## Graphical User Interface (GUI)

RheoJAX includes an optional GUI built with PySide6/Qt6 for interactive analysis:

### Launching

```bash
# From command line
rheojax-gui

# Start maximized (useful on high-DPI desktops)
rheojax-gui --maximized

# Open a saved project file
rheojax-gui --project analysis.rheojax

# Or from Python
from rheojax.gui import main
main()
```

### Features

- **Data Loading**: Import CSV, Excel, TRIOS, and Anton Paar formats with preview
- **Model Fitting**: Interactive NLSQ curve fitting with real-time visualization
- **Bayesian Inference**: MCMC sampling with progress tracking
- **Pipeline Mode**: Batch fit/transform/export workflows over multiple datasets
- **Diagnostics**: ArviZ plots (trace, forest, pair, energy, ESS, rank, autocorr)
- **Transforms**: Apply mastercurve, FFT, and derivative transforms
- **Export**: Save results, figures, and reports in multiple formats
- **Project Save/Load**: Store and restore complete analysis projects (.rheojax format)

See [GUI Reference Guide](https://rheojax.readthedocs.io/en/latest/user_guide/06_gui/index.html) for detailed documentation.

## Documentation

Documentation: [https://rheojax.readthedocs.io](https://rheojax.readthedocs.io)

### Key Topics

- [Getting Started](https://rheojax.readthedocs.io/en/latest/quickstart.html) - Installation and basic usage
- [Core Concepts](https://rheojax.readthedocs.io/en/latest/user_guide/01_fundamentals/index.html) - RheoData, Parameters, Test Modes
- [Bayesian Inference](https://rheojax.readthedocs.io/en/latest/user_guide/03_advanced_topics/bayesian_inference.html) - NLSQ → NUTS workflow, ArviZ diagnostics
- [SGR Analysis](https://rheojax.readthedocs.io/en/latest/user_guide/03_advanced_topics/sgr_analysis.html) - Soft Glassy Rheology framework
- [SPP Analysis](https://rheojax.readthedocs.io/en/latest/user_guide/03_advanced_topics/spp_analysis.html) - Sequence of Physical Processes for LAOS
- [GUI Reference](https://rheojax.readthedocs.io/en/latest/user_guide/06_gui/index.html) - Graphical user interface
- [Pipeline API](https://rheojax.readthedocs.io/en/latest/user_guide/04_practical_guides/pipeline_api.html) - High-level workflows
- [I/O Guide](https://rheojax.readthedocs.io/en/latest/user_guide/04_practical_guides/data_io.html) - Reading and writing data
- [Visualization Guide](https://rheojax.readthedocs.io/en/latest/user_guide/04_practical_guides/visualization.html) - Creating plots
- [API Reference](https://rheojax.readthedocs.io/en/latest/api_reference.html) - API documentation

### Model Handbooks

- [SGR Models](https://rheojax.readthedocs.io/en/latest/models/sgr/sgr_conventional.html) - SGR Conventional and GENERIC models
- [STZ Models](https://rheojax.readthedocs.io/en/latest/models/stz/stz_conventional.html) - Shear Transformation Zone (Langer 2008)
- [EPM Models](https://rheojax.readthedocs.io/en/latest/models/epm/lattice_epm.html) - Elasto-Plastic lattice and tensorial models
- [Fluidity Models](https://rheojax.readthedocs.io/en/latest/models/fluidity/fluidity_local.html) - Local and nonlocal cooperative flow
- [Fluidity-Saramito Models](https://rheojax.readthedocs.io/en/latest/models/fluidity/saramito_evp.html) - Tensorial EVP with thixotropy
- [IKH Models](https://rheojax.readthedocs.io/en/latest/models/ikh/index.html) - MIKH and ML-IKH for thixotropic EVP materials
- [SPP Models](https://rheojax.readthedocs.io/en/latest/models/spp/spp_decomposer.html) - SPP Decomposer and Yield Stress models
- [Giesekus Models](https://rheojax.readthedocs.io/en/latest/models/giesekus/index.html) - Nonlinear viscoelastic polymer solutions
- [DMT Models](https://rheojax.readthedocs.io/en/latest/models/dmt/index.html) - de Souza Mendes-Thompson thixotropic models
- [ITT-MCT Models](https://rheojax.readthedocs.io/en/latest/models/itt_mct/index.html) - Mode-Coupling Theory for dense colloids
- [TNT Models](https://rheojax.readthedocs.io/en/latest/models/tnt/index.html) - Transient network theory (5 variants)
- [VLB Models](https://rheojax.readthedocs.io/en/latest/models/vlb/index.html) - Vernerey-Long-Brighenti transient networks
- [HVM Models](https://rheojax.readthedocs.io/en/latest/models/hvm/index.html) - Hybrid Vitrimer Model
- [HVNM Models](https://rheojax.readthedocs.io/en/latest/models/hvnm/index.html) - Hybrid Vitrimer Nanocomposite Model

## Performance

### NLSQ Optimization Performance

NLSQ performance compared to scipy:

| Dataset Size | scipy (Powell) | NLSQ (JAX) | Speedup |
|--------------|----------------|------------|---------|
| 50 points    | 180 ms        | 35 ms      | 5x      |
| 500 points   | 920 ms        | 48 ms      | 19x     |
| 5000 points  | 8.2 s         | 95 ms      | 86x     |
| 50000 points | 94 s          | 350 ms     | 270x    |

### Bayesian Warm-Start Performance

NLSQ → NUTS warm-start improves MCMC convergence:

| Method | Convergence Time | Divergences | ESS/sec |
|--------|------------------|-------------|---------|
| Cold start (no prior fit) | 45s | 15% | 44 |
| NLSQ warm-start | 18s | 0.2% | 111 |
| **Improvement** | **2.5x faster** | **75x fewer** | **2.5x higher** |

*Benchmarks on M1 MacBook Pro. GPU acceleration provides additional 5-20x speedups for large datasets.*

Without a prior `fit()`, NUTS can also settle far from the data and still report good R-hat; `fit_bayesian` emits a `RuntimeWarning` in that case.

## Contributing

Contributions are accepted. See [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Clone repository
git clone https://github.com/imewei/rheojax.git
cd rheojax

# Install all dependencies (uses uv.lock as single source of truth)
uv sync

# Install pre-commit hooks
pre-commit install

# Run smoke tests (CI gate, ~2360 tests)
uv run pytest -n 4 -m "smoke"

# Run full test suite (~10,500 tests)
uv run pytest -n 4

# Format and lint
make format && make quick
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use rheojax in your research, please cite:

```bibtex
@software{rheo2024,
  title = {RheoJAX: JAX-Powered Rheological Analysis with Bayesian Inference},
  year = {2024-2026},
  author = {Wei Chen},
  url = {https://github.com/imewei/rheojax},
  version = {0.7.2}
}
```

## Acknowledgments

Built on open-source software:

- [JAX](https://github.com/google/jax) for automatic differentiation and acceleration
- [NLSQ](https://github.com/imewei/NLSQ) for GPU-accelerated nonlinear least squares
- [NumPyro](https://github.com/pyro-ppl/numpyro) for probabilistic programming
- [ArviZ](https://github.com/arviz-devs/arviz) for Bayesian visualization
- [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/) for numerical computing
- [matplotlib](https://matplotlib.org/) for visualization

## Support

- Documentation: [https://rheojax.readthedocs.io](https://rheojax.readthedocs.io)
- Issues: [GitHub Issues](https://github.com/imewei/rheojax/issues)
- Email: wchen@anl.gov

## Roadmap

See [CHANGELOG.md](CHANGELOG.md) for development history and [examples/](examples/) for tutorial notebooks.

---

Wei Chen
