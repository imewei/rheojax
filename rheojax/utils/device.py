"""GPU detection and warning utilities for RheoJAX (System CUDA version).

This module provides utilities to detect GPU availability and warn users
when they have GPU hardware available but are using CPU-only JAX.
"""

from __future__ import annotations

import subprocess  # nosec B404  # noqa: S404
from typing import Any

from rheojax.logging import get_logger

logger = get_logger(__name__)


def get_system_cuda_version() -> tuple[str | None, int | None]:
    """Detect system CUDA version from nvcc.

    Returns
    -------
    tuple[str | None, int | None]
        Tuple of (full_version, major_version) or (None, None) if not found.
        Example: ("12.6", 12) or ("13.0", 13)
    """
    logger.debug("Detecting system CUDA version via nvcc")
    try:
        result = subprocess.run(  # nosec: B603,B607
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0:
            # Parse "release X.Y" from output
            for line in result.stdout.split("\n"):
                if "release" in line.lower():
                    # Extract version like "12.6" from "release 12.6, V12.6.77"
                    parts = line.split("release")[-1].strip()
                    version = parts.split(",")[0].strip()
                    major = int(version.split(".")[0])
                    logger.info("CUDA version detected", version=version, major=major)
                    return version, major

    except subprocess.TimeoutExpired:
        logger.debug("nvcc timed out")
    except FileNotFoundError:
        logger.debug("nvcc not found")
    except (ValueError, IndexError) as e:
        logger.error("Failed to parse CUDA version", error=str(e), exc_info=True)
    except Exception as e:
        logger.error("CUDA detection failed", error=str(e), exc_info=True)

    return None, None


def get_gpu_info() -> tuple[str | None, float | None]:
    """Detect GPU name and SM version.

    Returns
    -------
    tuple[str | None, float | None]
        Tuple of (gpu_name, sm_version) or (None, None) if not found.
        Example: ("NVIDIA GeForce RTX 4090", 8.9)
    """
    try:
        result = subprocess.run(  # nosec: B603,B607
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0 and result.stdout.strip():
            line = result.stdout.strip().split("\n")[0]
            parts = line.split(", ")
            if len(parts) >= 2:
                gpu_name = parts[0]
                sm_version = float(parts[1])
                return gpu_name, sm_version

    except subprocess.TimeoutExpired:
        logger.debug("nvidia-smi timed out")
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
    except (ValueError, IndexError) as e:
        logger.debug(f"Failed to parse GPU info: {e}")
    except Exception as e:
        logger.debug(f"GPU detection failed: {e}")

    return None, None


def get_recommended_package() -> str | None:
    """Get recommended JAX package based on system CUDA.

    Returns
    -------
    str | None
        Package name like "jax[cuda12-local]" or "jax[cuda13-local]",
        or None if no compatible setup found.
    """
    cuda_version, cuda_major = get_system_cuda_version()
    gpu_name, sm_version = get_gpu_info()

    if cuda_major is None:
        logger.debug("No system CUDA detected")
        return None

    if sm_version is None:
        logger.debug("No GPU detected")
        return None

    # Check compatibility
    if cuda_major == 13:
        if sm_version >= 7.5:
            return "jax[cuda13-local]"
        else:
            logger.debug(f"GPU SM {sm_version} doesn't support CUDA 13")
            return None
    elif cuda_major == 12:
        if sm_version >= 5.2:
            return "jax[cuda12-local]"
        else:
            logger.debug(f"GPU SM {sm_version} too old for CUDA 12")
            return None
    else:
        logger.debug(f"CUDA {cuda_major} not supported")
        return None


def check_plugin_conflicts() -> list[str]:
    """Check for known JAX CUDA plugin conflicts.

    Returns
    -------
    list[str]
        List of issue descriptions (empty = no issues).
    """
    issues = []
    try:
        import importlib.metadata as md

        jaxlib_v = md.version("jaxlib")

        cuda12 = cuda13 = None
        try:
            cuda12 = md.version("jax-cuda12-plugin")
        except md.PackageNotFoundError:
            pass
        try:
            cuda13 = md.version("jax-cuda13-plugin")
        except md.PackageNotFoundError:
            pass

        # Check for dual plugin conflict
        if cuda12 and cuda13:
            issues.append(
                f"Both cuda12 ({cuda12}) and cuda13 ({cuda13}) plugins installed. "
                "Only ONE can be active — this causes PJRT registration conflicts."
            )

        # Check for version mismatch
        for name, version in [("cuda12", cuda12), ("cuda13", cuda13)]:
            if version and version != jaxlib_v:
                issues.append(
                    f"jax-{name}-plugin {version} != jaxlib {jaxlib_v}. "
                    "Plugin version must exactly match jaxlib."
                )

    except Exception as e:
        logger.debug(f"Plugin conflict check failed: {e}")

    return issues


def check_gpu_availability(warn: bool = True) -> bool:
    """Check if GPU is available but not being used by JAX.

    Prints a helpful warning if GPU hardware and system CUDA are detected
    but JAX is running in CPU-only mode.

    Parameters
    ----------
    warn : bool, optional
        If True, print warning when GPU available but not used.
        Default is True.

    Returns
    -------
    bool
        True if GPU is being used by JAX, False otherwise.

    Examples
    --------
    Call this at package initialization or in CLI entry points:

    >>> from rheojax.utils.device import check_gpu_availability
    >>> check_gpu_availability()  # Prints warning if GPU detected but not used
    """
    try:
        gpu_name, sm_version = get_gpu_info()
        cuda_version, cuda_major = get_system_cuda_version()

        if gpu_name is None:
            logger.debug("No GPU hardware detected")
            return False

        # Check if JAX is using GPU
        # SUP-012: Use safe_import_jax() instead of direct import jax
        from rheojax.core.jax_config import safe_import_jax

        jax_mod, _ = safe_import_jax()

        devices = jax_mod.devices()
        using_gpu = any("cuda" in str(d).lower() for d in devices)

        if using_gpu:
            # Check for plugin issues even when GPU works
            issues = check_plugin_conflicts()
            for issue in issues:
                logger.warning(f"Plugin issue: {issue}")
            return True

        # GPU available but not being used
        if warn:
            _print_gpu_warning(gpu_name, sm_version, cuda_version, cuda_major)

        return False

    except ImportError:
        logger.debug("JAX not installed")
        return False
    except Exception as e:
        logger.debug(f"GPU check failed: {e}")
        return False


def _print_gpu_warning(
    gpu_name: str,
    sm_version: float | None,
    cuda_version: str | None,
    cuda_major: int | None,
) -> None:
    """Print warning about GPU acceleration availability."""
    print("\nGPU AVAILABLE BUT NOT USED")
    print(f"  GPU: {gpu_name} (SM {sm_version})")
    print(f"  System CUDA: {cuda_version or 'Not found'}")

    try:
        from rheojax.core.jax_config import safe_import_jax

        jax_mod, _ = safe_import_jax()
        print(f"  JAX backend: {jax_mod.default_backend()}")
    except ImportError:
        print("  JAX backend: unknown")

    issues = check_plugin_conflicts()
    if issues:
        print("\n  Issues detected:")
        for issue in issues:
            print(f"    - {issue}")

    print("\n  Fix: make install-jax-gpu")
    pkg = get_recommended_package()
    if pkg:
        print(
            "  Or:  pip uninstall -y jax jaxlib "
            "jax-cuda13-plugin jax-cuda13-pjrt "
            "jax-cuda12-plugin jax-cuda12-pjrt"
        )
        print(f'       pip install "{pkg}"')
    print()


def get_device_info() -> dict:
    """Get comprehensive device information.

    Returns
    -------
    dict
        Dictionary with:
        - jax_version: JAX version string
        - jax_backend: Current backend (cpu, gpu)
        - devices: List of device strings
        - gpu_count: Number of GPU devices
        - using_gpu: Boolean
        - gpu_hardware: GPU name
        - gpu_sm_version: SM version (float)
        - system_cuda_version: System CUDA version string
        - system_cuda_major: System CUDA major version (int)
        - recommended_package: Recommended JAX package
    """
    info: dict[str, Any] = {
        "jax_version": None,
        "jax_backend": None,
        "devices": [],
        "gpu_count": 0,
        "using_gpu": False,
        "gpu_hardware": None,
        "gpu_sm_version": None,
        "system_cuda_version": None,
        "system_cuda_major": None,
        "recommended_package": None,
        "plugin_issues": [],
    }

    # JAX info — use safe_import_jax() per project convention
    try:
        from rheojax.core.jax_config import safe_import_jax

        jax_mod, _ = safe_import_jax()
        info["jax_version"] = jax_mod.__version__
        info["jax_backend"] = jax_mod.default_backend()
        devices = jax_mod.devices()
        info["devices"] = [str(d) for d in devices]
        info["gpu_count"] = sum(1 for d in devices if "cuda" in str(d).lower())
        info["using_gpu"] = info["gpu_count"] > 0
    except ImportError:
        pass

    # GPU hardware info
    gpu_name, sm_version = get_gpu_info()
    info["gpu_hardware"] = gpu_name
    info["gpu_sm_version"] = sm_version

    # System CUDA info
    cuda_version, cuda_major = get_system_cuda_version()
    info["system_cuda_version"] = cuda_version
    info["system_cuda_major"] = cuda_major

    # Recommended package and plugin health
    info["recommended_package"] = get_recommended_package()
    info["plugin_issues"] = check_plugin_conflicts()

    return info


def get_gpu_memory_info() -> dict:
    """Get GPU memory information using nvidia-smi.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'total_mb': Total GPU memory in MB
        - 'used_mb': Used GPU memory in MB
        - 'free_mb': Free GPU memory in MB
        - 'utilization_percent': GPU utilization percentage

    With more than one GPU the same keys hold the totals across all GPUs
    (memory summed, utilization averaged) and an extra ``'gpus'`` key holds
    the per-GPU list of dicts with the four keys above. Single-GPU output is
    unchanged (no ``'gpus'`` key).

    Returns empty dict if nvidia-smi is not available.

    Examples
    --------
    >>> from rheojax.utils.device import get_gpu_memory_info
    >>> info = get_gpu_memory_info()
    >>> if info:
    ...     print(f"GPU Memory: {info['used_mb']}/{info['total_mb']} MB")
    """
    try:
        result = subprocess.run(  # nosec: B603,B607
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0:
            # nvidia-smi prints one CSV line per GPU.
            gpus = []
            for line in result.stdout.strip().splitlines():
                values = line.split(",")
                if len(values) < 4:
                    return {}
                gpus.append(
                    {
                        "total_mb": int(values[0].strip()),
                        "used_mb": int(values[1].strip()),
                        "free_mb": int(values[2].strip()),
                        "utilization_percent": int(values[3].strip()),
                    }
                )
            if len(gpus) == 1:
                return gpus[0]
            if gpus:
                agg = {
                    k: sum(g[k] for g in gpus)
                    for k in ("total_mb", "used_mb", "free_mb")
                }
                agg["utilization_percent"] = round(
                    sum(g["utilization_percent"] for g in gpus) / len(gpus)
                )
                agg["gpus"] = gpus
                return agg

    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass

    return {}


def print_device_summary() -> None:
    """Print a summary of available compute devices.

    Displays:
    - JAX version
    - Available devices (CPU/GPU)
    - GPU memory info (if available)
    - Warning if GPU hardware is detected but not being used

    Examples
    --------
    >>> from rheojax.utils.device import print_device_summary
    >>> print_device_summary()
    JAX Device Summary
    ==================
    JAX version: 0.8.0
    Devices: [CpuDevice(id=0)]
    Using: CPU-only
    """
    print("\nJAX Device Summary")
    print("==================")

    try:
        # SUP-012: Use safe_import_jax() instead of direct import jax
        from rheojax.core.jax_config import safe_import_jax

        jax_mod, _ = safe_import_jax()

        print(f"JAX version: {jax_mod.__version__}")

        devices = jax_mod.devices()
        print(f"Devices: {devices}")

        has_gpu = any(
            "cuda" in str(d).lower() or "gpu" in str(d).lower() for d in devices
        )

        if has_gpu:
            print("Using: GPU acceleration")

            # Try to get GPU memory info
            mem_info = get_gpu_memory_info()
            if mem_info:
                print(
                    f"GPU Memory: {mem_info['used_mb']}/{mem_info['total_mb']} MB "
                    f"({mem_info['utilization_percent']}% utilized)"
                )
        else:
            print("Using: CPU-only")

            # Check if GPU hardware is available but not being used
            check_gpu_availability()

    except ImportError:
        print("JAX not installed")

    print()
