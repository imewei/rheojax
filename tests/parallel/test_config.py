"""Tests for parallel configuration."""

import os
from contextlib import contextmanager
from unittest.mock import patch

import pytest


@contextmanager
def _no_xdist_env(**extra):
    """Context manager that clears PYTEST_XDIST_WORKER to test non-sequential paths.

    Under pytest-xdist, is_sequential_mode() auto-returns True, which masks
    the behavior of worker count overrides. This helper creates a clean env.
    """
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTEST_XDIST_WORKER"}
    clean_env.update(extra)
    with patch.dict(os.environ, clean_env, clear=True):
        yield


class TestParallelConfig:
    """Test adaptive parallelism configuration."""

    def test_default_workers_returns_positive_int(self):
        from rheojax.parallel.config import get_default_workers

        n = get_default_workers()
        assert isinstance(n, int)
        assert n >= 1

    def test_env_override_workers(self):
        from rheojax.parallel.config import get_default_workers

        with _no_xdist_env(RHEOJAX_PARALLEL_WORKERS="8"):
            assert get_default_workers() == 8

    @pytest.mark.parametrize("val", ["1", "true", "TRUE", "yes", "on"])
    def test_boolean_env_truthy_spellings(self, val):
        from rheojax.parallel.config import get_parallel_config, is_sequential_mode

        with _no_xdist_env(RHEOJAX_SEQUENTIAL=val):
            assert is_sequential_mode()
        with _no_xdist_env(RHEOJAX_WARM_POOL=val):
            assert get_parallel_config()["warm_pool"] is True

    @pytest.mark.parametrize("val", ["0", "false", "no", ""])
    def test_boolean_env_falsy_spellings(self, val):
        from rheojax.parallel.config import is_sequential_mode

        with _no_xdist_env(RHEOJAX_SEQUENTIAL=val):
            assert not is_sequential_mode()

    def test_sequential_mode(self):
        from rheojax.parallel.config import is_sequential_mode

        with _no_xdist_env():
            assert not is_sequential_mode()
        with patch.dict(os.environ, {"RHEOJAX_SEQUENTIAL": "1"}):
            assert is_sequential_mode()

    def test_worker_isolation_mode_default(self):
        from rheojax.parallel.config import get_worker_isolation

        assert get_worker_isolation() == "subprocess"

    def test_worker_isolation_env_override(self):
        from rheojax.parallel.config import get_worker_isolation

        with patch.dict(os.environ, {"RHEOJAX_WORKER_ISOLATION": "thread"}):
            assert get_worker_isolation() == "thread"

    def test_get_parallel_config_returns_dict(self):
        from rheojax.parallel.config import get_parallel_config

        cfg = get_parallel_config()
        assert "n_workers" in cfg
        assert "isolation" in cfg
        assert "sequential" in cfg
        assert "warm_pool" in cfg

    def test_configure_overrides(self):
        from rheojax.parallel.config import configure, get_parallel_config

        try:
            configure(n_workers=6, warm_pool=True)
            with _no_xdist_env():
                cfg = get_parallel_config()
                assert cfg["n_workers"] == 6
                assert cfg["warm_pool"] is True
        finally:
            configure()

    def test_max_workers_capped_by_cpu(self):
        import multiprocessing

        from rheojax.parallel.config import get_default_workers

        with _no_xdist_env():
            n = get_default_workers()
            assert n <= multiprocessing.cpu_count()

    def test_sequential_mode_overrides_workers_env(self):
        """RHEOJAX_SEQUENTIAL=1 takes priority over RHEOJAX_PARALLEL_WORKERS."""
        from rheojax.parallel.config import get_default_workers

        with patch.dict(
            os.environ,
            {"RHEOJAX_SEQUENTIAL": "1", "RHEOJAX_PARALLEL_WORKERS": "8"},
        ):
            assert get_default_workers() == 1

    def test_invalid_workers_env_falls_back(self):
        """Non-integer RHEOJAX_PARALLEL_WORKERS falls back to auto-detection."""
        from rheojax.parallel.config import get_default_workers

        with _no_xdist_env(RHEOJAX_PARALLEL_WORKERS="not_a_number"):
            n = get_default_workers()
            assert isinstance(n, int)
            assert n >= 1

    def test_configure_isolation_override(self):
        """configure(isolation=...) overrides get_worker_isolation()."""
        from rheojax.parallel.config import configure, get_worker_isolation

        try:
            configure(isolation="thread")
            assert get_worker_isolation() == "thread"
        finally:
            configure()

    def test_configure_n_workers_zero_clamped(self):
        """n_workers=0 is clamped to 1."""
        from rheojax.parallel.config import configure, get_default_workers

        try:
            configure(n_workers=0)
            with _no_xdist_env():
                assert get_default_workers() == 1
        finally:
            configure()

    def test_warm_pool_env_var(self):
        """RHEOJAX_WARM_POOL=1 enables warm_pool in config."""
        from rheojax.parallel.config import get_parallel_config

        with patch.dict(os.environ, {"RHEOJAX_WARM_POOL": "1"}):
            cfg = get_parallel_config()
            assert cfg["warm_pool"] is True

    def test_configure_isolation_in_parallel_config(self):
        """configure(isolation=...) is reflected in get_parallel_config()."""
        from rheojax.parallel.config import configure, get_parallel_config

        try:
            configure(isolation="thread")
            cfg = get_parallel_config()
            assert cfg["isolation"] == "thread"
        finally:
            configure()

    @pytest.mark.smoke
    def test_config_import(self):
        from rheojax.parallel.config import (  # noqa: F401
            configure,
            get_default_workers,
            get_parallel_config,
            get_worker_isolation,
            is_sequential_mode,
        )


class TestWorkerIsolationEnv:
    """PAR-3: RHEOJAX_WORKER_ISOLATION is normalized and validated."""

    def test_case_and_whitespace_normalized(self):
        from rheojax.parallel.config import get_parallel_config, get_worker_isolation

        with _no_xdist_env(RHEOJAX_WORKER_ISOLATION=" Thread "):
            assert get_worker_isolation() == "thread"  # nosec B101
            assert get_parallel_config()["isolation"] == "thread"  # nosec B101

    def test_invalid_value_warns_and_uses_subprocess(self, caplog):
        import logging

        from rheojax.parallel.config import get_worker_isolation

        with _no_xdist_env(RHEOJAX_WORKER_ISOLATION="threads"):
            with caplog.at_level(logging.WARNING, logger="rheojax.parallel.config"):
                assert get_worker_isolation() == "subprocess"  # nosec B101
        assert "RHEOJAX_WORKER_ISOLATION" in caplog.text  # nosec B101
