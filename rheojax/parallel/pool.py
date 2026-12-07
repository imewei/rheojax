"""Persistent process pool for JAX-safe parallel execution.

Long-lived subprocesses with pre-loaded JAX and model registry.
Tasks arrive via mp.Queue, results return via mp.Queue.
Uses 'spawn' context for macOS/Linux safety.
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing as mp
import os
import pickle  # noqa: S403  # nosec B403
import threading
import traceback
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from rheojax.parallel.config import (
    _THREAD_ENV_VARS,
    cap_thread_env_vars,
    get_default_workers,
    get_gpu_count,
)

logger = logging.getLogger(__name__)

# Unique sentinel for shutdown — string constant survives pickling across spawn
_SHUTDOWN_SENTINEL = "RHEOJAX_POOL_SHUTDOWN_v1"

# Track all live pool instances for atexit cleanup
_live_pools: weakref.WeakSet = weakref.WeakSet()
_atexit_registered = False

# Serializes the temporary parent-side os.environ edits made around p.start().
_spawn_env_lock = threading.Lock()
_WORKER_ENV_VARS = (*_THREAD_ENV_VARS, "XLA_FLAGS", "CUDA_VISIBLE_DEVICES")


def _atexit_kill_pools() -> None:
    """Kill all remaining pool worker processes at interpreter exit."""
    for pool in list(_live_pools):
        try:
            pool._force_kill_workers()
        except Exception as e:
            logger.debug("Failed to kill pool workers at exit: %s", e)


def _warmup_jax(_unused=None):
    """Pre-import JAX and register models in a worker process.

    This triggers JIT compilation of common kernels so subsequent
    tasks start faster.
    """
    from rheojax.core.jax_config import safe_import_jax

    safe_import_jax()
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    return True


def _pin_worker_gpu(worker_id: int, gpu_count: int) -> None:
    """Pin this worker subprocess to a single GPU device.

    Without this, every worker independently XLA-preallocates a large
    fraction of every GPU device it can see, so on a multi-GPU host with
    n_workers > 1 the second worker to initialize is likely to hit a CUDA
    OOM -- and the extra GPUs are never actually used for parallelism,
    defeating the GPU-aware worker count in get_default_workers().

    If CUDA_VISIBLE_DEVICES is already set (e.g. by a SLURM/Kubernetes GPU
    allocation on the *parent* process, which every spawned worker inherits
    unchanged), partition that inherited list across workers by index
    instead of leaving it untouched -- otherwise every worker would still
    see and preallocate on the whole allocation, silently defeating pinning
    on exactly the managed-cluster hosts this exists to protect. Must run
    before any JAX/BLAS import, so it is applied in the parent around
    process start (see PersistentProcessPool._spawn_worker): the spawn child
    imports rheojax (which initializes numpy/JAX) before _worker_loop runs.
    """
    preset = os.environ.get("CUDA_VISIBLE_DEVICES")
    if preset is not None:
        devices = [d.strip() for d in preset.split(",") if d.strip()]
        if len(devices) <= 1:
            return  # Already a single device (or unparseable) -- nothing to partition.
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[worker_id % len(devices)]
        return
    if gpu_count <= 1:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(worker_id % gpu_count)


def _worker_loop(
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    worker_id: int,
    shutdown_sentinel: object,
) -> None:
    """Worker main loop — runs in a subprocess.

    Receives (task_id, payload) from task_queue, where payload is the
    pre-pickled bytes of (fn, args, kwargs) -- submit() already pickled it
    once for its picklability precheck, so the wire format carries those
    bytes directly instead of the raw tuple. mp.Queue.put() still pickles
    whatever we hand it, but pickling a `bytes` object is cheap (near a
    memcpy), so this avoids serializing (fn, args, kwargs) a second time.
    Sends (task_id, "ok", result) or (task_id, "error", error_str) to result_queue.
    Exits when it receives the shutdown sentinel.
    """
    # Thread caps and GPU pinning are inherited from the parent's spawn-time
    # environment; setting them here would be after numpy/JAX initialized.
    while True:
        try:
            task = task_queue.get()
        except (EOFError, OSError):
            break

        if task == shutdown_sentinel:
            break

        task_id, payload = task
        # Payload originates from this same process's PersistentProcessPool
        # (pool.py:submit()'s picklability precheck), never from an
        # external/untrusted source, so pickle.loads() here is safe.
        try:
            # Inside the try so a bad payload fails only this task instead of
            # killing the worker and every pending future.
            fn, args, kwargs = pickle.loads(payload)  # noqa: S301  # nosec B301  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
            result = fn(*args, **kwargs)
            try:
                # PARALLEL-001: mp.Queue.put() pickles in a feeder thread, so a
                # non-picklable result (open handle, lock, lambda, ...) would be
                # dropped silently there and the PoolFuture would hang.  Pickle
                # here, inside the try, and ship the bytes (loaded in
                # _collect_results).
                # Only this pool's own parent process receives these bytes.
                # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
                result_bytes = pickle.dumps(result)
            except Exception as put_exc:
                tb = traceback.format_exc()
                tb_truncated = tb[:4096] if len(tb) > 4096 else tb
                result_queue.put(
                    (
                        task_id,
                        "error",
                        f"Result serialization failed: {put_exc}\n{tb_truncated}",
                    )
                )
            else:
                result_queue.put((task_id, "ok", result_bytes))
        except Exception as exc:
            tb = traceback.format_exc()
            # Truncate traceback to prevent unbounded payload size
            tb_truncated = tb[:4096] if len(tb) > 4096 else tb
            result_queue.put((task_id, "error", f"{exc}\n{tb_truncated}"))


def _collect_results(pool_ref: weakref.ref) -> None:
    """Background thread that routes worker results to their PoolFutures.

    Takes a weakref to the pool and re-dereferences it on every iteration
    -- rather than closing over `self` or holding one local `pool`
    variable for the whole loop -- so this thread never holds a strong
    reference to the pool while blocked in queue.get(). A held strong ref
    for the loop's duration would reproduce the same problem this weakref
    indirection exists to avoid: the pool becomes unreachable to GC (and
    __del__ becomes unreachable) for as long as the thread is alive.

    SYS-03: Poll interval raised to 1.0s (was 0.1s) to reduce CPU burn
    from busy-waiting.  JAX tasks are long-running (seconds to minutes),
    so 1 Hz polling adds negligible latency while cutting thread wake-ups
    by 10x.  shutdown() joins this thread with a 1.0s budget, which is
    already accounted for in the existing join timeout.

    Also runs pool._check_worker_health() once per iteration: this is the
    only thread that owns result routing, so it doubles as the crash
    detector -- a dead worker's in-flight task will never produce a
    result, and this loop is what would otherwise wait on it forever.
    """
    import queue as _queue

    while True:
        pool = pool_ref()
        if pool is None or pool._shutdown:
            return
        try:
            pool._check_worker_health()
        except Exception:
            # A failed respawn (e.g. OSError from resource exhaustion,
            # plausible right after an OOM-killed worker) must not kill
            # this thread -- it is the sole consumer of result_queue, so
            # losing it would silently stop ALL result delivery for the
            # pool's remaining lifetime, not just future health checks.
            logger.exception("Worker health check failed; will retry")
        result_queue = pool._result_queue
        del pool  # Drop the strong ref before blocking on queue.get().

        try:
            msg = result_queue.get(timeout=1.0)
        except (_queue.Empty, EOFError, OSError):
            # Empty: normal timeout, no results pending
            # EOFError/OSError: queue closed during shutdown
            continue

        task_id, status, payload = msg

        pool = pool_ref()
        if pool is None:
            return
        with pool._lock:
            future = pool._futures.pop(task_id, None)
        del pool

        if future is None:
            logger.warning("Result for unknown task_id=%d", task_id)
            continue

        if status == "ok":
            try:
                # Bytes produced by this pool's own workers, never external.
                future._set_result(pickle.loads(payload))  # noqa: S301  # nosec B301  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
            except Exception as exc:
                future._set_error(f"Result deserialization failed: {exc}")
        else:
            future._set_error(payload)


class PoolFuture:
    """Future-like object for pool task results."""

    def __init__(self, task_id: int) -> None:
        self._task_id = task_id
        self._event = threading.Event()
        self._result: Any = None
        self._error: str | None = None

    @property
    def task_id(self) -> int:
        return self._task_id

    def _set_result(self, result: Any) -> None:
        self._result = result
        self._event.set()

    def _set_error(self, error: str) -> None:
        self._error = error
        self._event.set()

    def result(self, timeout: float | None = None) -> Any:
        """Block until result is available, then return it."""
        if not self._event.wait(timeout=timeout):
            # PARALLEL-003: timeout=None means indefinite wait, so this branch
            # is only reachable when a finite timeout is supplied.
            timeout_str = f"{timeout}s" if timeout is not None else "indefinite"
            raise TimeoutError(
                f"Task {self._task_id} did not complete within {timeout_str}"
            )
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._result

    def done(self) -> bool:
        return self._event.is_set()


class PersistentProcessPool:
    """Process pool with long-lived workers for JAX-safe parallel execution.

    Each worker runs in its own subprocess with independent JIT cache.
    Workers stay alive between tasks to avoid cold start overhead.
    """

    def __init__(
        self,
        n_workers: int | None = None,
        warm_pool: bool = False,
    ) -> None:
        # Non-positive counts would spawn zero workers and hang forever.
        self._n_workers = (
            n_workers
            if n_workers is not None and n_workers > 0
            else get_default_workers()
        )
        self._ctx = mp.get_context("spawn")
        # String sentinel survives pickling across spawn boundaries
        self._shutdown_sentinel = _SHUTDOWN_SENTINEL
        self._task_queue: mp.Queue = self._ctx.Queue()
        self._result_queue: mp.Queue = self._ctx.Queue()
        self._workers: list[mp.process.BaseProcess] = []
        self._futures: dict[int, PoolFuture] = {}
        self._task_counter = 0
        self._lock = threading.Lock()
        self._shutdown = False
        self._result_thread: threading.Thread | None = None
        # get_gpu_count() is queried once here (parent process) and threaded
        # through to each worker for CUDA_VISIBLE_DEVICES pinning -- workers
        # can't cheaply query it themselves without an unpinned JAX import.
        # Skipped entirely for n_workers<=1 (pinning is a no-op there
        # anyway, since there's nothing to partition across): calling it
        # unconditionally would force JAX/CUDA backend init -- and, under
        # JAX's default preallocation, an unpinned chunk of every visible
        # GPU's memory -- in the parent process on every construction,
        # working against the very fix this exists to deliver, and
        # breaking this module's declared lazy-import design.
        self._gpu_count = get_gpu_count() if self._n_workers > 1 else 0
        if (
            n_workers is not None
            and self._gpu_count > 0
            and self._n_workers > self._gpu_count
        ):
            # get_default_workers() caps at gpu_count for exactly this
            # reason; an explicit n_workers= bypasses that cap, so multiple
            # workers will share (and each independently preallocate on)
            # the same GPU. Respect the caller's explicit override -- just
            # surface the risk instead of silently OOM-ing later.
            logger.warning(
                "PersistentProcessPool(n_workers=%d) exceeds the %d visible "
                "GPU(s); multiple workers will share at least one device "
                "and may hit a CUDA OOM under XLA's default preallocation.",
                self._n_workers,
                self._gpu_count,
            )

        # Spawn workers
        for i in range(self._n_workers):
            self._workers.append(self._spawn_worker(i))

        # Start result collector thread. Pass a weakref, not a bound method:
        # threading.Thread(target=self._collect_results) would make the
        # Thread object (held alive by threading's internal registry for as
        # long as the OS thread runs) hold a strong reference back to this
        # pool via the bound method's __self__, which makes __del__
        # unreachable for the entire time the thread is alive -- exactly
        # the case its safety-net cleanup exists to handle.
        self._result_thread = threading.Thread(
            target=_collect_results, args=(weakref.ref(self),), daemon=True
        )
        self._result_thread.start()

        # Register for atexit cleanup so orphaned workers get killed
        global _atexit_registered
        _live_pools.add(self)
        if not _atexit_registered:
            atexit.register(_atexit_kill_pools)
            _atexit_registered = True

        logger.debug("PersistentProcessPool started with %d workers", self._n_workers)

        # Optionally warm up workers with JAX + model registry imports
        if warm_pool:
            warmup_futures = []
            for _ in range(self._n_workers):
                warmup_futures.append(self.submit(_warmup_jax))
            for f in warmup_futures:
                try:
                    f.result(timeout=120)
                except Exception as e:
                    logger.warning("Worker warmup failed: %s", e)
            logger.debug("Worker warmup completed")

    @property
    def n_workers(self) -> int:
        return self._n_workers

    def is_alive(self) -> bool:
        """Check if any worker processes are still running."""
        return any(p.is_alive() for p in self._workers)

    def _spawn_worker(self, worker_id: int) -> mp.process.BaseProcess:
        """Start (or restart) the worker process for a given slot index."""
        p = self._ctx.Process(
            target=_worker_loop,
            args=(
                self._task_queue,
                self._result_queue,
                worker_id,
                self._shutdown_sentinel,
            ),
            daemon=True,
        )
        # The spawn child copies os.environ at start and initializes
        # numpy/JAX while importing rheojax, before _worker_loop runs, so the
        # per-worker env must be in place in the parent for p.start().
        with _spawn_env_lock:
            saved = {k: os.environ.get(k) for k in _WORKER_ENV_VARS}
            try:
                _pin_worker_gpu(worker_id, self._gpu_count)
                cap_thread_env_vars(self._n_workers)
                p.start()
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return p

    def _check_worker_health(self) -> None:
        """Detect crashed workers, poison pending futures, and respawn.

        Workers pull tasks from a single shared queue, so a crashed worker
        cannot be mapped back to the specific task it was running --
        poisoning every currently pending future (rather than leaving them
        to hang indefinitely under the default timeout=None) is the safest
        recoverable behavior without adding a per-task acknowledgement
        protocol. Replacement workers are spawned so the pool stays at
        capacity for subsequent submissions.

        _collect_results is this method's only caller, and it is a single
        background thread, so this method can never re-enter itself --
        that (not the lock below) is what guarantees a dead process object
        is never re-detected across two health-check cycles.
        """
        with self._lock:
            if self._shutdown:
                return
            dead = [i for i, p in enumerate(self._workers) if not p.is_alive()]
            if not dead:
                return

            for i in dead:
                p = self._workers[i]
                logger.error(
                    "Worker %d (pid=%s) died unexpectedly (exitcode=%s); "
                    "respawning and failing pending tasks",
                    i,
                    p.pid,
                    p.exitcode,
                )

            # Pop (not just poison) every pending future: the shared queue
            # can't tell us which one the dead worker was running, so the
            # blast radius can't be narrowed -- but leaving a poisoned
            # future in self._futures would let a late "ok" result from a
            # surviving worker call _set_result() on top of an already-set
            # _error, which result() checks first (PoolFuture.result()),
            # permanently masking a real success behind a stale crash
            # message. Popping means a late result instead falls into
            # _collect_results's existing "unknown task_id" warning path
            # -- discarded, but observable, never silently corrupted.
            for task_id, future in list(self._futures.items()):
                if not future.done():
                    future._set_error(
                        "A worker process crashed; this task's outcome is "
                        "unknown (shared task queue cannot attribute it to "
                        "the dead worker). Resubmit the task if needed."
                    )
                    del self._futures[task_id]

        # Spawn replacements outside the lock: Process.start() under the
        # spawn context re-imports this interpreter (JAX-heavy workers can
        # take hundreds of ms to seconds), and submit() needs this same
        # lock -- holding it across start() would stall every concurrent
        # submit() for the full respawn duration.
        replacements = {i: self._spawn_worker(i) for i in dead}

        with self._lock:
            if self._shutdown:
                # shutdown() ran while we were spawning outside the lock --
                # it already terminated the dead entries it saw; kill these
                # orphaned replacements rather than installing workers a
                # concurrent shutdown never had a chance to tear down.
                # mypy narrows self._shutdown as still-False from the check
                # above and flags this branch unreachable; it can't model
                # that another thread's shutdown() mutates it in between.
                for p in replacements.values():  # type: ignore[unreachable]
                    try:
                        p.kill()
                    except (OSError, ValueError):
                        pass
                return
            for i, p in replacements.items():
                self._workers[i] = p

    def submit(
        self,
        fn: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> PoolFuture:
        """Submit a task to the pool.

        The function must be module-level (picklable on spawn context).
        Returns a PoolFuture that can be awaited for the result.
        """
        # PARALLEL-005: mp.Queue.put() enqueues locally and returns immediately;
        # the actual pickling happens later in the queue's internal feeder
        # thread, where a pickling failure is only printed to stderr and the
        # task is silently dropped -- the caller would then block until
        # future.result(timeout=...) raises an opaque TimeoutError. Fail fast
        # here instead, before the task ever reaches the queue. We keep the
        # resulting bytes and put those on the queue (see _worker_loop)
        # rather than the raw tuple, so this precheck doesn't pickle
        # (fn, args, kwargs) a second time on top of what put() would do.
        try:
            # Pickling our own (fn, args, kwargs) tuple to send to a worker
            # spawned by this same PersistentProcessPool -- never untrusted
            # external data, so pickle.dumps() here is safe.
            payload = pickle.dumps((fn, args, kwargs))  # noqa: S301  # nosec B301  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
        except Exception as exc:
            raise TypeError(
                f"Task is not picklable (must be a module-level function with "
                f"picklable args/kwargs, not a lambda or closure): {exc}"
            ) from exc

        with self._lock:
            if self._shutdown:
                raise RuntimeError("Cannot submit to a pool that has been shut down")

            task_id = self._task_counter
            self._task_counter += 1
            future = PoolFuture(task_id)
            self._futures[task_id] = future
            # PARALLEL-004: put() while still holding the lock makes the
            # shutdown check and the enqueue atomic, closing a TOCTOU window
            # where a concurrent shutdown() could close the queue between the
            # check and the put(). self._task_queue has no maxsize (unbounded
            # mp.Queue), so put() does not block here.
            self._task_queue.put((task_id, payload))

        return future

    def map(
        self,
        fn: Callable,
        items: Iterable,
        timeout: float | None = None,
    ) -> Iterator:
        """Submit multiple tasks and yield results in order.

        Note: if a worker process crashes outright (segfault, OOM-kill)
        while any task from this batch is still pending, every pending
        item's result raises an error -- not just the one the crashed
        worker was running. A shared task queue can't attribute a crash to
        a specific task, so the pool can't narrow which items were
        actually affected; see _check_worker_health().
        """
        futures = [self.submit(fn, item) for item in items]
        for f in futures:
            yield f.result(timeout=timeout)

    def shutdown(self, timeout: float = 10) -> None:
        """Shutdown all workers gracefully."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True

        # Send shutdown sentinels
        for _ in self._workers:
            try:
                self._task_queue.put(self._shutdown_sentinel)
            except (OSError, ValueError):
                pass

        # Join workers
        for p in self._workers:
            p.join(timeout=timeout)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)

        # PARALLEL-002: Wait for the result-collector thread to exit before
        # draining the queue.  _collect_results checks self._shutdown (set
        # above) and exits after at most one queue.get() timeout (1.0 s,
        # raised from 0.1 s by SYS-03).  Use 2.0 s join budget to give the
        # thread a full polling cycle plus margin to exit cleanly.
        # Joining ensures we do not concurrently drain the queue from two
        # threads, and that the thread is no longer accessing the queue when
        # we call q.close() below.
        if self._result_thread is not None and self._result_thread.is_alive():
            self._result_thread.join(timeout=2.0)

        # Drain remaining results from queue before closing
        import queue as _queue

        while True:
            try:
                msg = self._result_queue.get_nowait()
                task_id, status, payload = msg
                future = self._futures.get(task_id)
                if future is not None:
                    if status == "ok":
                        try:
                            # Bytes produced by this pool's own workers (mirrors _collect_results).
                            future._set_result(pickle.loads(payload))  # noqa: S301  # nosec B301  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
                        except Exception as exc:
                            future._set_error(f"Result deserialization failed: {exc}")
                    else:
                        future._set_error(payload)
            except (_queue.Empty, EOFError, OSError):
                break

        # Poison any remaining pending futures so callers don't deadlock
        with self._lock:
            for future in self._futures.values():
                if not future.done():
                    future._set_error("Pool was shut down before task completed")
            self._futures.clear()

        # Clean up queues
        for q in (self._task_queue, self._result_queue):
            try:
                q.close()
                q.join_thread()
            except (OSError, ValueError):
                # OSError: queue pipe already closed
                # ValueError: queue already closed
                pass

        logger.debug("PersistentProcessPool shut down")

    def __del__(self) -> None:
        """Safety net: kill worker processes if pool is garbage-collected without shutdown."""
        if not self._shutdown:
            # Stop the collector thread's poll loop too -- without this it
            # keeps calling self._result_queue.get(timeout=1.0) forever,
            # leaking a live thread for the remainder of the process for
            # every pool that is GC'd instead of explicitly shut down.
            self._shutdown = True
            self._force_kill_workers()

    def _force_kill_workers(self) -> None:
        """Force-kill all worker processes without waiting."""
        for p in self._workers:
            try:
                if p.is_alive():
                    p.kill()
            except (OSError, ValueError):
                pass

    def __enter__(self) -> PersistentProcessPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
