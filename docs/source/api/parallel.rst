Parallel Execution (rheojax.parallel)
=====================================

Process-level parallelism for fitting, Bayesian inference, and file loading.
The environment variables ``RHEOJAX_PARALLEL_WORKERS``,
``RHEOJAX_WORKER_ISOLATION`` and ``RHEOJAX_SEQUENTIAL`` control execution.

Execution
---------

parallel_map
~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.parallel_map

parallel_load
~~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.parallel_load

PersistentProcessPool
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.parallel.PersistentProcessPool
   :members:
   :undoc-members:
   :show-inheritance:

Configuration
-------------

configure
~~~~~~~~~

.. autofunction:: rheojax.parallel.configure

get_parallel_config
~~~~~~~~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.get_parallel_config

get_default_workers
~~~~~~~~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.get_default_workers

get_worker_isolation
~~~~~~~~~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.get_worker_isolation

is_sequential_mode
~~~~~~~~~~~~~~~~~~

.. autofunction:: rheojax.parallel.is_sequential_mode
