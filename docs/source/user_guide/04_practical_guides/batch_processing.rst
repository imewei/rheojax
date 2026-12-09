.. _batch_processing:

Batch Processing
================

.. admonition:: Learning Objectives
   :class: note

   After completing this section, you will be able to:

   1. Process multiple datasets programmatically
   2. Use BatchPipeline for high-throughput analysis
   3. Export consolidated results to Excel
   4. Handle errors gracefully in batch mode

.. admonition:: Prerequisites
   :class: important

   - :doc:`pipeline_api` — Pipeline basics
   - :doc:`data_io` — File loading

Basic Batch Workflow
---------------------

.. code-block:: python

   from rheojax.pipeline import Pipeline, BatchPipeline

   # Build the template on one representative file
   template = (Pipeline()
       .load('experiments/sample1.csv', x_col='time', y_col='G_t')
       .fit('fractional_zener_ss', test_mode='relaxation'))

   # Replay the fit on every file in the directory
   batch = BatchPipeline(template)
   batch.process_directory('experiments/', pattern='*.csv',
                           x_col='time', y_col='G_t')

   # Save the summary table (one row per file)
   batch.export_summary('summary.xlsx')

   # Files that failed
   for path, error in batch.get_errors():
       print(f"{path}: {error}")

CLI Batch Processing
---------------------

The ``rheojax batch`` command fits one model across many files matching a
glob pattern, without writing any Python:

.. code-block:: bash

   rheojax batch 'experiments/*.csv' --model maxwell --x-col time --y-col G_t \
       --output-dir results/ --json

.. admonition:: --parallel parallelises loading only
   :class: note

   ``--parallel`` loads the files concurrently (``--workers`` threads, default
   4). Each file is still fitted sequentially, because JAX JIT is not
   thread-safe. For parallel batch fitting, drive multiple ``rheojax fit``
   invocations yourself (e.g. with GNU ``parallel`` or a process pool).

Manual Batch Processing
-----------------------

.. code-block:: python

   import pathlib

   from rheojax.io import auto_load
   from rheojax.models import Maxwell

   data_dir = pathlib.Path('experiments/')
   results = {}

   for file in data_dir.glob('*.txt'):
       try:
           data = auto_load(file)
           model = Maxwell()
           model.fit(data.x, data.y, test_mode=data.test_mode)

           results[file.stem] = {
               'G0': model.parameters.get_value('G0'),
               'eta': model.parameters.get_value('eta')
           }
       except Exception as e:
           print(f"Failed on {file}: {e}")

   # Save results
   import pandas as pd
   df = pd.DataFrame.from_dict(results, orient='index')
   df.to_excel('batch_results.xlsx')

Summary
-------

BatchPipeline automates processing of multiple datasets with consistent workflows.
Use for quality control, high-throughput screening, and comparative studies.

See ``examples/advanced/03-batch_processing.ipynb`` for complete examples.
