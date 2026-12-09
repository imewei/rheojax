.. _practical_guides:

Section 4: Practical Guides (Weeks 13-16)
==========================================

**Workflows, data management, and production-ready analysis**

.. admonition:: Section Overview
   :class: note

   This section teaches production workflows using Pipeline APIs, data format requirements,
   data I/O for multiple instrument formats, publication-quality visualization, and batch processing.

   **Timeline**: Weeks 13-16 (12-16 hours)

   **Prerequisites**: Sections 1-2 (Fundamentals and Model Usage)

Learning Objectives
-------------------

By completing this section, you will be able to:

1. Build fluent analysis pipelines with Pipeline API
2. Use modular API for low-level control
3. Understand data format requirements for all analysis types
4. Load data from TRIOS, Anton Paar, CSV, Excel formats
5. Create publication-quality visualizations
6. Process multiple datasets in batch mode

Section Contents
----------------

.. toctree::
   :maxdepth: 2

   pipeline_api
   modular_api
   model_inventory
   data_formats
   trios_format
   data_io
   visualization
   batch_processing

Section Roadmap
---------------

**Week 13: Pipeline API**

- :doc:`pipeline_api` — Fluent workflows (load → fit → plot → save)

**Week 14: Data Formats & I/O**

- :doc:`data_formats` — Data format requirements for all analyses (reference)
- :doc:`trios_format` — TA Instruments TRIOS file format (detailed)
- :doc:`data_io` — Auto-detect file formats, HDF5 output
- :doc:`modular_api` — Low-level control

**Week 15: Visualization**

- :doc:`visualization` — Publication-ready plots, templates

**Week 16: Batch Processing**

- :doc:`batch_processing` — High-throughput analysis

Quick Examples
--------------

**Pipeline API**:

.. code-block:: python

   from rheojax.pipeline import Pipeline

   (Pipeline()
       .load('data.csv', x_col='time', y_col='stress')
       .fit('maxwell')
       .plot()
       .save('results.hdf5'))

**Batch Processing**:

.. code-block:: python

   from rheojax.pipeline import Pipeline, BatchPipeline

   template = (Pipeline()
       .load('experiments/sample1.csv', x_col='time', y_col='G_t')
       .fit('fractional_zener_ss', test_mode='relaxation'))

   batch = BatchPipeline(template)
   batch.process_directory('experiments/', pattern='*.csv',
                           x_col='time', y_col='G_t')
   batch.export_summary('summary.xlsx')

Next Steps
----------

After completing practical guides, use:

**Section 5: Appendices** (:doc:`../05_appendices/index`)

Quick-reference materials for troubleshooting, experimental design, and glossary.
