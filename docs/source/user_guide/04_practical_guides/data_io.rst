.. _data_io_guide:

Data I/O Guide
==============

.. admonition:: Learning Objectives
   :class: note

   After completing this section, you will be able to:

   1. Load data from multiple instrument formats (TRIOS, Anton Paar, CSV, Excel)
   2. Use auto-detection for unknown file formats
   3. Save results in HDF5 and Excel formats
   4. Handle chunked reading for large files (>1GB)

.. admonition:: Prerequisites
   :class: important

   - Basic Python file I/O
   - :doc:`../02_model_usage/getting_started` — Model fitting workflow

Quick Reference
---------------

**Auto-detection** (recommended):

.. code-block:: python

   from rheojax.io import auto_load

   data = auto_load('experiment.txt')  # Detects format automatically

**Specific readers**:

.. code-block:: python

   from rheojax.io import load_trios, load_csv, load_excel, load_anton_paar

   data = load_trios('stress_relaxation.txt')
   data = load_csv('data.csv', x_col='Time', y_col='Stress')
   data = load_excel('results.xlsx', x_col='Time', y_col='Stress', sheet='SAOS')
   data = load_anton_paar('rheocompass_export.csv')

**Writers**:

.. code-block:: python

   from rheojax.io import save_hdf5, save_excel

   save_hdf5(data, 'results.h5')  # RheoData, full fidelity
   # save_excel takes a results dictionary, not a RheoData
   save_excel({'parameters': {'G0': 1e5, 'eta': 1e5}}, 'report.xlsx')

Supported Formats
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Format
     - Reader Function
     - Notes
   * - TA Instruments TRIOS
     - ``load_trios()``
     - Auto-detects test mode, auto-chunks large files. See :doc:`trios_format`
   * - Anton Paar
     - ``load_anton_paar()``
     - RheoCompass export
   * - CSV
     - ``load_csv()``
     - Specify column names
   * - Excel
     - ``load_excel()``
     - .xlsx, .xls supported
   * - HDF5
     - ``load_hdf5()``
     - RheoJAX native format

Chunked Reading (Large Files)
------------------------------

For TRIOS files > 5 MB, auto-chunking is enabled by default (v0.4.0+):

.. code-block:: python

   from rheojax.io.readers import load_trios
   from rheojax.io.readers.trios import load_trios_chunked

   # Auto-chunking for files > 5 MB (default behavior)
   data = load_trios('large_file.txt')

   # Explicit chunked generator for memory-constrained processing
   for chunk in load_trios_chunked('large_file.txt', chunk_size=10000):
       print(len(chunk.x))

See :doc:`trios_format` for detailed chunked reading documentation.

Summary
-------

RheoJAX supports multiple instrument formats with auto-detection. Use ``auto_load()`` for convenience,
or specific readers for fine control. Save in HDF5 for full fidelity or Excel for sharing.

Further Reading
---------------

- :doc:`trios_format` — Detailed TRIOS file format documentation
- :doc:`data_formats` — Data format requirements for all analyses
- :doc:`/api/io` — I/O API reference
