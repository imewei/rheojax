I/O Module (rheojax.io)
=======================

The I/O module provides readers and writers for various rheometer data formats.

Readers
-------

.. automodule:: rheojax.io.readers
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: TRIOSFile, TRIOSTable, IntervalBlock

Auto-Detection
~~~~~~~~~~~~~~

.. autofunction:: rheojax.io.readers.auto_load
   :noindex:

   Automatically detect and read file format based on extension and content.

   **Supported formats:**

   - TA Instruments TRIOS (.txt)
   - Generic CSV (.csv)
   - Microsoft Excel (.xlsx, .xls)
   - Anton Paar (.txt, .xls)

TRIOS Reader
~~~~~~~~~~~~

.. automodule:: rheojax.io.readers.trios
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: TRIOSFile, TRIOSTable, DataSegment, ColumnMapping, TRIOSExperiment, TRIOS_COLUMN_MAPPINGS, TRIOS_UNIT_CONVERSIONS, STEP_COLUMN_CANDIDATES, construct_complex_modulus, convert_unit, detect_step_column, detect_test_type, map_columns_to_canonical, segment_to_rheodata, select_xy_columns, split_by_step, convert_units

.. autofunction:: rheojax.io.readers.trios.load_trios
   :noindex:

CSV Reader
~~~~~~~~~~

.. automodule:: rheojax.io.readers.csv_reader
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. autofunction:: rheojax.io.readers.csv_reader.load_csv
   :noindex:

Excel Reader
~~~~~~~~~~~~

.. automodule:: rheojax.io.readers.excel_reader
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. autofunction:: rheojax.io.readers.excel_reader.load_excel
   :noindex:

Anton Paar Reader
~~~~~~~~~~~~~~~~~

.. automodule:: rheojax.io.readers.anton_paar
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: IntervalBlock

.. autofunction:: rheojax.io.readers.anton_paar.load_anton_paar
   :noindex:

Writers
-------

.. automodule:: rheojax.io.writers
   :members:
   :undoc-members:
   :show-inheritance:

HDF5 Writer
~~~~~~~~~~~

.. automodule:: rheojax.io.writers.hdf5_writer
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: rheojax.io.writers.hdf5_writer.save_hdf5
   :noindex:

   Write RheoData to HDF5 file with full metadata preservation.

   **HDF5 Structure:**

   .. code-block:: text

       file.h5
       |-- x (dataset)              # Independent variable; attr: units
       |-- y (dataset)              # Dependent variable; attr: units
       |-- metadata/ (group)        # RheoData.metadata
       |-- domain (root attr)
       \-- rheojax_version (root attr)

Excel Writer
~~~~~~~~~~~~

.. automodule:: rheojax.io.writers.excel_writer
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: rheojax.io.writers.excel_writer.save_excel
   :noindex:

   Write a results dictionary or a RheoData object to an Excel file.

   **Excel Structure** (``Data`` sheet written for a RheoData object):

   - Column A: x values
   - Column B: y values (real part if complex)
   - Column C: y values (imaginary part, only if complex)

SPP Export
----------

export_spp_txt
~~~~~~~~~~~~~~

.. autofunction:: rheojax.io.spp_export.export_spp_txt

export_spp_hdf5
~~~~~~~~~~~~~~~

.. autofunction:: rheojax.io.spp_export.export_spp_hdf5

export_spp_csv
~~~~~~~~~~~~~~

.. autofunction:: rheojax.io.spp_export.export_spp_csv

to_matlab_dict
~~~~~~~~~~~~~~

.. autofunction:: rheojax.io.spp_export.to_matlab_dict

Analysis Export
---------------

AnalysisExporter
~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.io.analysis_exporter.AnalysisExporter
   :members:
   :undoc-members:
   :show-inheritance:

NumpyJSONEncoder
~~~~~~~~~~~~~~~~

.. autoclass:: rheojax.io.json_encoder.NumpyJSONEncoder
   :members:
   :undoc-members:
   :show-inheritance:

Exceptions and Warnings
-----------------------

RheoJaxFormatError
~~~~~~~~~~~~~~~~~~

.. autoexception:: rheojax.io._exceptions.RheoJaxFormatError
   :members:
   :undoc-members:
   :show-inheritance:

RheoJaxValidationWarning
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoexception:: rheojax.io._exceptions.RheoJaxValidationWarning
   :members:
   :undoc-members:
   :show-inheritance:

Examples
--------

Reading Data
~~~~~~~~~~~~

Auto-Detection
^^^^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.readers import auto_load

    # Automatically detect format
    data = auto_load("experiment.txt")
    data = auto_load("data.csv")
    data = auto_load("results.xlsx")

TRIOS Files
^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.readers import load_trios

    # Read TRIOS file
    data = load_trios("stress_relaxation.txt")

    # Override the automatically chosen y column
    data = load_trios("custom.txt", y_col="Stress")

CSV Files
^^^^^^^^^

.. code-block:: python

    from rheojax.io.readers import load_csv

    # x_col is required; give y_col (or y_cols=[G', G''])
    data = load_csv("data.csv", x_col="Time (s)", y_col="Stress (Pa)")

    # Specify columns by index, skipping a preamble
    data = load_csv("results.csv", x_col=0, y_col=2, skiprows=5)

Excel Files
^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.readers import load_excel

    # Read first sheet
    data = load_excel("results.xlsx", x_col="Time", y_col="Stress")

    # Specify sheet
    data = load_excel(
        "experiment.xlsx",
        x_col="Frequency",
        y_cols=["G'", "G''"],  # loaded as complex G' + iG''
        sheet="Frequency Sweep"
    )

Anton Paar Files
^^^^^^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.readers import load_anton_paar

    # Read Anton Paar file
    data = load_anton_paar("oscillation.txt")

Writing Data
~~~~~~~~~~~~

HDF5 Format
^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.writers import save_hdf5

    # Write to HDF5
    save_hdf5(data, "results.h5")

    # One dataset per file (an existing file is overwritten);
    # gzip compression is on by default
    save_hdf5(data, "analysis.h5", compression_level=9)

Reading HDF5 Back
^^^^^^^^^^^^^^^^^

.. code-block:: python

    from rheojax.io import load_hdf5

    data = load_hdf5("results.h5")

Excel Format
^^^^^^^^^^^^

.. code-block:: python

    from rheojax.io.writers import save_excel

    # Write the data to a "Data" sheet (an existing file is overwritten)
    save_excel(data, "results.xlsx")

    # Or write a results dictionary, one sheet per key
    save_excel(
        {
            "parameters": {"G0": 1.0e5, "eta": 1.0e3},
            "fit_quality": {"R2": 0.999},
            "data": {"x": data.x, "y": data.y},
        },
        "analysis.xlsx",
    )

Batch Processing
~~~~~~~~~~~~~~~~

Convert Multiple Files
^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from pathlib import Path
    from rheojax.io.readers import auto_load
    from rheojax.io.writers import save_hdf5

    # Convert all TXT to HDF5
    data_dir = Path("raw_data/")
    output_dir = Path("processed/")
    output_dir.mkdir(exist_ok=True)

    for txt_file in data_dir.glob("*.txt"):
        data = auto_load(txt_file)
        output_file = output_dir / f"{txt_file.stem}.h5"
        save_hdf5(data, output_file)
        print(f"Converted: {txt_file.name}")

Common Parameters
-----------------

Reader Parameters
~~~~~~~~~~~~~~~~~

:func:`~rheojax.io.readers.csv_reader.load_csv` and
:func:`~rheojax.io.readers.excel_reader.load_excel` take these parameters. The
TRIOS and Anton Paar readers detect columns and units from the file; see their
signatures above.

:param filepath: Path to input file
:type filepath: str | Path
:param x_col: Column for x data (name or index, required)
:type x_col: str | int
:param y_col: Column for y data (name or index)
:type y_col: str | int | None
:param y_cols: Two columns ``[G', G'']`` combined into complex data (instead of ``y_col``)
:type y_cols: list[str | int] | None
:param x_units: Override x-axis units
:type x_units: str | None
:param y_units: Override y-axis units
:type y_units: str | None
:param domain: Override domain ("time" or "frequency")
:type domain: str | None
:param metadata: Additional metadata dictionary
:type metadata: dict | None

Extra keyword arguments (e.g. ``skiprows``) are forwarded to
``pandas.read_csv`` / ``pandas.read_excel``. ``load_excel`` selects the sheet
with ``sheet``.

Writer Parameters
~~~~~~~~~~~~~~~~~

**HDF5 Writer:**

:param data: RheoData object to write
:type data: RheoData
:param filepath: Output file path
:type filepath: str | Path
:param compression: Use gzip compression (default True)
:type compression: bool
:param compression_level: gzip level 0-9 (default 4)
:type compression_level: int

**Excel Writer:**

:param results: Results dictionary (keys ``parameters``, ``fit_quality``, ``data``,
    ``predictions``, ``residuals``, ``plots``) or a RheoData object
:type results: dict | RheoData
:param filepath: Output file path (.xlsx)
:type filepath: str | Path
:param include_plots: Embed the figures given under ``plots`` (default False)
:type include_plots: bool

File Format Notes
-----------------

TRIOS Format
~~~~~~~~~~~~

TA Instruments TRIOS export format characteristics:

- Plain text with extensive headers
- Metadata in header section
- Tab or space-separated columns
- May contain multiple datasets in one file
- Units typically in column headers

**Example:**

.. code-block:: text

    TA Instruments - TRIOS
    Version 5.1.1
    Test: Stress Relaxation

    time (s)    stress (Pa)    strain
    0.1         1000.5         0.01
    0.5         850.2          0.01

CSV Format
~~~~~~~~~~

Generic comma-separated or tab-separated format:

- Flexible delimiter (auto-detected)
- First row usually contains headers
- Units may be in headers: "Time (s)", "Stress (Pa)"
- No metadata preservation (use HDF5 for that)

**Example:**

.. code-block:: text

    Time (s),Stress (Pa),Strain
    0.1,1000.5,0.01
    0.5,850.2,0.01

Excel Format
~~~~~~~~~~~~

Microsoft Excel (.xlsx, .xls):

- Multiple sheets supported
- First row typically contains headers
- Can include metadata in separate sheets
- Good for sharing with collaborators

HDF5 Format
~~~~~~~~~~~

Hierarchical Data Format 5:

- Binary format (compact, fast)
- Preserves all metadata
- Supports complex data structures
- Cross-platform compatibility
- Industry standard for scientific data
- **Recommended** for long-term storage

Anton Paar Format
~~~~~~~~~~~~~~~~~

Anton Paar rheometer export format:

- Text or Excel format
- Manufacturer-specific headers
- Comprehensive metadata
- Multiple test types supported

Error Handling
--------------

All readers raise appropriate exceptions:

.. code-block:: python

    from rheojax.io.readers import auto_load

    try:
        data = auto_load("experiment.txt")
    except FileNotFoundError:
        print("File not found")
    except ValueError as e:
        print(f"Invalid data: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

See Also
--------

- :doc:`../user_guide/04_practical_guides/data_io` - Comprehensive I/O guide
- :doc:`core` - RheoData structure
- :doc:`../user_guide/02_model_usage/getting_started` - Quick start examples
