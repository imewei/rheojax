Quickstart Guide
================

This guide gets you from a data file to a fitted model in a few steps. Run the
code blocks in order: later blocks use objects created by earlier ones.

Example Data
------------

The blocks below read small synthetic files. This block writes them into the
current working directory (it overwrites files with the same names); use your
own files in practice. The oscillation files carry the headers
``Angular Frequency``, ``Storage Modulus`` and ``Loss Modulus``, which the
reader recognizes automatically. Frequency is angular frequency in rad/s;
convert Hz first. The headers carry no unit suffixes, so the loaded datasets
have no unit tags; the values are rad/s, Pa and s by construction. Pass
``x_units`` and ``y_units`` to a reader to tag them.

.. code-block:: python

   import numpy as np

   def write_oscillation(path, omega, G_star):
       rows = "\n".join(f"{w:.8g},{g.real:.8g},{g.imag:.8g}"
                        for w, g in zip(omega, G_star))
       with open(path, "w") as f:
           f.write("Angular Frequency,Storage Modulus,Loss Modulus\n" + rows)

   def maxwell(omega, G0=1e5, tau=1.0):
       return G0 * 1j * omega * tau / (1 + 1j * omega * tau)

   omega = np.logspace(-2, 2, 40)                          # rad/s
   rng = np.random.default_rng(0)
   G_star = maxwell(omega)
   noisy = (G_star.real * (1 + 0.02 * rng.standard_normal(omega.size))
            + 1j * G_star.imag * (1 + 0.02 * rng.standard_normal(omega.size)))
   write_oscillation("experiment.txt", omega, noisy)       # G0 = 1e5 Pa, tau = 1 s

   # A time series (relaxation modulus) for the FFT example
   t = np.arange(1000) / 100                               # s
   with open("chirp_experiment.txt", "w") as f:
       f.write("Time,Relaxation Modulus\n" + "\n".join(
           f"{x:.8g},{1e5 * np.exp(-x):.8g}" for x in t))

   # Frequency sweeps at three temperatures, shifted by WLF a_T
   # (C1 = 17.44, C2 = 51.6 K, reference 323.15 K)
   for T_K, name in [(313.15, "temp_40C.txt"), (323.15, "temp_50C.txt"),
                     (333.15, "temp_60C.txt")]:
       a_T = 10 ** (-17.44 * (T_K - 323.15) / (51.6 + (T_K - 323.15)))
       write_oscillation(name, omega, maxwell(omega * a_T))

Basic Workflow
--------------

The Pipeline API is the shortest route. Every step returns the pipeline, and
results are read through accessors:

.. code-block:: python

   from rheojax.pipeline import Pipeline

   pipeline = (Pipeline()
       .load("experiment.txt")      # auto-detects the format and columns
       .fit("maxwell")              # NLSQ fit
       .plot(show=False)            # use show=True for an interactive window
       .save("results.hdf5"))

   print(pipeline.get_fitted_parameters())    # {'G0': ..., 'eta': ...}

See :doc:`user_guide/04_practical_guides/pipeline_api` for the full Pipeline API.

Working with Models
-------------------

Direct Model Access
~~~~~~~~~~~~~~~~~~~

For more control, use the Modular API. Maxwell has the parameters ``G0`` (Pa)
and ``eta`` (Pa·s):

.. code-block:: python

   from rheojax.io import auto_load
   from rheojax.models import Maxwell

   # Load data
   data = auto_load("experiment.txt")           # RheoData: x = rad/s, y = complex G*

   # Create and fit the model; the oscillation protocol is stated explicitly
   model = Maxwell()
   model.fit(data.x, data.y, test_mode="oscillation")

   # Get parameters
   params = model.parameters
   print(f"G0 = {params.get_value('G0'):.2e} Pa")
   print(f"eta = {params.get_value('eta'):.2e} Pa·s")

   # Make predictions (the fitted protocol is reused)
   predictions = model.predict(data.x)

Without ``test_mode``, ``fit`` uses a protocol detected from the data only when
the evidence is conclusive (a ``test_mode`` in the metadata, complex ``y``, a
frequency domain, frequency or shear-rate units on ``x``, or a time unit on
``x`` with monotonic ``y``). Otherwise the model's default protocol is used.
Real-valued raw arrays carry no such evidence, so pass ``test_mode`` for them.
See :doc:`user_guide/04_practical_guides/modular_api` for parameters,
bounds and custom fitting.

Available Models
~~~~~~~~~~~~~~~~

Classical models:

* ``Maxwell``: two parameters (``G0``, ``eta``)
* ``Zener``: three parameters (``Ge``, ``Gm``, ``eta``), standard linear solid
* ``SpringPot``: two parameters (``c_alpha``, ``alpha``), fractional element

Fractional models (11 variants available)

Non-Newtonian flow models:

* ``HerschelBulkley``, ``Bingham``, ``PowerLaw``
* ``Carreau``, ``CarreauYasuda``, ``Cross``

List what is registered with ``ModelRegistry.list_models()``. It returns
registry names, and a few classes are registered under two names (for example
``vlb`` and ``vlb_local``), so the number of names exceeds the number of
distinct model classes:

.. code-block:: python

   from rheojax.core.registry import ModelRegistry

   names = ModelRegistry.list_models()
   print(len(names), names[:5])

Working with Transforms
-----------------------

Apply transforms to process raw data. ``FFTAnalysis`` returns the spectrum of
a time series (frequency axis and peak-normalized magnitude by default); it
does not return ``G'`` and ``G''``:

.. code-block:: python

   from rheojax.io import auto_load
   from rheojax.transforms import FFTAnalysis

   # Load time-series data
   series = auto_load("chirp_experiment.txt")

   # Apply FFT analysis
   analysis = FFTAnalysis()
   spectrum = analysis.transform(series)

   print(spectrum.domain, spectrum.y_units)     # frequency magnitude

Mastercurve Generation
~~~~~~~~~~~~~~~~~~~~~~

The ``Mastercurve`` transform takes the sweeps as a list of ``RheoData`` with a
``temperature`` (K) entry in their metadata, and returns the merged curve and a
dictionary with the shift information:

.. code-block:: python

   from rheojax.transforms import Mastercurve

   # Load multi-temperature data (temperatures in kelvin)
   data_list = []
   for celsius, name in [(40, "temp_40C.txt"), (50, "temp_50C.txt"), (60, "temp_60C.txt")]:
       sweep = auto_load(name)
       sweep.metadata["temperature"] = celsius + 273.15
       data_list.append(sweep)

   # Shift to the 50 degC reference; the WLF constants are fitted from the data
   mastercurve = Mastercurve(reference_temp=323.15, auto_shift=True)
   master, shift_info = mastercurve.transform(data_list)
   print(sorted(shift_info))

File I/O
--------

Supported Formats
~~~~~~~~~~~~~~~~~

.. code-block:: python

   import pandas as pd
   from rheojax.io import auto_load, load_csv, load_excel

   # Auto-detect format
   data = auto_load("experiment.txt")

   # Explicit format: name the columns when the headers are not recognized.
   # These two examples use magnitude-only data (one y column), unlike the
   # three-column complex data above.
   pd.DataFrame({"frequency": omega, "modulus": np.abs(noisy)}).to_excel(
       "results.xlsx", sheet_name="Sheet1", index=False)
   with open("data.csv", "w") as f:
       f.write("frequency,modulus\n" + "\n".join(
           f"{w:.8g},{m:.8g}" for w, m in zip(omega, np.abs(noisy))))

   data = load_csv("data.csv", x_col="frequency", y_col="modulus")
   data = load_excel("results.xlsx", x_col="frequency", y_col="modulus", sheet="Sheet1")

TRIOS exports are read with ``load_trios('file.txt')`` (or ``auto_load``) and
Anton Paar files with ``load_anton_paar``.

Saving Results
~~~~~~~~~~~~~~

.. code-block:: python

   from rheojax.io import save_hdf5, load_hdf5, save_excel

   # Save data (RheoData) to HDF5 and read it back
   data = auto_load("experiment.txt")
   save_hdf5(data, "output.h5")
   restored = load_hdf5("output.h5")

   # Save fit results to an Excel report
   save_excel({"parameters": pipeline.get_fitted_parameters()}, "report.xlsx")

   # Or let the pipeline export everything
   pipeline.export("analysis.xlsx")

Next Steps
----------

* Read the :doc:`user_guide/index` for detailed documentation
* Explore :doc:`api_reference` for complete API documentation
* See example notebooks for advanced usage
