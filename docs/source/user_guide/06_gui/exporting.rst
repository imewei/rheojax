.. _gui-exporting:

=========
Exporting
=========

Fit Results
===========

Step **6 export** of Fit mode offers:

- **＋ Save fit → library**: keep the fit as a derived dataset.
- **⤓ Export Bundle...**: choose a directory. The bundle contains

  - ``parameters.csv``
  - ``fitted_curve.csv`` (when the fit has a fitted curve)
  - ``provenance.json``
  - ``posterior_samples.nc`` and ``diagnostics.json`` (after NUTS)

The bundle does not contain figures.

Transform Results
=================

The export step of Transform mode offers **＋ Save output → library** and
**⤓ Export Bundle...**, which writes ``<transform>_output.csv``,
``<transform>_result.json`` and ``provenance.json``.

Figures
=======

- Data plots: **Export Chart...** (PNG or SVG).
- Residual plots: **Export** (PNG, PDF or SVG).

Projects
========

**File > Save** stores the dataset library and analysis state in a ``.rheojax``
project file.
