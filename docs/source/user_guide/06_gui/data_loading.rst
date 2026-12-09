.. _gui-data-loading:

============
Data Loading
============

Imported data goes into the **Datasets** library on the left of the window and
is available to all three modes.

Supported Formats
=================

The import dialog accepts ``.csv``, ``.txt``, ``.xlsx``, ``.xls``, ``.tri``,
``.dat`` and ``.json``. HDF5 files cannot be imported from the GUI.

Loading Data
============

1. Click **+ Import data…** in the dataset library.
2. Select one or more files.

Data can also be preloaded from the command line::

    rheojax-gui --import data.xlsx --protocol relaxation

Column Mapping
--------------

Columns are detected automatically. If detection fails for a single ``.csv``,
``.txt``, ``.xlsx`` or ``.xls`` file, a column mapper dialog opens where you
choose the x column, the y column, and optionally a second y column
(:math:`G''`, giving complex :math:`G^* = G' + iG''`) and a temperature column.

Selecting Data for a Fit
========================

In Fit mode, step **2 data**, choose the dataset (the **Source** list, or click
it in the library). The step checks the data against the protocol chosen in step
1 and shows any problem. Two conversions are offered when they apply:

- **Convert Hz → rad/s**: :math:`\omega = 2\pi f`
- **Convert σ ↔ η**: :math:`\sigma = \eta\,\dot\gamma`
