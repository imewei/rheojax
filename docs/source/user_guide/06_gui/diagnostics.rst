.. _gui-diagnostics:

===========
Diagnostics
===========

Step **5 visualize** of Fit mode has these tabs.

Fit Overlay
===========

Data and fitted curve. Axis scaling can be Log-Log, Lin-Lin, Log-Lin or Lin-Log.

Residuals
=========

Plot types: Residuals vs Fitted, Q-Q Plot, Histogram, Scale-Location,
Residuals vs X, Autocorrelation. Systematic structure in the residuals means the
model does not describe the data.

Diagnostics (after NUTS)
========================

This tab appears once sampling has finished. It shows:

- the largest R-hat, the smallest effective sample size and the divergence count;
- a table of the median and 95 % equal-tailed credible interval per parameter;
- ArviZ plots: pair, forest, energy, autocorrelation, rank, ESS, trace and
  posterior.

What to look for:

- **Trace / rank**: chains overlap and rank histograms are close to uniform.
- **Pair**: strong correlations indicate poorly separated parameters; look at
  where divergences cluster.
- **Energy**: the marginal and transition energy distributions should be similar.
- **Autocorrelation**: decays quickly to zero.
