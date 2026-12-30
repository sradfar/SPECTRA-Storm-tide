"""ADCIRC against NOAA storm-tide event peaks (Figure 1C).

Entry point for :mod:`spectra.events`, which other steps also import.
Run from the repository root: ``python scripts/05_analysis/adcirc_vs_noaa_event_peaks.py``.
"""
import runpy

runpy.run_module("spectra.events", run_name="__main__", alter_sys=True)
