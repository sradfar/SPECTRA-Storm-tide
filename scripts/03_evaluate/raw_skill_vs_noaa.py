"""Raw skill of SPECTRA and ADCIRC against NOAA gauge observations.

Entry point for :mod:`spectra.observations`, which other steps also import.
Run from the repository root: ``python scripts/03_evaluate/raw_skill_vs_noaa.py``.
"""
import runpy

runpy.run_module("spectra.observations", run_name="__main__", alter_sys=True)
