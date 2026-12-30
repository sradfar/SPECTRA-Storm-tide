"""Frozen-context features and observation-informed ridge correction.

Entry point for :mod:`spectra.correction.frozen_context`, which other steps also import.
Run from the repository root: ``python scripts/04_observational_correction/05_frozen_context_features.py``.
"""
import runpy

runpy.run_module("spectra.correction.frozen_context", run_name="__main__", alter_sys=True)
