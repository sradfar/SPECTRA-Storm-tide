"""Output-level observation-informed mapping of the SPECTRA ensemble.

Entry point for :mod:`spectra.correction.output_mapping`, which other steps also import.
Run from the repository root: ``python scripts/04_observational_correction/03_output_level_mapping.py``.
"""
import runpy

runpy.run_module("spectra.correction.output_mapping", run_name="__main__", alter_sys=True)
