"""Train SPECTRA for every GCM and split (historical and future configurations).

Entry point for :mod:`spectra.train_gcm`, which other steps also import.
Run from the repository root: ``python scripts/02_train/train_gcm.py``.
"""
import runpy

runpy.run_module("spectra.train_gcm", run_name="__main__", alter_sys=True)
