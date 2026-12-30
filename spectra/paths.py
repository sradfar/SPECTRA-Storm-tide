"""Filesystem locations used by every SPECTRA script.

Set these environment variables (or edit the defaults) before running anything:

    SPECTRA_WORK_DIR     project working directory           (default: current directory)
    SPECTRA_OUTPUT_DIR   datasets, trained runs and results   (default: $SPECTRA_WORK_DIR/outputs)
    SPECTRA_ADCIRC_DIR   ADCIRC simulations, with sub-folders
                         NCEP_NCARV2/, CMIP6_ETC/ and Tidal/  (default: $SPECTRA_WORK_DIR/adcirc)
    SPECTRA_NOAA_DIR     NOAA CO-OPS hourly water levels      (default: $SPECTRA_WORK_DIR/noaa_obs)
    SPECTRA_MESH_FILE    ADCIRC fort.14 mesh                  (default: $SPECTRA_ADCIRC_DIR/Tidal/2006_2007/fort.14)
    SPECTRA_NATURAL_EARTH_DIR  Natural Earth shapefiles for maps (default: $SPECTRA_WORK_DIR/natural_earth)
"""
import os
from pathlib import Path


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser()


WORK_DIR = _env("SPECTRA_WORK_DIR", Path.cwd())
OUTPUT_DIR = _env("SPECTRA_OUTPUT_DIR", WORK_DIR / "outputs")
ADCIRC_DIR = _env("SPECTRA_ADCIRC_DIR", WORK_DIR / "adcirc")
ADCIRC_NCEP_DIR = ADCIRC_DIR / "NCEP_NCARV2"
ADCIRC_CMIP6_DIR = ADCIRC_DIR / "CMIP6_ETC"
ADCIRC_TIDE_DIR = ADCIRC_DIR / "Tidal"
ADCIRC_SURGE_DIR = WORK_DIR / "adcirc_surge"
NOAA_OBS_DIR = _env("SPECTRA_NOAA_DIR", WORK_DIR / "noaa_obs")
MESH_FILE = _env("SPECTRA_MESH_FILE", ADCIRC_TIDE_DIR / "2006_2007" / "fort.14")
NATURAL_EARTH_DIR = _env("SPECTRA_NATURAL_EARTH_DIR", WORK_DIR / "natural_earth")
