"""Central paths. Everything is relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
SAMPLES = DATA / "samples"
MODELS = ROOT / "models"

GAIA_HRD = PROC / "gaia_hrd.parquet"
MIST_GRID = PROC / "mist_grid.npz"
MASTAR_NPZ = PROC / "mastar.npz"
MASTAR_SAMPLES = PROC / "mastar_samples.json"
STELLAR_MODEL = MODELS / "stellar" / "stellar_models.joblib"
STELLAR_METRICS = MODELS / "stellar" / "metrics.json"
GALAXY_MODEL = MODELS / "galaxy" / "model.pt"
GALAXY_META = MODELS / "galaxy" / "meta.json"
GALAXY_SAMPLES_DIR = SAMPLES / "galaxies"
GALAXY_SAMPLES_JSON = GALAXY_SAMPLES_DIR / "samples.json"

GAIA_ACK = (
    "This work has made use of data from the European Space Agency (ESA) mission Gaia "
    "(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis "
    "Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium)."
)
