# AstroVerse

Interactive astrophysics platform: Gaia HR diagram, MIST evolution simulator, MaStar stellar classifier, Galaxy Zoo galaxy classifier.
Python 3.12/3.13 backend (FastAPI), Vite + React + TypeScript + Tailwind frontend. Global installs, no virtualenv needed.

## 0. One-time setup (VS Code terminal, project root)
```
pip install -r requirements.txt
cd frontend && npm install && cd ..
pytest -q                     # 19 tests, no data needed
```

## 1. Build the data (run in this order; steps 1-2 need no GPU)
```
python -m astroverse.data.fetch_gaia        # Gaia 100 pc sample -> data/processed/gaia_hrd.parquet
python -m astroverse.data.fetch_mist        # MIST tracks (~400 MB download) -> data/processed/mist_grid.npz
```
HR diagram and Evolution Simulator now work.

Stars (MaStar): download into `data/raw/mastar/` (~5 GB): `mastar-goodspec-v3_1_1-v1_7_7.fits.gz` and the per-star parameter file
`mastar-goodstars-v3_1_1-v1_7_7-params-v2.fits` from the SDSS DR17 MaStar pages (see https://www.sdss4.org/dr17/mastar/mastar-data-access/ and
.../mastar-stellar-parameters/). If your file names differ, pass `--goodspec` and `--params`. Then:
```
python -m astroverse.data.prepare_mastar    # add --no-gaia to skip the crossmatch
python -m astroverse.ml.train_stellar
```
Galaxies: follow `notebooks/galaxy_colab.md` (Colab GPU), copy the outputs back, then
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## 2. Run
```
uvicorn astroverse.api.app:app --port 8000          # terminal 1
cd frontend && npm run dev                          # terminal 2 -> http://localhost:5173
```
`GET /api/health` shows which modules have their data. Single-server mode: `npm run build` in frontend/, then only uvicorn (serves the UI too).

## Honest status
Tested here: backend logic and all REST endpoints with synthetic stand-in data (never shipped), MIST file-layout parsing on a synthetic file, frontend type-check and production build.
NOT tested here (no access to the archives, no GPU): live Gaia/MIST/MaStar downloads, MaStar column names, galaxy training and inference, Docker build, the UI in a real browser.
Expect small fixes on first run; paste any error to me.
