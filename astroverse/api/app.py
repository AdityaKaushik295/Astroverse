"""AstroVerse REST API.   uvicorn astroverse.api.app:app --reload --port 8000"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from astroverse import config as C
from astroverse.core.physics import CLASS_INFO, CLASS_ORDER, PROVENANCE, REGION_LABELS

MAX_UPLOAD = 15 * 1024 * 1024
FRONTEND_DIST = C.ROOT / "frontend" / "dist"


def _try(name, fn):
    try:
        return fn()
    except FileNotFoundError:
        print(f"[astroverse] {name}: artefact not found - run the matching data/training script")
    except Exception as e:  # keep the API alive; the health endpoint reports what is missing
        print(f"[astroverse] {name}: failed to load: {e!r}")
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    from astroverse.services.evolution import EvolutionGrid
    from astroverse.services.hrd import HRDService

    app.state.hrd = _try("hrd", lambda: HRDService(C.GAIA_HRD)) if C.GAIA_HRD.exists() else None
    app.state.evo = _try("evolution", lambda: EvolutionGrid(C.MIST_GRID)) if C.MIST_GRID.exists() else None

    def load_stellar():
        from astroverse.services.stellar import StellarService

        return StellarService(C.STELLAR_MODEL, C.MASTAR_SAMPLES, C.STELLAR_METRICS)

    def load_galaxy():
        from astroverse.services.galaxy import GalaxyService

        return GalaxyService(C.GALAXY_MODEL, C.GALAXY_META, C.GALAXY_SAMPLES_DIR)

    app.state.stellar = _try("stellar", load_stellar) if C.STELLAR_MODEL.exists() else None
    app.state.galaxy = _try("galaxy", load_galaxy) if C.GALAXY_MODEL.exists() else None
    yield


app = FastAPI(title="AstroVerse API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def need(app_: FastAPI, name: str, hint: str):
    svc = getattr(app_.state, name, None)
    if svc is None:
        raise HTTPException(503, f"{name} data/model not available. {hint}")
    return svc


@app.get("/api/health")
def health():
    s = app.state
    return {"hrd": s.hrd is not None, "evolution": s.evo is not None, "stellar": s.stellar is not None, "galaxy": s.galaxy is not None,
            "hints": {"hrd": "python -m astroverse.data.fetch_gaia", "evolution": "python -m astroverse.data.fetch_mist",
                      "stellar": "python -m astroverse.data.prepare_mastar && python -m astroverse.ml.train_stellar",
                      "galaxy": "train on Colab (see README), then copy models/galaxy and data/samples/galaxies"}}


@app.get("/api/meta")
def meta():
    return {"provenance": PROVENANCE, "regions": REGION_LABELS,
            "classes": {c: dict(zip(["teff_range", "colour", "features"], CLASS_INFO[c])) for c in CLASS_ORDER},
            "gaia_acknowledgement": C.GAIA_ACK}


# ---------------------------------------------------------------- HR diagram
@app.get("/api/hrd/meta")
def hrd_meta():
    return need(app, "hrd", "Run: python -m astroverse.data.fetch_gaia").meta()


@app.get("/api/hrd/points")
def hrd_points(mode: str = Query("obs", pattern="^(obs|theory)$"), x0: float = -1e9, x1: float = 1e9,
               y0: float = -1e9, y1: float = 1e9, max_points: int = Query(30000, ge=100, le=100000),
               regions: str = "", classes: str = ""):
    svc = need(app, "hrd", "Run: python -m astroverse.data.fetch_gaia")
    return svc.points(mode, x0, x1, y0, y1, max_points, [r for r in regions.split(",") if r], [c for c in classes.split(",") if c])


@app.get("/api/hrd/star/{source_id}")
def hrd_star(source_id: int):
    r = need(app, "hrd", "Run: python -m astroverse.data.fetch_gaia").star(source_id)
    if r is None:
        raise HTTPException(404, "star not in the HR-diagram sample")
    return r


# ---------------------------------------------------------------- evolution
@app.get("/api/evolution/meta")
def evo_meta():
    return need(app, "evo", "Run: python -m astroverse.data.fetch_mist").meta()


@app.get("/api/evolution/track")
def evo_track(mass: float = Query(1.0, gt=0), feh: float = 0.0):
    svc = need(app, "evo", "Run: python -m astroverse.data.fetch_mist")
    try:
        return svc.track(mass, feh)
    except ValueError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- stellar
@app.get("/api/stellar/samples")
def stellar_samples():
    svc = need(app, "stellar", "Run prepare_mastar then train_stellar")
    return {"samples": svc.list_samples(), "metrics": svc.metrics}


@app.get("/api/stellar/sample/{sid}")
def stellar_sample(sid: str):
    r = need(app, "stellar", "Run prepare_mastar then train_stellar").predict_sample(sid)
    if r is None:
        raise HTTPException(404, "unknown sample")
    return r


@app.post("/api/stellar/classify")
async def stellar_classify(file: UploadFile = File(...)):
    svc = need(app, "stellar", "Run prepare_mastar then train_stellar")
    content = await file.read()
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    try:
        return svc.predict_upload(content)
    except ValueError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- galaxy
@app.get("/api/galaxy/samples")
def galaxy_samples():
    svc = need(app, "galaxy", "Train on Colab and copy the artefacts (see README)")
    return {"samples": svc.list_samples(), "metrics": svc.meta.get("metrics_confident_labels")}


@app.get("/api/galaxy/sample/{sid:path}")
def galaxy_sample(sid: str, head: str | None = None, answer: str | None = None):
    r = need(app, "galaxy", "Train on Colab and copy the artefacts (see README)").classify_sample(sid, head, answer)
    if r is None:
        raise HTTPException(404, "unknown sample")
    return r


@app.post("/api/galaxy/classify")
async def galaxy_classify(file: UploadFile = File(...), head: str | None = None, answer: str | None = None):
    svc = need(app, "galaxy", "Train on Colab and copy the artefacts (see README)")
    content = await file.read()
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    try:
        img = Image.open(io.BytesIO(content))
        img.load()
    except Exception:
        raise HTTPException(422, "could not read the file as an image (use JPEG or PNG)")
    return svc.classify(img, head, answer)


if C.GALAXY_SAMPLES_DIR.exists():
    app.mount("/samples/galaxies", StaticFiles(directory=C.GALAXY_SAMPLES_DIR), name="galaxy-samples")

if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404)
        f = FRONTEND_DIST / full_path
        return FileResponse(f if f.is_file() else FRONTEND_DIST / "index.html")
