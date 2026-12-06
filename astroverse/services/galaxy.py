"""Galaxy morphology inference + Grad-CAM (CPU). Torch is imported lazily."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from astroverse.ml.galaxy_common import HEAD_TITLES, HEADS, IMG_SIZE, MEAN, STD, derive_category

_STOPS = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=float)


def colormap(v: np.ndarray) -> np.ndarray:
    """Inferno-like colour map for v in [0, 1] -> uint8 RGB."""
    x = np.clip(v, 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(x.astype(int), len(_STOPS) - 2)
    t = (x - i)[..., None]
    return (_STOPS[i] * (1 - t) + _STOPS[i + 1] * t).astype(np.uint8)


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class GalaxyService:
    def __init__(self, model_path: Path, meta_path: Path, samples_dir: Path):
        import torch

        from astroverse.ml.train_galaxy import build_model

        self.torch = torch
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        sj = samples_dir / "samples.json"
        self.samples = json.loads(sj.read_text()) if sj.exists() else []
        self.samples_dir = samples_dir

    def list_samples(self) -> list:
        return [{"id": s["id"], "file": s["file"], "volunteer_category": s.get("volunteer_category")} for s in self.samples]

    def _prep(self, img: Image.Image):
        img = img.convert("RGB")
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        a = (np.asarray(img, np.float32) / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        return img, self.torch.from_numpy(a.transpose(2, 0, 1).copy())[None]

    def classify(self, img: Image.Image, cam_head: str | None = None, cam_answer: str | None = None) -> dict:
        torch = self.torch
        warnings = []
        if min(img.size) < 64:
            warnings.append("Image is very small; results will be unreliable.")
        ratio = max(img.size) / max(min(img.size), 1)
        if ratio > 1.3:
            warnings.append("Image is not square; the centre was cropped. Centre the galaxy for best results.")
        warnings.append("The model was trained on centred survey cutouts (DECaLS). Other image styles may give unreliable results.")
        pil, x = self._prep(img)
        with torch.enable_grad():
            acts = {}

            def hook(_m, _i, o):
                o.retain_grad()
                acts["a"] = o

            handle = self.model.features.register_forward_hook(hook)
            out = self.model(x.requires_grad_(False))
            probs = {h: torch.softmax(o.detach(), 1)[0].numpy() for h, o in out.items()}
            probs_d = {h: {a: round(float(p), 4) for a, p in zip(HEADS[h][1], probs[h])} for h in HEADS}
            cam_head = cam_head if cam_head in HEADS else "smooth_or_featured"
            answers = HEADS[cam_head][1]
            idx = answers.index(cam_answer) if cam_answer in answers else int(np.argmax(probs[cam_head]))
            self.model.zero_grad()
            out[cam_head][0, idx].backward()
            handle.remove()
            a = acts["a"]
            w = a.grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * a).sum(1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heat = Image.fromarray(colormap(cam))
        overlay = Image.blend(pil, heat, 0.45)
        return {
            "PRED": {"heads": probs_d, **derive_category(probs_d)},
            "head_titles": HEAD_TITLES,
            "cam": {"head": cam_head, "answer": answers[idx], "image": _b64(overlay)},
            "image": _b64(pil),
            "warnings": warnings,
            "caveat": "Categories are derived from Galaxy Zoo questions; they are not Hubble types. Probabilities are model outputs, not calibrated.",
            "metrics": self.meta.get("metrics_confident_labels"),
        }

    def classify_sample(self, sid: str, cam_head=None, cam_answer=None) -> dict | None:
        s = next((x for x in self.samples if x["id"] == sid), None)
        if not s:
            return None
        out = self.classify(Image.open(self.samples_dir / s["file"]), cam_head, cam_answer)
        out["catalogue"] = {"id": s["id"], "ra": s.get("ra"), "dec": s.get("dec"), "volunteer": s.get("volunteer"),
                            "volunteer_category": s.get("volunteer_category"), "source": "Galaxy Zoo DECaLS volunteer classifications (CAT)"}
        return out
