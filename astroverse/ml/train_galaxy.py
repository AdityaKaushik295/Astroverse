"""Train the galaxy morphology model on Galaxy Zoo DECaLS (GZD-5). RUN ON COLAB/KAGGLE (GPU).

    pip install galaxy-datasets pandas pyarrow pillow scikit-learn
    python train_galaxy.py --root /content/gz --out /content/astroverse_galaxy

Multi-head EfficientNet-B0 (ImageNet pre-trained) trained on volunteer vote fractions with a
soft cross-entropy loss. Outputs model.pt, meta.json, samples/ and a zip to download into the
local project (models/galaxy/ and data/samples/galaxies/).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from astroverse.ml.galaxy_common import HEADS, IMG_SIZE, MEAN, STD, derive_category, label_cols


def load_image(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def to_tensor(img):
    import torch

    a = (np.asarray(img, dtype=np.float32) / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def build_model(pretrained: bool):
    import torch.nn as nn
    import torchvision

    class GalaxyNet(nn.Module):
        def __init__(self):
            super().__init__()
            m = torchvision.models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
            self.features = m.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.2)
            self.heads = nn.ModuleDict({h: nn.Linear(1280, len(a)) for h, (_, a) in HEADS.items()})

        def forward(self, x):
            f = self.drop(self.pool(self.features(x)).flatten(1))
            return {h: layer(f) for h, layer in self.heads.items()}

    return GalaxyNet()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="gz_data")
    ap.add_argument("--out", default="astroverse_galaxy")
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min-votes", type=float, default=5.0)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from galaxy_datasets import gz_decals_5
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader, Dataset

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_cat, all_cols = gz_decals_5(root=args.root, train=True, download=True)
    test_cat, _ = gz_decals_5(root=args.root, train=False, download=True)
    for h in HEADS:
        missing = [c for c in label_cols(h) if c not in train_cat.columns]
        if missing:
            raise SystemExit(f"Catalogue lacks columns {missing}; available: {list(train_cat.columns)[:40]}")
    train_cat = train_cat.sample(min(args.n_train, len(train_cat)), random_state=0).reset_index(drop=True)
    test_cat = test_cat.sample(min(args.n_test, len(test_cat)), random_state=0).reset_index(drop=True)
    print(f"train {len(train_cat):,}  test {len(test_cat):,}  device {dev}")

    class GZ(Dataset):
        def __init__(self, cat, train):
            self.paths, self.train = cat["file_loc"].tolist(), train
            self.y = {h: cat[label_cols(h)].to_numpy(np.float32) for h in HEADS}

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = load_image(self.paths[i])
            if self.train:
                if np.random.rand() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                img = img.rotate(float(np.random.choice([0, 90, 180, 270])))
            return to_tensor(img), {h: torch.from_numpy(v[i]) for h, v in self.y.items()}

    tl = DataLoader(GZ(train_cat, True), batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    el = DataLoader(GZ(test_cat, False), batch_size=args.batch, num_workers=2)
    model = build_model(True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=args.epochs * len(tl))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")

    def loss_fn(out, y):
        total = 0.0
        for h in HEADS:
            votes = y[h].sum(1)
            mask = (votes >= args.min_votes).float()
            target = y[h] / votes.clamp(min=1.0).unsqueeze(1)
            ce = -(target * F.log_softmax(out[h].float(), 1)).sum(1)
            total = total + (ce * mask).sum() / mask.sum().clamp(min=1.0)
        return total

    for ep in range(args.epochs):
        model.train()
        run = 0.0
        for i, (x, y) in enumerate(tl):
            x, y = x.to(dev), {h: v.to(dev) for h, v in y.items()}
            with torch.autocast(device_type=dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss)
        print(f"epoch {ep + 1}/{args.epochs}  train loss {run / len(tl):.4f}")

    model.eval()
    preds = {h: [] for h in HEADS}
    with torch.no_grad():
        for x, _ in el:
            out = model(x.to(dev))
            for h in HEADS:
                preds[h].append(F.softmax(out[h].float(), 1).cpu().numpy())
    metrics = {}
    for h in HEADS:
        p = np.concatenate(preds[h])
        v = test_cat[label_cols(h)].to_numpy(np.float32)
        tot = v.sum(1)
        frac = v / np.clip(tot[:, None], 1, None)
        conf = (tot >= 10) & (frac.max(1) >= 0.7)  # confident volunteer labels only
        yt, yp = frac.argmax(1)[conf], p.argmax(1)[conf]
        metrics[h] = {"n_confident": int(conf.sum()), "accuracy": float(accuracy_score(yt, yp)),
                      "macro_f1": float(f1_score(yt, yp, average="macro"))}
        print(h, metrics[h])

    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    sdir = out / "samples" / "galaxies"
    sdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "models" / "model.pt")
    meta = {"arch": "efficientnet_b0_multihead", "img_size": IMG_SIZE, "heads": {h: a for h, (_, a) in HEADS.items()},
            "metrics_confident_labels": metrics, "dataset": "Galaxy Zoo DECaLS GZD-5 (volunteer vote fractions)",
            "note": "Accuracy measured on galaxies with >=10 votes and >=70% volunteer agreement."}
    (out / "models" / "meta.json").write_text(json.dumps(meta, indent=2))

    # sample galaxies: held-out test galaxies with many votes, spread over derived categories
    samples, per_cat = [], {}
    for i, row in test_cat.iterrows():
        vol = {}
        for h, (_, ans) in HEADS.items():
            v = row[label_cols(h)].to_numpy(np.float64)
            vol[h] = {a: float(x) for a, x in zip(ans, v / max(v.sum(), 1.0))}
        if row[label_cols("smooth_or_featured")].sum() < 20:
            continue
        cat = derive_category(vol)["category"]
        if per_cat.get(cat, 0) >= 3 or len(samples) >= 15:
            continue
        per_cat[cat] = per_cat.get(cat, 0) + 1
        fn = f"galaxy_{len(samples):02d}.jpg"
        load_image(row["file_loc"]).save(sdir / fn, quality=92)
        samples.append({"id": str(row.get("iauname", row.get("id_str", fn))), "file": fn,
                        "ra": None if "ra" not in row else float(row["ra"]), "dec": None if "dec" not in row else float(row["dec"]),
                        "volunteer": vol, "volunteer_category": cat})
    (sdir / "samples.json").write_text(json.dumps(samples, indent=2))
    shutil.make_archive(str(out), "zip", out)
    print(f"Done. Download {out}.zip and unzip into the project: models/ -> models/galaxy/, samples/ -> data/samples/")


if __name__ == "__main__":
    main()
