"""Galaxy morphology definitions shared by training and inference (no torch import here)."""
from __future__ import annotations

# head name -> (Galaxy Zoo DECaLS DR5 question, answers). Label columns are f"{question}_{answer}".
HEADS = {
    "smooth_or_featured": ("smooth-or-featured-dr5", ["smooth", "featured-or-disk", "artifact"]),
    "edge_on": ("disk-edge-on-dr5", ["yes", "no"]),
    "spiral_arms": ("has-spiral-arms-dr5", ["yes", "no"]),
    "bar": ("bar-dr5", ["strong", "weak", "no"]),
    "merging": ("merging-dr5", ["none", "minor-disturbance", "major-disturbance", "merger"]),
}
IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

HEAD_TITLES = {
    "smooth_or_featured": "Smooth or featured?",
    "edge_on": "Edge-on disk?",
    "spiral_arms": "Spiral arms?",
    "bar": "Bar?",
    "merging": "Merging or disturbed?",
}


def label_cols(head: str) -> list[str]:
    q, answers = HEADS[head]
    return [f"{q}_{a}" for a in answers]


def derive_category(p: dict) -> dict:
    """Map head probabilities {head: {answer: prob}} to an honest derived category.

    These categories are NOT Hubble types. 'Smooth' covers elliptical-like galaxies (and round
    or cigar-shaped ones); 'featured without arms' is only an S0/lenticular *candidate*.
    """
    sf = p["smooth_or_featured"]
    flags = []
    if p["merging"]["none"] < 0.5:
        flags.append("Possible merger or disturbance")
    if sf["artifact"] >= 0.5:
        return {"category": "Unclear or image artefact", "flags": flags}
    if sf["smooth"] >= sf["featured-or-disk"]:
        return {"category": "Smooth (elliptical-like)", "flags": flags}
    if p["edge_on"]["yes"] >= 0.5:
        cat = "Edge-on disk"
    elif p["spiral_arms"]["yes"] >= 0.5:
        cat = "Featured disk with spiral arms"
    else:
        cat = "Featured disk without clear spiral arms (S0 candidate)"
    if p["bar"]["strong"] + p["bar"]["weak"] >= 0.5 and "Edge-on" not in cat:
        flags.append("Bar likely")
    return {"category": cat, "flags": flags}
