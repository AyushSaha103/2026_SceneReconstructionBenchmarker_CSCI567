"""Small persistence/provenance helpers; dataset extraction and scoring stay upstream."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset

REPOSITORY = Path(__file__).resolve().parents[1]
ASSIGNMENTS = REPOSITORY / "Inputs/FullExperiment/assignments.json"
DUST3R_REVISION = "4c24a6ebf04809f2cfe59915e51779c8984aaa40"
CROCO_REVISION = "d7de0705845239092414480bd829228723bf20de"
MODEL_ID = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
MODEL_REVISION = "61c57447d7b0adc8a1a30b2b0adec7a8935aa2a3"
VGGT_REVISION = "a288dd0f14786c93483e45524328726ab7b1b4ce"
file_hash = ParallaxExperimentDataset.fileHash


def read_json(path):
    return json.loads(Path(path).read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def versions():
    names = ("torch", "torchvision", "numpy", "Pillow", "open3d", "scipy", "roma",
             "opencv-python-headless", "huggingface-hub", "safetensors")
    return {name: importlib.metadata.version(name) for name in names}


def source_hash():
    paths = sorted((REPOSITORY / "Helpers").glob("*.py")) + sorted(Path(__file__).parent.glob("*.py"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(REPOSITORY)).encode() + path.read_bytes())
    return digest.hexdigest()


def check_upstream(root):
    root = Path(root).resolve()
    for directory, revision in ((root, DUST3R_REVISION), (root / "croco", CROCO_REVISION)):
        actual = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(directory), "diff", "HEAD", "--"], text=True)
        if actual != revision or dirty:
            raise ValueError(f"Use the clean pinned upstream checkout at {directory} ({revision})")
    return root


def selected_cases(dataset, part_id, max_anchors=None):
    if max_anchors is not None and max_anchors < 1:
        raise ValueError("max-anchors must be positive")
    part = dataset.assignments["parts"][str(part_id)]
    anchors = set(part["anchorIds"][:max_anchors])
    return [case for case in part["caseIds"] if dataset.cases[case]["anchorId"] in anchors]


def claim(path, manifest):
    if Path(path).exists():
        if read_json(path) != manifest:
            raise ValueError(f"Run identity/settings changed at {path}; restore original settings or choose a new run")
    else:
        write_json(path, manifest)


def verified_prediction(case_root, expected_identity):
    case_root = Path(case_root)
    prediction = case_root / "anchor_prediction.npz"
    receipt = case_root / "prediction_receipt.json"
    if not receipt.exists():
        return None
    record = read_json(receipt)
    if record["identity"] != expected_identity:
        raise ValueError(f"Saved prediction belongs to different inputs/configuration: {case_root.name}")
    if prediction.is_file() and file_hash(prediction) == record["sha256"]:
        return record
    return None


def save_prediction(case_root, prediction, identity, timings):
    case_root = Path(case_root)
    case_root.mkdir(parents=True, exist_ok=True)
    destination = case_root / "anchor_prediction.npz"
    with tempfile.TemporaryDirectory(prefix="dust3r_prediction_") as temporary:
        local = Path(temporary) / destination.name
        np.savez_compressed(local, **prediction)
        partial = destination.with_name(destination.name + ".partial")
        shutil.copyfile(local, partial)
        digest = file_hash(local)
        if file_hash(partial) != digest:
            raise IOError("Persistent prediction copy failed SHA-256 verification")
        partial.replace(destination)
    receipt = {"identity": identity, "sha256": digest, **timings}
    write_json(case_root / "prediction_receipt.json", receipt)
    return receipt


def load_prediction(case_root):
    with np.load(Path(case_root) / "anchor_prediction.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
