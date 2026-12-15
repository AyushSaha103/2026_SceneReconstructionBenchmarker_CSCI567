"""A complete four-anchor dataset with the real full-experiment file schema."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from Tests.parallax_set_fixture import FAKE_VGGT_FOCAL_LENGTH_PIXELS

BASELINES = [0., .01, .025, .05, .1, .2, .35, .5, .75, 1.]


def writeFullExperimentFixture(root: Path, nativeSize=False) -> Path:
    width, height = (518, 392) if nativeSize else (28, 14)
    focal = FAKE_VGGT_FOCAL_LENGTH_PIXELS if nativeSize else 20.
    pixels = np.indices((height, width))[::-1].transpose(1, 2, 0).reshape(-1, 2).astype(np.uint16)
    cameraPoints = np.column_stack(((pixels[:, 0].astype(float) - width / 2) * 2 / focal, (pixels[:, 1].astype(float) - height / 2) * 2 / focal, np.full(len(pixels), 2.)))
    manifest = {"planId": "synthetic_full_experiment", "complete": True, "width": width, "height": height, "imagesPerSet": 10, "setsPerAnchor": 10, "baselineLevelsMeters": BASELINES, "anchors": [], "cases": []}
    parts = {}
    for anchorIndex in range(4):
        anchorId = f"A{anchorIndex + 1:03d}"
        anchorRoot = root / "Inputs" / anchorId
        referenceRoot = anchorRoot / "reference"
        (referenceRoot / "depth").mkdir(parents=True)
        cameraToWorld = np.eye(4)
        cameraToWorld[0, 3] = anchorIndex
        intrinsics = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
        np.savez_compressed(referenceRoot / "camera.npz", intrinsics=intrinsics, camera_to_world_cv=cameraToWorld, world_to_camera_cv=np.linalg.inv(cameraToWorld))
        np.savez_compressed(referenceRoot / "ground_truth.npz", points_world=(cameraPoints + cameraToWorld[:3, 3]).astype(np.float32), pixel_uv=pixels, colors_rgb=np.zeros((len(pixels), 3), dtype=np.uint8), source_frame=np.zeros(len(pixels), dtype=np.uint8))
        np.savez_compressed(referenceRoot / "depth/00.npz", depth=np.full((height, width), 2., dtype=np.float32))
        np.savez_compressed(referenceRoot / "valid_mask.npz", valid_mask=np.ones((height, width), dtype=bool))
        manifest["anchors"].append({"id": anchorId, "path": f"Inputs/{anchorId}"})
        caseIds = []
        for condition, baseline in enumerate(BASELINES):
            caseId = f"{anchorId}_set_{condition:02d}"
            caseRoot = anchorRoot / "sets" / f"set_{condition:02d}"
            (caseRoot / "rgb").mkdir(parents=True)
            frames = []
            for frame in range(10):
                Image.new("RGB", (width, height), (anchorIndex + 1, frame, 5)).save(caseRoot / "rgb" / f"{frame:02d}.png")
                frames.append({"index": frame, "rgb": f"rgb/{frame:02d}.png", "depth": f"depth/{frame:02d}.npz"})
            grid = np.ones(((height + 7) // 8, (width + 7) // 8), dtype=bool)
            grid[0, condition % 2] = False
            np.savez_compressed(caseRoot / "anchor_visibility.npz", shared_mask=grid, masks=np.tile(grid, (10, 1, 1)))
            np.savez_compressed(caseRoot / "cameras.npz", intrinsics=intrinsics, camera_to_world_cv=np.tile(cameraToWorld, (10, 1, 1)))
            case = {"id": caseId, "anchorId": anchorId, "path": str(caseRoot.relative_to(root)), "baselineMeters": baseline, "scene": "synthetic_scene", "collection": "synthetic"}
            metadata = {**case, "planId": manifest["planId"], "width": width, "height": height, "frames": frames, "reference": {"pointCloudNpz": "../../reference/ground_truth.npz", "camera": "../../reference/camera.npz", "validMask": "../../reference/valid_mask.npz"}, "cameras": "cameras.npz", "visibility": {"file": "anchor_visibility.npz", "pixelStride": 8}}
            (caseRoot / "case_manifest.json").write_text(json.dumps(metadata))
            manifest["cases"].append(case)
            caseIds.append(caseId)
        hashes = {str(path.relative_to(anchorRoot)): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in anchorRoot.rglob("*") if path.is_file()}
        (anchorRoot / "anchor_manifest.json").write_text(json.dumps({"files": hashes}))
        parts[str(anchorIndex + 1)] = {"anchorIds": [anchorId], "caseIds": caseIds, "anchorCount": 1, "caseCount": 10}
    manifest["caseCount"] = len(manifest["cases"])
    data = json.dumps(manifest).encode()
    (root / "dataset_manifest.json").write_bytes(data)
    assignmentsPath = root / "test_assignments.json"
    assignmentsPath.write_text(json.dumps({"planId": manifest["planId"], "datasetManifestSha256": hashlib.sha256(data).hexdigest(), "caseCount": 40, "anchorCount": 4, "baselineLevelsMeters": BASELINES, "parts": parts}))
    return assignmentsPath
