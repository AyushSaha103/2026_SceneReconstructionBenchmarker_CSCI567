"""Convert downloaded ETH3D training scenes to the common per-frame format."""

import json
from pathlib import Path

import cv2

from Helpers.eth3d_many_view_dataset_converter import Eth3dManyViewDatasetConverter


# --- Global Configuration Parameters (No CLI Args) ---
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO_ROOT / "overlap_dataset_generation_deliverable/Datasets"
RAW_DIRECTORY = DATASET_ROOT / "Raw/ETH3D"
OUTPUT_DIRECTORY = DATASET_ROOT / "Normalized/ETH3D"
SCENE_NAMES = ("delivery_area", "electro", "forest", "playground", "terrains")
SELECTED_CAMERA_ID = 4  # Export this physical rig camera consistently across scenes.
SKIP_COMPLETED_SCENES = True  # Enables restart; inconsistent/incomplete outputs still fail.


def convertEth3dManyViewDatasets():
    cv2.setNumThreads(1)
    converter = Eth3dManyViewDatasetConverter(selectedCameraId=SELECTED_CAMERA_ID)
    downloadManifest = json.loads((RAW_DIRECTORY / "download_manifest.json").read_text())
    scenes = []
    for sceneName in SCENE_NAMES:
        sourceRecords = {name: record for name, record in downloadManifest["archives"].items()
                         if name.startswith(sceneName + "_")}
        if len(sourceRecords) != 6:
            raise ValueError(f"Download all six configured archives for {sceneName} first.")
        sceneDirectory = OUTPUT_DIRECTORY / sceneName
        if sceneDirectory.exists() and SKIP_COMPLETED_SCENES:
            sceneManifest = json.loads((sceneDirectory / "scene.json").read_text())
            if sceneManifest["conversionParameters"] != converter.parameters or sceneManifest["sourceArchives"] != sourceRecords:
                raise ValueError(f"Existing conversion has different inputs/settings: {sceneDirectory}")
            print(f"Already converted: {sceneDirectory}", flush=True)
        else:
            sceneManifest = converter.convertScene(RAW_DIRECTORY / "Extracted", sceneDirectory, sceneName, sourceRecords)
        scenes.append({"sceneName": sceneName, "sceneDirectory": sceneName, "streams": sceneManifest["streams"]})
    (OUTPUT_DIRECTORY / "catalog.json").write_text(json.dumps({"scenes": scenes}, indent=2) + "\n")
    indexLines = ["# Formatted ETH3D many-view training scenes", "",
                  f"Repository-relative path: `{OUTPUT_DIRECTORY.relative_to(REPO_ROOT)}`", "",
                  f"One camera per scene: physical camera {SELECTED_CAMERA_ID}.",
                  "Each selected camera folder is a chronological dataset accepted by the existing v2 overlap sampler.",
                  "Matrices and per-frame media paths are in JSONL and CSV. Scene clouds are independent laser scans.", "",
                  "| Scene | Camera | Frames | JSONL | CSV |",
                  "| --- | ---: | ---: | --- | --- |"]
    for scene in scenes:
        for stream in scene["streams"]:
            relativeDirectory = f"{scene['sceneName']}/{stream['datasetDirectory']}"
            indexLines.append(f"| {scene['sceneName']} | {stream['cameraId']} | {stream['frameCount']} | "
                              f"[frames.jsonl]({relativeDirectory}/frames.jsonl) | [frames.csv]({relativeDirectory}/frames.csv) |")
    indexLines.extend(["", "Each scene's `point_cloud/scene_independent_clean.ply` is the complete cleaned reference.",
                       "`point_cloud/scene_independent_eval.ply` is the rig-specific evaluation reference.",
                       "Both are hard-linked into each camera folder for self-contained per-camera paths.", "",
                       "Conversion details: [formatting contract](../../../Docs/eth3d_data_conversion.md)", ""])
    (OUTPUT_DIRECTORY / "README.md").write_text("\n".join(indexLines))


if __name__ == "__main__":
    convertEth3dManyViewDatasets()
