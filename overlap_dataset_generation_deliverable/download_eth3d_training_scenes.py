"""Download all five public many-view training scenes and their reference data."""

from pathlib import Path

from Helpers.eth3d_training_scene_downloader import Eth3dTrainingSceneDownloader


# --- Global Configuration Parameters (No CLI Args) ---
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIRECTORY = REPO_ROOT / "overlap_dataset_generation_deliverable/Datasets/Raw/ETH3D"
REUSE_DATA_ROOT = None  # Fetch official sources; an external checkout is not required.
SCENE_NAMES = ("delivery_area", "electro", "forest", "playground", "terrains")
# Clean scans are the independent scene cloud; rig_scan_eval is retained for
# future official-style reconstruction evaluation. Occlusion data stay raw.
ARCHIVE_SUFFIXES = ("_rig", "_rig_undistorted", "_rig_depth", "_rig_scan_eval", "_rig_occlusion", "_scan_clean")


def downloadEth3dTrainingScenes():
    downloader = Eth3dTrainingSceneDownloader(RAW_DIRECTORY)
    for sceneName in SCENE_NAMES:
        downloader.downloadSceneArchives(sceneName, ARCHIVE_SUFFIXES, REUSE_DATA_ROOT)


if __name__ == "__main__":
    downloadEth3dTrainingScenes()
