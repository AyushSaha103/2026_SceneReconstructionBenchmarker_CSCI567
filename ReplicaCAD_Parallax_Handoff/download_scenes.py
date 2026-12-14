"""Restore/verify only the five layouts needed by the packaged examples."""

import json

from Helpers.replica_cad_scene_downloader import ReplicaCadSceneDownloader
from sample_config import DATASET_DIR, SELECTED_VIEWS_PATH


if __name__ == "__main__":
    views = json.loads(SELECTED_VIEWS_PATH.read_text())["views"]
    sceneNames = sorted({view["scene"] for view in views})
    ReplicaCadSceneDownloader.downloadSelectedScenes(DATASET_DIR, sceneNames, "v1.6")
