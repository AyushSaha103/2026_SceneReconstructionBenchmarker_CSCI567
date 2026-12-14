"""Download selected official assets with revision pinning and hash checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request


class ReplicaCadSceneDownloader:
    repository = "ai-habitat/ReplicaCAD_baked_lighting"

    @staticmethod
    def readRemoteJson(url):
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)

    @staticmethod
    def verifyAsset(filePath, entry):
        if not filePath.is_file() or filePath.stat().st_size != entry["size"]:
            return False
        isLfs = "lfs" in entry
        digest = hashlib.sha256() if isLfs else hashlib.sha1()
        if not isLfs:
            digest.update(f"blob {entry['size']}\0".encode())
        with filePath.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        expected = entry["lfs"]["oid"] if isLfs else entry["oid"]
        return digest.hexdigest() == expected

    @classmethod
    def downloadSelectedScenes(cls, datasetDir, sceneNames, revision="v1.6"):
        datasetDir = Path(datasetDir)
        if not sceneNames or len(set(sceneNames)) != len(sceneNames):
            raise ValueError("Provide distinct scene names.")
        for sceneName in sceneNames:
            if Path(sceneName).name != sceneName or not sceneName.startswith("Baked_sc"):
                raise ValueError(f"Invalid scene name: {sceneName}")
        metadata = cls.readRemoteJson(
            f"https://huggingface.co/api/datasets/{cls.repository}/revision/{revision}"
        )
        commit = metadata["sha"]
        entries = []
        pageUrl = f"https://huggingface.co/api/datasets/{cls.repository}/tree/{commit}?recursive=true&limit=1000"
        while pageUrl:
            with urllib.request.urlopen(pageUrl, timeout=60) as response:
                entries.extend(json.load(response))
                links = response.headers.get("Link", "")
                pageUrl = None
                for link in links.split(","):
                    if 'rel="next"' in link:
                        pageUrl = link.split("<", 1)[1].split(">", 1)[0]
        requiredPaths = {"README.md", "LICENSE.txt", "replicaCAD_baked.scene_dataset_config.json"}
        for sceneName in sceneNames:
            requiredPaths.update((
                f"configs/scenes/{sceneName}.scene_instance.json",
                f"configs/stages/{sceneName}.stage_config.json",
                f"stages/{sceneName}.glb",
                f"navmeshes/{sceneName}.navmesh",
                f"navmeshes_default/{sceneName}.navmesh",
            ))
        # Articulated furniture (doors, fridge, cupboards) is separate from each stage.
        requiredPaths.update(entry["path"] for entry in entries
                             if entry["type"] == "file" and entry["path"].startswith("urdf/"))
        entriesByPath = {entry["path"]: entry for entry in entries if entry["type"] == "file"}
        missingPaths = requiredPaths - entriesByPath.keys()
        if missingPaths:
            raise ValueError(f"Unknown or incomplete scene selection: {sorted(missingPaths)}")
        selectedEntries = [entriesByPath[path] for path in sorted(requiredPaths)]
        print(f"ReplicaCAD {commit}: {len(selectedEntries)} files, "
              f"{sum(entry['size'] for entry in selectedEntries) / 1e6:.1f} MB", flush=True)
        for index, entry in enumerate(selectedEntries):
            relativePath = Path(entry["path"])
            if relativePath.is_absolute() or ".." in relativePath.parts:
                raise ValueError("Unsafe asset path in remote index.")
            filePath = datasetDir / relativePath
            if cls.verifyAsset(filePath, entry):
                continue
            filePath.parent.mkdir(parents=True, exist_ok=True)
            partialPath = filePath.with_name(filePath.name + ".partial")
            url = f"https://huggingface.co/datasets/{cls.repository}/resolve/{commit}/{urllib.parse.quote(entry['path'])}"
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=120) as response, partialPath.open("wb") as output:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            output.write(block)
                    if not cls.verifyAsset(partialPath, entry):
                        raise RuntimeError(f"Size/hash mismatch: {entry['path']}")
                    partialPath.replace(filePath)
                    break
                except Exception:
                    partialPath.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
            print(f"[{index + 1}/{len(selectedEntries)}] {entry['path']}", flush=True)
        manifest = {
            "repository": cls.repository, "requestedRevision": revision, "resolvedCommit": commit,
            "selectedScenes": list(sceneNames), "license": "CC-BY-4.0; see LICENSE.txt",
            "files": selectedEntries,
        }
        manifestPath = datasetDir / "download_manifest.json"
        temporaryPath = manifestPath.with_suffix(".json.partial")
        temporaryPath.write_text(json.dumps(manifest, indent=2) + "\n")
        temporaryPath.replace(manifestPath)
        selectedConfiguration = json.loads((datasetDir / "replicaCAD_baked.scene_dataset_config.json").read_text())
        selectedConfiguration["navmesh_instances"] = {
            name: path for name, path in selectedConfiguration["navmesh_instances"].items()
            if name in sceneNames
        }
        (datasetDir / "replicaCAD_selected.scene_dataset_config.json").write_text(
            json.dumps(selectedConfiguration, indent=2) + "\n")
        print(f"Verified assets ready: {datasetDir}", flush=True)
