"""Download the official ETH3D training archives with resumable provenance.

The five training names are explicitly allow-listed. Existing Delivery Area
downloads can be reused through links without altering the earlier workspace.
Each successful archive is hashed and its extracted member sizes are checked.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request

import py7zr


class Eth3dTrainingSceneDownloader:
    """Keep raw archives/extractions and their audit manifest in one data root."""

    def __init__(self, rawDirectory):
        self.rawDirectory = Path(rawDirectory).resolve()
        for folder in ("Archives", "Extracted"):
            (self.rawDirectory / folder).mkdir(parents=True, exist_ok=True)
        self.manifestPath = self.rawDirectory / "download_manifest.json"
        self.manifest = json.loads(self.manifestPath.read_text()) if self.manifestPath.exists() else {
            "source": "https://www.eth3d.net/datasets", "archives": {}}

    def downloadSceneArchives(self, sceneName, archiveSuffixes, reuseDataRoot=None):
        """Fetch sequentially; completed matching archives are safe to reuse.

        Interrupted network transfers remain `.partial` and are downloaded again
        on rerun. Extraction happens in a staging directory so incomplete output
        never looks like a completed archive. No existing source is overwritten.
        """
        if sceneName not in ("delivery_area", "electro", "forest", "playground", "terrains"):
            raise ValueError("Only the five public many-view training scenes are configured.")
        for archiveSuffix in archiveSuffixes:
            archiveStem = sceneName + archiveSuffix
            archiveName = archiveStem + ".7z"
            archivePath = self.rawDirectory / "Archives" / archiveName
            extractedDirectory = self.rawDirectory / "Extracted" / archiveStem
            previousRecord = self.manifest["archives"].get(archiveName)
            if previousRecord and extractedDirectory.is_dir() and archivePath.is_file():
                if archivePath.stat().st_size != previousRecord["bytes"]:
                    raise ValueError(f"Completed archive size changed: {archivePath}")
                print(f"Already downloaded: {archiveName}", flush=True)
                continue
            reusedArchive = False
            if not archivePath.exists():
                reusePath = Path(reuseDataRoot) / "Archives" / archiveName if reuseDataRoot else None
                if reusePath and reusePath.is_file():
                    import os
                    try:
                        os.link(reusePath, archivePath)
                    except OSError:
                        shutil.copy2(reusePath, archivePath)
                    reusedArchive = True
                else:
                    partialPath = archivePath.with_suffix(".7z.partial")
                    url = f"https://www.eth3d.net/data/{archiveName}"
                    print(f"Downloading: {url}", flush=True)
                    request = urllib.request.Request(url, headers={"User-Agent": "ETH3D-class-project-dataset-adapter/1.0"})
                    with urllib.request.urlopen(request, timeout=60) as response, partialPath.open("wb") as outputFile:
                        shutil.copyfileobj(response, outputFile, length=1024*1024)
                    partialPath.rename(archivePath)
            archiveDigest = hashlib.sha256()
            with archivePath.open("rb") as archiveFile:
                for chunk in iter(lambda: archiveFile.read(1024*1024), b""):
                    archiveDigest.update(chunk)
            archiveHash = archiveDigest.hexdigest()
            with py7zr.SevenZipFile(archivePath, "r") as archive:
                members = archive.list()
            for member in members:
                memberPath = PurePosixPath(member.filename)
                if memberPath.is_absolute() or ".." in memberPath.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
            reuseDirectory = Path(reuseDataRoot) / archiveStem if reuseDataRoot else None
            if not extractedDirectory.exists():
                if reuseDirectory and reuseDirectory.is_dir():
                    import os
                    extractedDirectory.symlink_to(os.path.relpath(reuseDirectory, extractedDirectory.parent), target_is_directory=True)
                else:
                    print(f"Extracting: {archiveName}", flush=True)
                    stagingDirectory = Path(tempfile.mkdtemp(prefix=f".{archiveStem}_", dir=extractedDirectory.parent))
                    try:
                        with py7zr.SevenZipFile(archivePath, "r") as archive:
                            archive.extractall(stagingDirectory)
                        stagingDirectory.rename(extractedDirectory)
                    except BaseException:
                        shutil.rmtree(stagingDirectory)
                        raise
            for member in members:
                memberPath = extractedDirectory / member.filename
                if not member.is_directory and (not memberPath.is_file() or memberPath.stat().st_size != member.uncompressed):
                    raise ValueError(f"Extracted archive member missing/wrong size: {memberPath}")
            self.manifest["archives"][archiveName] = {
                "url": f"https://www.eth3d.net/data/{archiveName}",
                "archiveFilePath": str(archivePath.relative_to(self.rawDirectory)),
                "extractedDirectory": str(extractedDirectory.relative_to(self.rawDirectory)),
                "bytes": archivePath.stat().st_size, "sha256": archiveHash,
                "archiveMemberCount": len(members), "extractionVerified": True,
                "reusedExistingArchive": reusedArchive,
                "reusedExtraction": extractedDirectory.is_symlink()}
            temporaryManifest = self.manifestPath.with_suffix(".json.partial")
            temporaryManifest.write_text(json.dumps(self.manifest, indent=2) + "\n")
            temporaryManifest.replace(self.manifestPath)
            print(f"Ready: {archiveName}", flush=True)
