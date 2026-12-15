"""Extract and verify one fixed assignment from separate RGB and ground-truth ZIPs."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from Helpers.parallax_experiment_dataset import ParallaxExperimentDataset

ASSIGNMENTS_PATH = Path(__file__).resolve().parent / "Inputs" / "FullExperiment" / "assignments.json"


def archivePrefix(archive: zipfile.ZipFile, relativeName: str) -> str:
    matches = [name for name in archive.namelist() if name == relativeName or name.endswith("/" + relativeName)]
    if len(matches) != 1:
        raise ValueError(f"Expected one unambiguous {relativeName} inside {archive.filename}; found {len(matches)}")
    return matches[0][:-len(relativeName)]


def extractVerifiedFile(archive: zipfile.ZipFile, member: str, destination: Path, expectedHash: str) -> None:
    if destination.is_file() and ParallaxExperimentDataset.fileHash(destination) == expectedHash:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    with archive.open(member) as source, partial.open("wb") as output:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != expectedHash:
        raise ValueError(f"Archive checksum mismatch: {member}")
    partial.replace(destination)


def prepareExperimentData(rgbArchivePath, groundTruthArchivePath, datasetRoot, partId, assignmentsPath=ASSIGNMENTS_PATH):
    assignments = json.loads(Path(assignmentsPath).read_text())
    part = assignments["parts"][str(partId)]
    root = Path(datasetRoot).resolve()
    if (root / "dataset_manifest.json").exists() and ParallaxExperimentDataset.fileHash(root / "dataset_manifest.json") != assignments["datasetManifestSha256"]:
        raise ValueError("Existing dataset root belongs to a different experiment; choose a fresh local directory")
    with zipfile.ZipFile(groundTruthArchivePath) as groundTruth, zipfile.ZipFile(rgbArchivePath) as rgb:
        prefix = archivePrefix(groundTruth, "ground_truth_bundle_manifest.json")
        bundle = json.loads(groundTruth.read(prefix + "ground_truth_bundle_manifest.json"))
        if bundle["planId"] != assignments["planId"]:
            raise ValueError("Ground-truth archive is from a different render plan")
        manifestBytes = groundTruth.read(prefix + "dataset_manifest.json")
        if hashlib.sha256(manifestBytes).hexdigest() != assignments["datasetManifestSha256"]:
            raise ValueError("Ground-truth dataset manifest does not match the frozen assignment")
        for entry in bundle["files"]:
            relative = Path(entry["path"])
            if relative.parts[0] == "Inputs" and relative.parts[1] not in part["anchorIds"]:
                continue
            destination = (root / relative).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Unsafe dataset path: {relative}")
            extractVerifiedFile(groundTruth, prefix + entry["path"], destination, entry["sha256"])
        dataset = ParallaxExperimentDataset(root, assignmentsPath)
        firstCaseRoot, firstCase = dataset.readCase(part["caseIds"][0])
        firstRgb = (firstCaseRoot / firstCase["frames"][0]["rgb"]).relative_to(root).as_posix()
        rgbPrefix = archivePrefix(rgb, firstRgb)
        # RGB-only bundles may omit manifests. Their image hashes are still verified
        # against the original anchor manifests supplied by the GT archive.
        rgbMembers = set(rgb.namelist())
        if rgbPrefix + "dataset_manifest.json" in rgbMembers:
            rgbManifestBytes = rgb.read(rgbPrefix + "dataset_manifest.json")
            if hashlib.sha256(rgbManifestBytes).hexdigest() != dataset.manifestHash:
                rgbManifest = json.loads(rgbManifestBytes)
                # The uploaded RGB-only package has a deliberately reduced manifest.
                # It records the SHA-256 of its full source dataset manifest.
                rgbCases = {case["id"]: case for case in rgbManifest["cases"]}
                if (
                    rgbManifest.get("sourceDatasetManifestSha256") != dataset.manifestHash
                    or rgbManifest.get("planId") != dataset.manifest["planId"]
                    or set(rgbCases) != set(dataset.cases)
                    or any(any(rgbCases[caseId].get(key) != value for key, value in case.items()) for caseId, case in dataset.cases.items())
                ):
                    raise ValueError("RGB and GT archives describe different source datasets")
        imageCount = 0
        for anchorId in part["anchorIds"]:
            anchor = next(anchor for anchor in dataset.manifest["anchors"] if anchor["id"] == anchorId)
            anchorRoot = dataset.resolvePath(anchor["path"])
            anchorManifest = json.loads((anchorRoot / "anchor_manifest.json").read_text())
            for caseId in part["caseIds"]:
                if dataset.cases[caseId]["anchorId"] != anchorId:
                    continue
                caseRoot, case = dataset.readCase(caseId)
                for frame in case["frames"]:
                    path = dataset.resolvePath(frame["rgb"], caseRoot)
                    relative = path.relative_to(root).as_posix()
                    expected = anchorManifest["files"][path.relative_to(anchorRoot).as_posix()]["sha256"]
                    extractVerifiedFile(rgb, rgbPrefix + relative, path, expected)
                    imageCount += 1
            dataset.readAnchorTarget(anchorId)
            print(f"Part {partId}/4: verified RGB and reference for {anchorId}", flush=True)
    report = {"part": partId, "planId": assignments["planId"], "anchors": part["anchorIds"], "caseCount": len(part["caseIds"]), "imageCount": imageCount}
    (root / f"prepared_part_{partId}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-archive", required=True, type=Path)
    parser.add_argument("--ground-truth-archive", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--part", required=True, type=int, choices=range(1, 5))
    arguments = parser.parse_args()
    print(json.dumps(prepareExperimentData(arguments.rgb_archive, arguments.ground_truth_archive, arguments.dataset_root, arguments.part), indent=2))
