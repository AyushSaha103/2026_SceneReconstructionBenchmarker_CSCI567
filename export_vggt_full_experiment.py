"""Export a uniquely named, verified score package; raw predictions stay in place."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile


def exportResultPackage(partRoot, resultsRoot, allowIncompletePart=False):
    partRoot, resultsRoot = Path(partRoot), Path(resultsRoot)
    manifest = json.loads((partRoot / "run_manifest.json").read_text())
    expected = set(manifest["caseIds"])
    caseFiles = sorted((partRoot / "cases").glob("*/metrics.json"))
    actual = {path.parent.name for path in caseFiles}
    if actual - expected or (not allowIncompletePart and actual != expected):
        raise ValueError(f"Export case mismatch: {len(actual)}/{len(expected)}; finish CPU evaluation first")
    report = json.loads((partRoot / "report/completion.json").read_text())
    if report["availableCaseCount"] != len(actual) or (not allowIncompletePart and report["failedMetricRows"]):
        raise ValueError("Report is stale or contains failed scores; regenerate it after CPU evaluation")
    label = "pilot" if allowIncompletePart else "full_part"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"part_{manifest['part']}_of_4_results_{label}_{stamp}_{uuid.uuid4().hex[:8]}.zip"
    destination = resultsRoot / filename
    resultsRoot.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        localPackage = Path(temporary) / filename
        with zipfile.ZipFile(localPackage, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(partRoot.rglob("*")):
                if path.is_file() and path.suffix not in (".npz", ".zip") and not path.name.endswith(".partial"):
                    archive.write(path, Path(partRoot.name) / path.relative_to(partRoot))
        partial = destination.with_name(destination.name + ".partial")
        shutil.copyfile(localPackage, partial)
        def digest(path):
            with path.open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()
        if digest(localPackage) != digest(partial):
            raise IOError("Drive ZIP copy failed checksum verification")
        # Read the persistent copy, including its report and all member CRCs.
        with zipfile.ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise IOError("Drive ZIP member failed CRC verification")
            prefix = partRoot.name + "/"
            packagedCases = {name[len(prefix + 'cases/'):].split('/')[0]
                             for name in archive.namelist()
                             if name.startswith(prefix + "cases/") and name.endswith("/metrics.json")}
            packagedReport = json.loads(archive.read(prefix + "report/completion.json"))
            if packagedCases != actual or packagedReport != report:
                raise IOError("Drive ZIP contents do not match the evaluated cases/report")
        partial.replace(destination)
    return {"package": str(destination), "packagedCaseCount": len(actual), "assignedCaseCount": len(expected),
            "bytes": destination.stat().st_size, "sha256": digest(destination), "verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-root", required=True, type=Path)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--allow-incomplete-part", action="store_true", help="Explicitly label a pilot export")
    args = parser.parse_args()
    from merge_vggt_full_experiment import mergeExperimentParts
    mergeExperimentParts([args.part_root], args.part_root / "report", allowPartial=True)
    print(json.dumps(exportResultPackage(args.part_root, args.results_root, args.allow_incomplete_part), indent=2))
