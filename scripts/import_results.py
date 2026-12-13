"""Validate a Colab run ZIP and import it into the local results directory."""

import argparse
import hashlib
import json
import shutil
import stat
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from looped_reasoning.reporting.artifacts import identifier
from looped_reasoning.reporting.results import read_metrics


def safe_parts(name):
    path = PurePosixPath(name)
    if (
        not name or path.is_absolute() or "\\" in name or ":" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
        or any(part.endswith((" ", ".")) or "\x00" in part for part in path.parts)
    ):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path.parts


def import_archive(source, results, local_version=None):
    with ZipFile(source) as bundle:
        files = {}
        for entry in bundle.infolist():
            relative_parts = safe_parts(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if kind not in (0, stat.S_IFREG) or len(relative_parts) < 3:
                raise ValueError(f"Expected a regular run file: {entry.filename!r}")
            folded = entry.filename.casefold()
            if folded in files:
                raise ValueError(f"Duplicate archive path: {entry.filename!r}")
            files[folded] = entry

        manifests = [
            entry for entry in files.values()
            if len(safe_parts(entry.filename)) == 3 and entry.filename.endswith("/manifest.json")
        ]
        if len(manifests) != 1:
            raise ValueError("A run archive must contain exactly one top-level manifest.")
        manifest_entry = manifests[0]
        manifest = json.loads(bundle.read(manifest_entry))
        version, run_id = identifier(manifest["version"]), identifier(manifest["run_id"])
        prefix = f"{version}/{run_id}/"
        if manifest_entry.filename != prefix + "manifest.json":
            raise ValueError("Archive paths and the manifest's identity disagree.")
        if manifest.get("status") not in ("complete", "partial", "interrupted", "failed"):
            raise ValueError("The manifest lacks a recognized run status.")
        artifacts = manifest["artifacts"]
        if not isinstance(artifacts, dict):
            raise ValueError("The manifest artifacts must be a path-to-SHA-256 mapping.")
        for relative in artifacts:
            safe_parts(relative)
        expected = {*[prefix + name for name in artifacts], manifest_entry.filename}
        if expected != {entry.filename for entry in files.values()}:
            raise ValueError("The archive entries differ from the manifest.")
        if manifest["status"] == "complete" and "metrics.json" not in artifacts:
            raise ValueError("The completed run is missing metrics.json.")

        version_dir = results / (version if local_version is None else identifier(local_version))
        version_dir.mkdir(parents=True, exist_ok=True)
        destination = version_dir / run_id
        if destination.exists():
            raise FileExistsError(f"Run already exists: {destination}")
        with TemporaryDirectory(prefix=".atml-import-", dir=version_dir) as temporary:
            stage = Path(temporary) / run_id
            stage.mkdir()
            for name, checksum in artifacts.items():
                target = stage.joinpath(*safe_parts(name))
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with bundle.open(prefix + name) as input_file, target.open("xb") as output:
                    while block := input_file.read(1024 * 1024):
                        digest.update(block)
                        output.write(block)
                if digest.hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch for {name!r}.")
            with bundle.open(manifest_entry) as input_file, (stage / "manifest.json").open("xb") as output:
                shutil.copyfileobj(input_file, output)
            if "metrics.json" in artifacts:
                read_metrics(stage)
            if destination.exists():
                raise FileExistsError(f"Run already exists: {destination}")
            stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--version", help="Store the run under this local research version.")
    options = parser.parse_args()
    print(f"Imported {import_archive(options.archive, PROJECT_ROOT / 'results', options.version)}")


if __name__ == "__main__":
    main()
