#!/usr/bin/env python3
"""Checks a contributed package must pass before it can be published.

Needs only the package folder, as a reviewer or CI sees it: neither the dataset nor
stats/stats.json. Reads the package and never changes it.

Usage: python submission_checks.py --package <dir>
"""
import argparse
import json
import re
from pathlib import Path

from package_details import ORG_URL, VIEWPOINTS
from validate_dataset_package import validate_dataset_package

PACKAGE_FILES = (
    "METADATA.json", "README.md", "ABSTRACT.md", "SUMMARY.md",
    "CITATION.bib", "CITATION.md", "DOWNLOAD.md", "LICENSE.md",
)
PACKAGE_DIRS = {
    "stats": {".json"},
    "visualizations": {".json", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".xml", ".txt"},
}
# Publishing takes these from the official template, so a submission's own copies are never used.
OFFICIAL = (".git", ".gitignore", "config.example.yaml", "create_venv.sh", "requirements.txt", "scripts", "src")
# Local build products that the template's .gitignore keeps out of a repository.
LOCAL_ONLY = re.compile(r"^(stats/stats\.json|local\.env|config\.yaml|(stats|visualizations)/[^/]+\.png)$")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MAX_FILE_MB = 10
MAX_PACKAGE_MB = 60
MAX_FILES = 1000

DATASET_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
LOCAL_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]+(?=[^\s\"<>])|(?<![\w.])/(home|Users)/[^/\s\"<>]+/")
PLACEHOLDER = re.compile(
    r"\[(?:[A-Z]+(?:_[A-Z]+)+|FORMAT)\]|Dataset Display Name|Your Dataset Name|Author Name|"
    r"Short package description|dataset-unique-id|dataset_unique_id|unique-dataset-id|"
    r"large-road-damage-datalake/dataset-id|example_class|example\.com|"
    r"Replace (?:this|with:|with annotation|with class|with how)"
)


def publishable_files(package_dir):
    """Files that publishing would take from the submission, and the reasons to refuse any other."""
    package_dir = Path(package_dir)
    files, errors = [], []
    for path in sorted(package_dir.rglob("*")):
        parts = path.relative_to(package_dir).parts
        name = "/".join(parts)
        if parts[0] in OFFICIAL or "__pycache__" in parts or parts[-1] in (".DS_Store", "Thumbs.db"):
            continue
        if path.is_symlink():
            errors.append(f"{name}: links to other files are not allowed")
        elif path.is_dir() or LOCAL_ONLY.match(name) or parts[-1] == ".gitkeep":
            continue
        elif name in PACKAGE_FILES or (len(parts) > 1 and path.suffix.lower() in PACKAGE_DIRS.get(parts[0], ())):
            files.append(path)
        else:
            errors.append(f"{name}: not part of a package (do not add dataset files or other extras)")

    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        if size > MAX_FILE_MB * 1024 * 1024:
            errors.append(f"{path.relative_to(package_dir).as_posix()}: larger than {MAX_FILE_MB} MB")
    if total > MAX_PACKAGE_MB * 1024 * 1024:
        errors.append(f"package is larger than {MAX_PACKAGE_MB} MB")
    if len(files) > MAX_FILES:
        errors.append(f"package has more than {MAX_FILES} files")
    return files, errors


def _strings(value):
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        if isinstance(value, str):
            yield value
        return
    for item in value:
        yield from _strings(item)


def _content_errors(package_dir, files):
    errors = []
    for path in files:
        if path.suffix.lower() in IMAGE_TYPES:
            continue
        name = path.relative_to(package_dir).as_posix()
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        values = [text]
        if path.suffix == ".json":
            try:
                data = json.loads(text)
            except ValueError:
                errors.append(f"{name}: not valid JSON")
                continue
            values = list(_strings(data))
            if path.name == "samples_manifest.json":
                sources = [str(s.get("source") or "") for s in data.get("samples", [])]
                if any("/" in s or "\\" in s for s in sources):
                    errors.append(f"{name}: sample sources must be file names without folders")

        if any(LOCAL_PATH.search(value) for value in values):
            errors.append(f"{name}: contains a folder path from your computer")
        if name in PACKAGE_FILES:
            found = sorted({match.group(0) for value in values for match in PLACEHOLDER.finditer(value)})
            if found:
                errors.append(f"{name}: still has template text: {', '.join(found[:4])}")
    return errors


def _metadata_errors(package_dir, metadata):
    errors = []
    dataset_id = str(metadata.get("basic_info", {}).get("id", ""))
    if not DATASET_ID.match(dataset_id):
        errors.append(f"dataset_id '{dataset_id}' must be lowercase words joined by hyphens")
    elif package_dir.name != dataset_id:
        errors.append(f"the package folder must be named '{dataset_id}', not '{package_dir.name}'")

    links = metadata.get("links", {})
    if links.get("github") != f"{ORG_URL}/{dataset_id}":
        errors.append(f"links.github must be {ORG_URL}/{dataset_id}")
    # The website turns these into clickable links.
    errors += [f"links.{key} must be a web address" for key, url in links.items()
               if not str(url).startswith(("https://", "http://"))]
    if str(links.get("download", "")).startswith(f"{ORG_URL}/{dataset_id}"):
        errors.append("links.download must point to where the dataset itself can be downloaded")

    views = metadata.get("imaging_setup", {}).get("camera_viewpoint") or []
    if not views or any(view not in VIEWPOINTS for view in views):
        errors.append(f"camera viewpoint must be {' or '.join(VIEWPOINTS)}, not {views}")
    authors = metadata.get("authors") or []
    if not authors or not all(isinstance(a, dict) and a.get("name") for a in authors):
        errors.append("every author needs a name")
    if not metadata.get("statistics", {}).get("n_images"):
        errors.append("the package counts no images")

    manifest = package_dir / "visualizations" / "samples" / "samples_manifest.json"
    if manifest.is_file():
        samples = json.loads(manifest.read_text(encoding="utf-8-sig")).get("samples", [])
        if not samples or not all((manifest.parent / str(s.get("file"))).is_file() for s in samples):
            errors.append("sample images are missing from visualizations/samples")
    return errors


def check_submission(package_dir):
    """Return what stops a package from being published; an empty list means it passes."""
    package_dir = Path(package_dir).resolve()
    files, errors = publishable_files(package_dir)
    errors += _content_errors(package_dir, files)

    _, missing_files, missing_fields = validate_dataset_package(str(package_dir))
    errors += [f"missing file: {name}" for name in missing_files if name != "stats/stats.json"]
    errors += [f"METADATA.json: {field}" for field in missing_fields]

    metadata_path = package_dir / "METADATA.json"
    if metadata_path in files:
        try:
            errors += _metadata_errors(package_dir, json.loads(metadata_path.read_text(encoding="utf-8-sig")))
        except (ValueError, AttributeError, TypeError) as error:
            errors.append(f"METADATA.json cannot be read: {error}")
    return errors


def print_submission_report(package_dir):
    errors = check_submission(package_dir)
    if not errors:
        print("✓ Submission checks passed")
        return True
    print("❌ Submission checks failed")
    for error in errors[:25]:
        print(f"   - {error}")
    if len(errors) > 25:
        print(f"   ... and {len(errors) - 25} more")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, help="Path to the dataset package")
    raise SystemExit(0 if print_submission_report(parser.parse_args().package) else 1)
