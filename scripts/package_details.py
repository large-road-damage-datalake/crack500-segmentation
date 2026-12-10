"""Write METADATA.json details and the publication docs of a package from its config.

Runs only for configs with a `details` section, so everything a package says about itself lives in
the config and a rebuild reproduces it. Packages without the section are left to their own scripts.
"""
import json
from pathlib import Path

from enrich_metadata import _infer_country_id_from_split, _build_country_lookup

ORG_URL = "https://github.com/large-road-damage-datalake"
VIEWPOINTS = ("top-down", "wide-view")
NOT_REPORTED = "Not reported"
PUBLICATION_KEYS = ("dataset_doi", "article_doi", "article_title", "journal")


def config_errors(config):
    """Problems that would leave a generated package incomplete or wrong."""
    details = config.get("details") or {}
    links = config.get("links") or {}
    required = {
        "description": config.get("description"),
        "authors": config.get("authors"),
        "license": config.get("license"),
        "links.download": links.get("download"),
        "citations.bibtex": (config.get("citations") or {}).get("bibtex"),
        "details.viewpoint": details.get("viewpoint"),
    }
    errors = [f"{key} is required" for key, value in required.items() if not value]
    unknown = [v for v in details.get("viewpoint") or [] if v not in VIEWPOINTS]
    if unknown:
        errors.append(f"details.viewpoint must be {' or '.join(VIEWPOINTS)}, not {', '.join(map(str, unknown))}")
    return errors


def _countries(config):
    return [c if isinstance(c, dict) else {"name": c} for c in config.get("countries") or []]


def _splits_follow_countries(config):
    lookup = _build_country_lookup(config)
    splits = config.get("splits") or {}
    return bool(splits) and all(_infer_country_id_from_split(name, lookup) for name in splits)


def _apply_metadata(metadata, config):
    details = config["details"]
    metadata["basic_info"].update(
        short_name=details.get("short_name") or config["dataset_id"],
        description=" ".join(str(config["description"]).split()),
    )
    imaging = metadata.setdefault("imaging_setup", {})
    imaging.update(
        camera=details.get("camera") or NOT_REPORTED,
        camera_viewpoint=list(details["viewpoint"]),
        lighting_conditions=details.get("lighting") or NOT_REPORTED,
        capture_height_mm=details.get("capture_height_mm") or NOT_REPORTED,
        geotagged=bool(details.get("geotagged")),
    )
    metadata["links"] = {
        "github": f"{ORG_URL}/{config['dataset_id']}",
        **{key: url for key, url in config["links"].items() if url},
    }

    countries = _countries(config)
    cameras = [{"name": c["name"], "camera": c["camera"]} for c in countries if c.get("camera")]
    if cameras:
        imaging["camera_by_country"] = cameras

    geography = metadata["geographic_coverage"]
    if len(countries) == 1:
        stats = metadata["statistics"]
        geography["countries"] = [{
            "name": countries[0]["name"],
            "image_count": stats["n_images"],
            "annotated_image_count": stats["n_images_with_annotations"],
            "annotation_coverage": round(stats["n_images_with_annotations"] / max(1, stats["n_images"]), 4),
        }]
    elif not any(c.get("files_start_with") for c in countries) and not _splits_follow_countries(config):
        # Without a way to tell images apart by country, only the names are known; a per-country
        # number would make the website offer country tabs that have nothing of their own to show.
        geography["countries"] = [{"name": c["name"]} for c in countries]
        imaging.pop("resolution_by_country", None)
    if details.get("reuses_images_from_other_datasets"):
        geography["count_toward_geography_image_totals"] = False

    for block in metadata.get("annotation_schema", []):
        if details.get("annotation"):
            block["description"] = details["annotation"]
    metadata["quality_assurance"] = {
        "annotation_quality": details.get("quality") or NOT_REPORTED,
        "inter_annotator_agreement": NOT_REPORTED,
        "review_status": NOT_REPORTED,
    }
    publication = details.get("publication") or {}
    metadata["source_publication"] = {key: publication.get(key) or "Not provided" for key in PUBLICATION_KEYS}
    metadata["source_publication"]["year"] = publication.get("year") or config.get("year")
    metadata["citation"] = {"bibtex": str(config["citations"]["bibtex"]).strip()}
    metadata["tags"] = details.get("tags") or ["road-damage", str(config["task_type"]).replace("_", "-")]


def _documents(metadata, config):
    details = config["details"]
    name = metadata["basic_info"]["name"]
    description = metadata["basic_info"]["description"]
    stats = metadata["statistics"]
    links = metadata["links"]
    publication = metadata["source_publication"]
    authors = ", ".join(author["name"] for author in metadata["authors"])
    package_url = f"{ORG_URL}/{config['dataset_id']}"
    classes = list(stats.get("class_distribution") or {})
    task = str(config["task_type"]).replace("_", " ")
    license_text = details.get("license_note") or metadata["license"]

    counts = (
        f"- Task: {task}\n- Images: {stats['n_images']}\n- Annotations: {stats['n_annotations']}\n"
        f"- Classes: {len(classes)} ({', '.join(classes)})"
    )
    notes = details.get("notes") or []
    notes_section = "## Notes\n\n" + "".join(f"- {note}\n" for note in notes) if notes else ""
    sources = [("Download", links.get("download")), ("Homepage", links.get("homepage")), ("Paper", links.get("paper"))]
    source_lines = "".join(f"- {label}: {url}\n" for label, url in sources if url)

    reference = f"{authors} ({publication['year']}). "
    if publication["article_title"] != "Not provided":
        reference += f"{publication['article_title']}."
    else:
        reference += f"{name}."
    if publication["journal"] != "Not provided":
        reference += f" {publication['journal']}."
    if publication["article_doi"] != "Not provided":
        reference += f" doi: {publication['article_doi']}"

    readme = "\n".join(part for part in (
        f"# {name}\n",
        f"## Overview\n\n{description}\n\n{counts}\n",
        notes_section,
        f"## Source Dataset\n\n{source_lines}",
        f"## Authors\n\n{authors}\n",
        f"## License\n\n{license_text}\n",
    ) if part)
    return {
        "README.md": readme,
        "ABSTRACT.md": f"# Abstract\n\n{description}\n",
        "SUMMARY.md": "\n".join(part for part in (f"# Summary\n\n- Dataset: {name}\n{counts}\n", notes_section) if part),
        "CITATION.md": f"# Citation\n\n{reference}\n\n- Package repository: {package_url}\n",
        "CITATION.bib": metadata["citation"]["bibtex"] + "\n",
        "DOWNLOAD.md": f"# Download\n\n{source_lines}- Package repository: {package_url}\n",
        "LICENSE.md": f"# License\n\n{license_text}\n",
    }


def apply_details(config, package_dir):
    package_dir = Path(package_dir)
    path = package_dir / "METADATA.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    _apply_metadata(metadata, config)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for filename, text in _documents(metadata, config).items():
        (package_dir / filename).write_text(text, encoding="utf-8")
