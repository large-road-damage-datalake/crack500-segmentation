"""Per-country analytics for datasets whose countries are told apart by file name, not by split."""
import json
import os
from pathlib import Path

import build_artifacts as artifacts
import loaders
from stats_core import compute_split_stats

# These formats list a split's images from its folder, so the listing can be narrowed by file name.
SUPPORTED_FORMATS = ("png_masks", "yolo", "voc")
INHERITED_SPLIT_KEYS = (
    "class_map",
    "class_exclude",
    "pair_by_sorted_order",
    "min_component_area_px",
    "connected_components",
    "skip_images_without_mask",
)


def prefixes_from_config(config):
    """Country name -> file-name prefixes, from `countries[].files_start_with`."""
    prefixes = {}
    for country in config.get("countries") or []:
        value = country.get("files_start_with") if isinstance(country, dict) else None
        if value:
            prefixes[country["name"]] = tuple([value] if isinstance(value, str) else map(str, value))
    return prefixes


def _compute_splits(config, prefixes):
    """Split statistics over only the files whose names start with one of the prefixes (case-sensitive)."""
    collect = loaders._collect_images
    loaders._collect_images = lambda root: [p for p in collect(root) if os.path.basename(p).startswith(prefixes)]
    try:
        splits = {}
        for name, split_cfg in (config.get("splits") or {"data": config.get("data")}).items():
            inherited = {key: config[key] for key in INHERITED_SPLIT_KEYS if key in config}
            stats = compute_split_stats(config["task_type"], config["format"], inherited | split_cfg)
            if stats["num_images"]:
                splits[name] = stats
        return splits
    finally:
        loaders._collect_images = collect


def build_country_views(config, package_dir, prefixes_by_country):
    """
    Add one analytics view per country to stats/country_views.json. `config` needs resolved paths.
    Returns the summary of each view, keyed by country name.
    """
    if config.get("format") not in SUPPORTED_FORMATS:
        raise ValueError(
            f"files_start_with works for {', '.join(SUPPORTED_FORMATS)}; for other formats, "
            "name the splits after the countries instead"
        )
    views_path = Path(package_dir) / "stats" / "country_views.json"
    if not views_path.is_file():
        raise ValueError("per-country views need at least two countries in the config")
    views = json.loads(views_path.read_text(encoding="utf-8"))
    views["views"] = {"all": views["views"]["all"]}
    views["view_order"] = ["all"]

    summaries = {}
    for view_id, meta in artifacts._build_country_lookup(config).items():
        country = meta["label"]
        if country not in prefixes_by_country:
            continue
        print(f"Country view: {country}")
        splits = _compute_splits(config, prefixes_by_country[country])
        if not splits:
            raise ValueError(f"{country}: no image names start with {', '.join(prefixes_by_country[country])}")
        stats_data = {key: config.get(key) for key in ("dataset_name", "dataset_id", "task_type", "format")}
        stats_data["splits"] = splits
        names = sorted(splits)
        view = artifacts._build_view_payload(view_id, country, names, artifacts._build_scoped_stats_data(stats_data, names))
        artifacts._attach_country_view_assets(
            config, str(package_dir), stats_data, {"views": {view_id: view}, "view_order": [view_id]}, 0, [], None
        )
        views["views"][view_id] = view
        views["view_order"].append(view_id)
        summaries[country] = view["summary"]

    artifacts._write_json(str(views_path), views)
    return summaries


def record_country_counts(package_dir, config, summaries):
    """Replace the country entries in METADATA.json with the measured counts and resolutions."""
    path = Path(package_dir) / "METADATA.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    countries, resolutions = [], []
    for item in config.get("countries") or []:
        name = item["name"] if isinstance(item, dict) else item
        summary = summaries.get(name)
        if summary is None:
            countries.append({"name": name})
            continue
        countries.append({
            "name": name,
            "image_count": summary["num_images"],
            "annotated_image_count": summary["num_images_with_annotations"],
            "annotation_coverage": round(summary["annotation_coverage"], 4),
        })
        resolutions.append({
            "name": name,
            "resolutions": summary["resolutions"],
            "resolution_details": summary["resolution_details"],
        })
    metadata["geographic_coverage"]["countries"] = countries
    metadata.setdefault("imaging_setup", {})["resolution_by_country"] = resolutions
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
