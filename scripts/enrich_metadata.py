#!/usr/bin/env python3
"""
Metadata Enricher
Auto-fills METADATA.json with computed statistics.
This ensures METADATA.json is always up-to-date with the actual dataset.
"""

import copy
import json
import yaml
import os
import re
import unicodedata
from pathlib import Path
from task_classification import resolve_task_classification
from taxonomy_registry import registry_roles


_GENERIC_CONTEXT_CANONICALS = {
    'context.object_fixed',
    'context.object_mobile',
    'context.street_inventory',
}

_ROLE_TO_SEMANTIC_ROLE = {
    'damage_target': 'damage',
    'positive': 'damage',
    'repair': 'repair',
    'context': 'road_feature',
    'negative': 'absence',
    'background': 'none',
    'ignore': 'none',
    'unknown': 'unknown',
    'code_legacy': 'unknown',
}

_ROLE_TO_TRAINING_ROLE = {
    'damage_target': 'target',
    'positive': 'target',
    'repair': 'context',
    'context': 'context',
    'negative': 'negative',
    'background': 'background',
    'ignore': 'ignore',
    'unknown': 'ignore',
    'code_legacy': 'ignore',
}


def _derive_semantic_role(role, canonical_name=''):
    roles = registry_roles(canonical_name)
    if roles and roles[0]:
        return roles[0]
    role_norm = str(role or '').strip().lower()
    canonical = str(canonical_name or '').strip().lower()
    if role_norm in _ROLE_TO_SEMANTIC_ROLE:
        return _ROLE_TO_SEMANTIC_ROLE[role_norm]
    if canonical == 'background':
        return 'none'
    if canonical in {'ignore', 'unlabeled', 'class.ignore', 'class.unlabeled'}:
        return 'none'
    if canonical.startswith('unknown.'):
        return 'unknown'
    if canonical.startswith('class.negative'):
        return 'absence'
    if canonical.startswith('context.'):
        return 'road_feature'
    if canonical.startswith('repair.') or canonical.startswith('patch.'):
        return 'repair'
    if canonical.startswith('crack') or canonical.startswith('pothole') or canonical.startswith('damage.'):
        return 'damage'
    return 'unknown'


def _derive_training_role(role, canonical_name=''):
    roles = registry_roles(canonical_name)
    if roles and roles[1]:
        return roles[1]
    role_norm = str(role or '').strip().lower()
    canonical = str(canonical_name or '').strip().lower()
    if role_norm in _ROLE_TO_TRAINING_ROLE:
        return _ROLE_TO_TRAINING_ROLE[role_norm]
    if canonical == 'background':
        return 'background'
    if canonical in {'ignore', 'unlabeled', 'class.ignore', 'class.unlabeled'}:
        return 'ignore'
    if canonical.startswith('unknown.'):
        return 'ignore'
    if canonical.startswith('class.negative'):
        return 'negative'
    if canonical.startswith('context.'):
        return 'context'
    if canonical.startswith('repair.') or canonical.startswith('patch.'):
        return 'context'
    if canonical.startswith('crack') or canonical.startswith('pothole') or canonical.startswith('damage.'):
        return 'target'
    return 'ignore'


def _slugify_token(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def _country_aliases(country_name):
    base = _slugify_token(country_name)
    aliases = {base, base.replace("_", "")}
    parts = [p for p in base.split("_") if p]
    if parts:
        aliases.add(parts[0])
        aliases.add(parts[-1])
    if len(parts) >= 2:
        aliases.add("_".join(parts[:2]))
    return {a for a in aliases if a}


def _build_country_lookup(config):
    lookup = {}
    countries = config.get('countries', []) if isinstance(config, dict) else []
    for item in countries or []:
        if isinstance(item, dict):
            name = str(item.get('name', '')).strip()
        else:
            name = str(item).strip()
        if not name:
            continue
        cid = _slugify_token(name)
        if not cid:
            continue
        aliases = _country_aliases(name)
        if isinstance(item, dict):
            extra_aliases = item.get('aliases', [])
            if isinstance(extra_aliases, list):
                aliases.update(_slugify_token(v) for v in extra_aliases if str(v).strip())
        lookup[cid] = {
            'id': cid,
            'label': name,
            'aliases': {a for a in aliases if a},
        }
    return lookup


def _infer_country_id_from_split(split_name, country_lookup):
    split_slug = _slugify_token(split_name)
    if not split_slug:
        return None

    best_country = None
    best_len = -1
    for cid, meta in country_lookup.items():
        for alias in meta.get('aliases', []):
            if not alias:
                continue
            if re.search(rf"(^|_){re.escape(alias)}(_|$)", split_slug):
                if len(alias) > best_len:
                    best_country = cid
                    best_len = len(alias)
    if best_country:
        return best_country

    parts = [p for p in split_slug.split('_') if p]
    if len(parts) >= 2 and parts[-1] in {'train', 'test', 'val', 'valid', 'validation', 'dev'}:
        return "_".join(parts[:-1])
    if len(country_lookup) == 1:
        return next(iter(country_lookup.keys()))
    return split_slug


def _normalized_label(value):
    return _slugify_token(value).replace('_', '')


def _is_negative_class_label(name):
    n = _normalized_label(name)
    negative_tokens = (
        'non',
        'nocrack',
        'negative',
        'normal',
        'background',
        'bg',
        'intact',
        'healthy',
    )
    return any(tok in n for tok in negative_tokens)


def _display_label(name):
    text = str(name or '').strip().replace('_', ' ').replace('-', ' ').replace('.', ' ')
    text = ' '.join(text.split())
    if not text:
        return 'Unknown'
    return ' '.join(w.capitalize() for w in text.split())


def _norm_label_key(value):
    text = unicodedata.normalize('NFKC', str(value or ''))
    text = text.strip().lower()
    text = text.replace('&', ' and ')
    text = re.sub(r'[_\-/]+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]+', ' ', text)
    return ' '.join(text.split())


def _is_code_label(name):
    token = re.sub(r'\s+', '', str(name or ''))
    return bool(re.match(r'^[A-Za-z]+[0-9][A-Za-z0-9]*$', token))


def _load_taxonomy_registry():
    registry_path = Path(__file__).with_name('label_taxonomy_registry.json')
    if not registry_path.exists():
        return {'version': 'unknown', 'canonical_classes': []}

    try:
        with registry_path.open('r', encoding='utf-8-sig') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {'version': 'unknown', 'canonical_classes': []}
        if not isinstance(data.get('canonical_classes'), list):
            data['canonical_classes'] = []
        data.setdefault('version', 'unknown')
        return data
    except Exception:
        return {'version': 'unknown', 'canonical_classes': []}


def _build_taxonomy_lookup(registry):
    alias_lookup = {}
    canonical_by_name = {}

    for item in registry.get('canonical_classes', []) or []:
        if not isinstance(item, dict):
            continue
        canonical = str(item.get('canonical_name', '')).strip()
        if not canonical:
            continue

        canonical_by_name[canonical] = item
        variants = []
        variants.extend(item.get('aliases', []) or [])
        variants.append(item.get('display_name', ''))
        variants.append(canonical)
        variants.append(canonical.replace('.', ' '))
        variants.append(canonical.replace('.', '_'))

        for variant in variants:
            key = _norm_label_key(variant)
            if key and key not in alias_lookup:
                alias_lookup[key] = canonical

    return alias_lookup, canonical_by_name


def _normalize_codebook(codebook):
    if not isinstance(codebook, dict):
        return {}

    out = {}
    for key, value in codebook.items():
        nk = _norm_label_key(key)
        if nk:
            out[nk] = value
    return out


def _normalize_mapping_overrides(registry):
    overrides = registry.get('mapping_overrides', []) if isinstance(registry, dict) else []
    if not isinstance(overrides, list):
        return {}

    out = {}
    for item in overrides:
        if not isinstance(item, dict):
            continue

        source_label = str(item.get('source_label', '')).strip()
        canonical_name = str(item.get('canonical_name', '')).strip()
        if not source_label or not canonical_name:
            continue

        key = _norm_label_key(source_label)
        if not key:
            continue

        dataset_id = str(item.get('source_dataset_id', '*') or '*').strip() or '*'
        rec = {
            'canonical_name': canonical_name,
            'source_dataset_id': dataset_id,
            'resolved_attributes': item.get('resolved_attributes', {}),
            'mapping_type': str(item.get('mapping_type', '')).strip() or 'normalized',
            'mapping_confidence': str(item.get('mapping_confidence', '')).strip() or 'medium',
            'mapping_note': str(item.get('mapping_note', '')).strip(),
            'mapping_status': str(item.get('status', '') or item.get('mapping_status', '')).strip(),
        }
        out.setdefault(key, []).append(rec)

    return out


def _select_mapping_override(source_name, dataset_id, mapping_override_lookup):
    if not isinstance(mapping_override_lookup, dict) or not mapping_override_lookup:
        return None

    key = _norm_label_key(source_name)
    if not key:
        return None

    candidates = mapping_override_lookup.get(key, [])
    if not candidates:
        return None

    dsid = str(dataset_id or '').strip().lower()

    if dsid:
        for item in candidates:
            src = str(item.get('source_dataset_id', '')).strip().lower()
            if src and src == dsid:
                return item

    for item in candidates:
        src = str(item.get('source_dataset_id', '')).strip()
        if src in {'*', ''}:
            return item

    return candidates[0]


def _description_candidates(description):
    text = str(description or '').strip()
    if not text:
        return []

    raw = unicodedata.normalize('NFKC', text)
    parts = re.split(r'[;|]', raw)
    candidates = set()

    for part in parts:
        s = str(part).strip()
        if not s:
            continue
        s = re.sub(r'^[A-Za-z0-9_\-]+\s+class\s*:\s*', '', s, flags=re.IGNORECASE)
        candidates.add(_norm_label_key(s))

        core = re.sub(r'\(.*?\)', '', s).strip()
        if core:
            candidates.add(_norm_label_key(core))

        for sub in re.split(r'[,/]+', s):
            sub = sub.strip()
            if sub:
                candidates.add(_norm_label_key(sub))

    return [c for c in candidates if c]


def _lookup_registry_match(label, alias_lookup):
    key = _norm_label_key(label)
    if not key:
        return None
    return alias_lookup.get(key)


def _resolve_from_description(description, alias_lookup):
    matches = set()
    for cand in _description_candidates(description):
        canonical = alias_lookup.get(cand)
        if canonical:
            matches.add(canonical)

    if len(matches) == 1:
        return next(iter(matches))
    return None


def _resolve_codebook_mapping(label, codebook_norm):
    key = _norm_label_key(label)
    if not key:
        return None
    return codebook_norm.get(key)


def _specialize_generic_context_mapping(canonical_name, source_name, canonical_info):
    """Record a source label on a generic context class without changing the class itself."""
    canonical = str(canonical_name or '').strip()
    source = str(source_name or '').strip()
    if not source or canonical not in _GENERIC_CONTEXT_CANONICALS:
        return canonical, canonical_info, False

    info = dict(canonical_info or {})
    aliases = [str(a).strip() for a in (info.get('aliases') or []) if str(a).strip()]
    if source not in aliases:
        aliases.append(source)
    info['aliases'] = aliases
    return canonical, info, False


def _infer_taxonomy_from_source_label(source_name):
    source = str(source_name or '').strip()
    if not source:
        return None

    norm = _norm_label_key(source)
    slug = _slugify_token(source) or 'label'
    display = _display_label(source)

    if _is_negative_class_label(source):
        return {
            'canonical_name': 'class.negative',
            'display_name': display,
            'damage_family': None,
            'damage_subtype': 'negative',
            'role': 'negative',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if 'sealed' in norm:
        return {
            'canonical_name': 'crack.sealed',
            'display_name': display,
            'damage_family': 'crack_sealing',
            'damage_subtype': 'sealed',
            'role': 'repair',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if any(tok in norm for tok in ('patch', 'repair')):
        return {
            'canonical_name': 'repair.general',
            'display_name': display,
            'damage_family': 'patch_repair',
            'damage_subtype': 'generic',
            'role': 'repair',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if 'pothole' in norm:
        return {
            'canonical_name': 'pothole',
            'display_name': display,
            'damage_family': 'pothole',
            'damage_subtype': 'generic',
            'role': 'damage_target',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if 'crack' in norm:
        subtype = 'generic'
        for token, mapped in (
            ('alligator', 'alligator'),
            ('longitudinal', 'longitudinal'),
            ('transverse', 'transverse'),
            ('diagonal', 'diagonal'),
            ('block', 'block'),
            ('reflective', 'reflective'),
        ):
            if token in norm:
                subtype = mapped
                break
        canonical = 'crack' if subtype == 'generic' else f'crack.{subtype}'
        return {
            'canonical_name': canonical,
            'display_name': display,
            'damage_family': 'crack',
            'damage_subtype': subtype,
            'role': 'damage_target',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if any(tok in norm for tok in ('damage', 'defect', 'distress', 'rut', 'ravel', 'depression', 'bleeding')):
        return {
            'canonical_name': f'damage.{slug}',
            'display_name': display,
            'damage_family': 'surface_distress',
            'damage_subtype': slug,
            'role': 'damage_target',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    if any(tok in norm for tok in ('manhole', 'cover', 'drain', 'curb', 'marking', 'vegetation', 'joint', 'pole', 'sign')):
        return {
            'canonical_name': f'context.{slug}',
            'display_name': display,
            'damage_family': 'context_non_damage',
            'damage_subtype': slug,
            'role': 'context',
            'aliases': [source],
            'qualifiers': [],
            'taxonomy_source': 'heuristic',
            'taxonomy_unresolved': False,
        }

    return None


def _build_resolved_entry(canonical_name, canonical_info, taxonomy_source):
    canonical_info = canonical_info or {}
    display_name = str(canonical_info.get('display_name') or _display_label(canonical_name))
    # Only damage targets have a family; anything else, or an unknown class, has none.
    damage_family = canonical_info.get('damage_family') or None
    role = str(canonical_info.get('role') or 'unknown')
    semantic_role = str(canonical_info.get('semantic_role') or _derive_semantic_role(role, canonical_name))
    training_role = str(canonical_info.get('training_role') or _derive_training_role(role, canonical_name))
    class_status = str(canonical_info.get('status') or ('provisional' if role in {'unknown', 'code_legacy'} else 'stable'))

    aliases = [str(a).strip() for a in (canonical_info.get('aliases') or []) if str(a).strip()]
    subtype = canonical_info.get('damage_subtype')
    qualifiers = canonical_info.get('qualifiers', [])
    if not isinstance(qualifiers, list):
        qualifiers = []

    resolved = {
        'canonical_name': canonical_name,
        'display_name': display_name,
        'damage_family': damage_family,
        'damage_subtype': str(subtype).strip() if subtype is not None else '',
        'role': role,
        'semantic_role': semantic_role,
        'training_role': training_role,
        'status': class_status,
        'aliases': aliases,
        'qualifiers': [str(q).strip() for q in qualifiers if str(q).strip()],
        'taxonomy_source': taxonomy_source,
        'taxonomy_unresolved': role in {'unknown', 'code_legacy'},
    }
    if canonical_info.get('description'):
        resolved['description'] = str(canonical_info['description'])

    resolved_attrs = canonical_info.get('resolved_attributes')
    if isinstance(resolved_attrs, dict) and resolved_attrs:
        resolved['resolved_attributes'] = resolved_attrs

    for field in ('mapping_type', 'mapping_confidence', 'mapping_note', 'mapping_status'):
        val = str(canonical_info.get(field, '')).strip()
        if val:
            resolved[field] = val

    return resolved


def _resolve_taxonomy_for_label(
    name,
    description,
    codebook_norm,
    alias_lookup,
    canonical_by_name,
    mapping_override_lookup=None,
    dataset_id='',
):
    source_name = str(name or '').strip()

    codebook_value = _resolve_codebook_mapping(source_name, codebook_norm)
    if codebook_value is not None:
        if isinstance(codebook_value, str):
            canonical_name = codebook_value.strip()
            info = canonical_by_name.get(canonical_name, {})
            canonical_name, info, specialized = _specialize_generic_context_mapping(
                canonical_name,
                source_name,
                info,
            )
            if not info:
                info = {
                    'display_name': _display_label(canonical_name),
                    'damage_family': None,
                    'role': 'unknown',
                    'aliases': [source_name],
                }
            resolved = _build_resolved_entry(
                canonical_name,
                info,
                'codebook_specialized' if specialized else 'codebook',
            )
            resolved.setdefault('mapping_type', 'codebook')
            resolved.setdefault('mapping_confidence', 'high')
            return resolved

        if isinstance(codebook_value, dict):
            canonical_name = str(codebook_value.get('canonical_name', '')).strip()
            base = dict(canonical_by_name.get(canonical_name, {})) if canonical_name else {}
            # A codebook chooses the canonical class; the registry owns how that class is described.
            merged = {**codebook_value, **base} if base else dict(codebook_value)
            for field in ('mapping_type', 'mapping_confidence', 'mapping_note', 'mapping_status'):
                if field in codebook_value:
                    merged[field] = codebook_value[field]
            canonical = canonical_name or str(merged.get('canonical_name', '')).strip()
            if not canonical:
                canonical = f"unknown.{_slugify_token(source_name) or 'label'}"
            merged.setdefault('display_name', _display_label(source_name))
            merged.setdefault('aliases', [source_name])
            merged.setdefault('mapping_type', 'codebook')
            merged.setdefault('mapping_confidence', 'high')
            return _build_resolved_entry(canonical, merged, 'codebook')

    override = _select_mapping_override(source_name, dataset_id, mapping_override_lookup)
    if override is not None:
        canonical_name = str(override.get('canonical_name', '')).strip()
        info = canonical_by_name.get(canonical_name, {})
        canonical_name, info, specialized = _specialize_generic_context_mapping(
            canonical_name,
            source_name,
            info,
        )
        if not info:
            info = {
                'display_name': _display_label(canonical_name),
                'damage_family': None,
                'role': 'unknown',
                'aliases': [source_name],
            }
        resolved = _build_resolved_entry(
            canonical_name,
            info,
            'registry_override_specialized' if specialized else 'registry_override',
        )
        attrs = override.get('resolved_attributes')
        if isinstance(attrs, dict) and attrs:
            resolved['resolved_attributes'] = attrs
        resolved['mapping_type'] = str(override.get('mapping_type') or 'normalized')
        resolved['mapping_confidence'] = str(override.get('mapping_confidence') or 'medium')
        mapping_note = str(override.get('mapping_note', '')).strip()
        if mapping_note:
            resolved['mapping_note'] = mapping_note
        mapping_status = str(override.get('mapping_status', '')).strip()
        if mapping_status:
            resolved['mapping_status'] = mapping_status
        return resolved

    canonical_name = _lookup_registry_match(source_name, alias_lookup)
    if canonical_name:
        return _build_resolved_entry(canonical_name, canonical_by_name.get(canonical_name, {}), 'registry')

    if _is_code_label(source_name):
        desc_match = _resolve_from_description(description, alias_lookup)
        if desc_match:
            resolved = _build_resolved_entry(desc_match, canonical_by_name.get(desc_match, {}), 'description')
            resolved.setdefault('mapping_type', 'inferred')
            resolved.setdefault('mapping_confidence', 'medium')
            resolved.setdefault('mapping_note', 'Resolved from class description text')
            return resolved

        fallback_code = _slugify_token(source_name)
        return {
            'canonical_name': f"code.{fallback_code or 'unknown'}",
            'display_name': _display_label(source_name),
            'damage_family': None,
            'damage_subtype': '',
            'role': 'code_legacy',
            'semantic_role': 'unknown',
            'training_role': 'ignore',
            'status': 'dataset_specific',
            'aliases': [source_name],
            'qualifiers': [],
            'taxonomy_source': 'fallback_code',
            'taxonomy_unresolved': True,
            'mapping_type': 'lossy',
            'mapping_confidence': 'low',
            'mapping_note': 'Unresolved opaque code label; dataset codebook required',
            'mapping_status': 'draft',
        }

    heuristic = _infer_taxonomy_from_source_label(source_name)
    if heuristic is not None:
        role = str(heuristic.get('role', '')).strip()
        canonical = str(heuristic.get('canonical_name', '')).strip()
        heuristic.setdefault('semantic_role', _derive_semantic_role(role, canonical))
        heuristic.setdefault('training_role', _derive_training_role(role, canonical))
        heuristic.setdefault('status', 'provisional')
        heuristic.setdefault('mapping_type', 'inferred')
        heuristic.setdefault('mapping_confidence', 'medium')
        return heuristic

    return {
        'canonical_name': f"unknown.{_slugify_token(source_name) or 'label'}",
        'display_name': _display_label(source_name),
        'damage_family': None,
        'damage_subtype': '',
        'role': 'unknown',
        'semantic_role': 'unknown',
        'training_role': 'ignore',
        'status': 'dataset_specific',
        'aliases': [source_name],
        'qualifiers': [],
        'taxonomy_source': 'fallback_unknown',
        'taxonomy_unresolved': True,
        'mapping_type': 'lossy',
        'mapping_confidence': 'low',
        'mapping_note': 'No deterministic alias or codebook mapping found',
        'mapping_status': 'draft',
    }


def _merge_aliases(*alias_sources):
    out = []
    seen = set()
    for source in alias_sources:
        vals = source if isinstance(source, list) else [source]
        for v in vals:
            s = str(v).strip()
            if not s:
                continue
            key = _norm_label_key(s)
            if key and key not in seen:
                seen.add(key)
                out.append(s)
    return out


def _extract_class_records(metadata, class_distribution):
    records = []
    seen = set()

    schemas = metadata.get('annotation_schema', [])
    if isinstance(schemas, list):
        for schema in schemas:
            classes = schema.get('classes', []) if isinstance(schema, dict) else []
            if not isinstance(classes, list):
                continue
            for cls in classes:
                if not isinstance(cls, dict):
                    continue
                name = str(cls.get('name', '')).strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                records.append(
                    {
                        'name': name,
                        'entry': cls,
                        'description': str(cls.get('description', '')).strip(),
                    }
                )

    for cls_name in (class_distribution or {}).keys():
        name = str(cls_name).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        records.append(
            {
                'name': name,
                'entry': {},
                'description': '',
            }
        )

    return records


def _normalize_class_taxonomy(metadata, class_distribution, config):
    records = _extract_class_records(metadata, class_distribution)
    if not records:
        metadata['class_taxonomy'] = {
            'version': str(_load_taxonomy_registry().get('version', 'unknown')),
            'classes': [],
            'damage_types': [],
            'unresolved_labels': [],
        }
        return []

    count_by_name = {str(k): int(v) for k, v in (class_distribution or {}).items()}
    schemas = metadata.get('annotation_schema')
    if not isinstance(schemas, list):
        schemas = []
        metadata['annotation_schema'] = schemas

    primary_schema = None
    for schema in schemas:
        if isinstance(schema, dict) and isinstance(schema.get('classes'), list):
            primary_schema = schema
            break
    if primary_schema is None:
        task = str((config or {}).get('task_type') or '').strip().lower()
        primary_schema = {
            'type': {'object_detection': 'bounding_box', 'segmentation': 'segmentation_mask'}.get(task, 'classification'),
            'description': 'Auto-generated class schema from observed labels.',
            'classes': [],
        }
        schemas.append(primary_schema)

    existing_classes = primary_schema.get('classes', [])
    if not isinstance(existing_classes, list):
        existing_classes = []
    existing_by_name = {}
    used_ids = set()
    for entry in existing_classes:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get('name', '')).strip()
        if name and name not in existing_by_name:
            existing_by_name[name] = entry
        try:
            used_ids.add(int(entry.get('id')))
        except Exception:
            pass

    registry = _load_taxonomy_registry()
    alias_lookup, canonical_by_name = _build_taxonomy_lookup(registry)
    mapping_override_lookup = _normalize_mapping_overrides(registry)
    dataset_id = str((config or {}).get('dataset_id', '') if isinstance(config, dict) else '').strip()
    codebook = config.get('label_codebook', {}) if isinstance(config, dict) else {}
    if not codebook:
        registry_codebook = (registry.get('dataset_codebooks') or {}).get(dataset_id) or {}
        codebook = registry_codebook.get('mappings') or {}
    codebook_norm = _normalize_codebook(codebook)

    normalized = []
    taxonomy_records = []
    next_id = 1
    unresolved_labels = []

    for record in records:
        name = record['name']
        while next_id in used_ids:
            next_id += 1

        src = existing_by_name.get(name, {})
        fallback_id = src.get('id', next_id)
        try:
            class_id = int(fallback_id)
        except Exception:
            class_id = next_id

        resolved = _resolve_taxonomy_for_label(
            name=name,
            description=record.get('description') or src.get('description') or '',
            codebook_norm=codebook_norm,
            alias_lookup=alias_lookup,
            canonical_by_name=canonical_by_name,
            mapping_override_lookup=mapping_override_lookup,
            dataset_id=dataset_id,
        )

        entry = dict(src)
        for field in (
            'display_name',
            'damage_family',
            'damage_type',
            'damage_subtype',
            'qualifiers',
            'role',
            'semantic_role',
            'training_role',
            'status',
            'is_damage_target',
            'taxonomy_source',
            'taxonomy_unresolved',
            'mapping_type',
            'mapping_confidence',
            'mapping_note',
            'mapping_status',
            'resolved_attributes',
            'aliases',
        ):
            entry.pop(field, None)

        canonical_name = str(resolved.get('canonical_name') or src.get('canonical_name') or _slugify_token(name))
        display_name = str(resolved.get('display_name') or src.get('display_name') or _display_label(name))
        damage_family = (
            resolved.get('damage_family')
            or src.get('damage_family')
            or src.get('damage_type')
            or None
        )
        damage_subtype = str(resolved.get('damage_subtype') or src.get('damage_subtype') or '').strip()
        role = str(resolved.get('role') or src.get('role') or 'unknown')
        semantic_role = str(
            resolved.get('semantic_role')
            or src.get('semantic_role')
            or _derive_semantic_role(role, canonical_name)
        )
        training_role = str(
            resolved.get('training_role')
            or src.get('training_role')
            or _derive_training_role(role, canonical_name)
        )
        class_status = str(
            resolved.get('status')
            or src.get('status')
            or ('provisional' if role in {'unknown', 'code_legacy'} else 'stable')
        )
        taxonomy_source = str(resolved.get('taxonomy_source') or src.get('taxonomy_source') or 'fallback_unknown')
        taxonomy_unresolved = bool(resolved.get('taxonomy_unresolved', src.get('taxonomy_unresolved', False)))
        aliases = _merge_aliases(src.get('aliases', []), resolved.get('aliases', []), [name])
        is_damage_target = bool(
            (semantic_role == 'damage' and training_role == 'target') or role == 'damage_target'
        )

        entry['id'] = class_id
        entry['name'] = name
        entry['canonical_name'] = canonical_name

        if record.get('description') and not entry.get('description'):
            entry['description'] = record.get('description')

        if name in count_by_name:
            entry['instances'] = int(count_by_name.get(name, 0))

        if taxonomy_unresolved:
            unresolved_labels.append(name)

        taxonomy_record = {
            'canonical_name': canonical_name,
            'display_name': display_name,
            'damage_family': damage_family,
            'role': role,
            'semantic_role': semantic_role,
            'training_role': training_role,
            'status': class_status,
            'is_damage_target': is_damage_target,
            'aliases': aliases,
            'source_label': name,
            'taxonomy_source': taxonomy_source,
            'taxonomy_unresolved': taxonomy_unresolved,
        }
        if damage_subtype:
            taxonomy_record['damage_subtype'] = damage_subtype
        if resolved.get('description'):
            taxonomy_record['description'] = resolved['description']
        resolved_attrs = resolved.get('resolved_attributes')
        if isinstance(resolved_attrs, dict) and resolved_attrs:
            taxonomy_record['resolved_attributes'] = resolved_attrs
        mapping_type = str(resolved.get('mapping_type', '')).strip()
        if mapping_type:
            taxonomy_record['mapping_type'] = mapping_type
        mapping_confidence = str(resolved.get('mapping_confidence', '')).strip()
        if mapping_confidence:
            taxonomy_record['mapping_confidence'] = mapping_confidence
        mapping_note = str(resolved.get('mapping_note', '')).strip()
        if mapping_note:
            taxonomy_record['mapping_note'] = mapping_note
        mapping_status = str(resolved.get('mapping_status', '')).strip()
        if mapping_status:
            taxonomy_record['mapping_status'] = mapping_status
        taxonomy_records.append(taxonomy_record)

        normalized.append(entry)
        used_ids.add(class_id)
        next_id += 1

    primary_schema['classes'] = normalized

    damage_types = []
    taxonomy_agg = {}
    for cls in taxonomy_records:
        role = str(cls.get('role', '')).strip().lower()
        semantic_role = str(cls.get('semantic_role', '')).strip().lower()
        training_role = str(cls.get('training_role', '')).strip().lower()
        fam = str(cls.get('damage_family') or '').strip()
        if (
            ((semantic_role == 'damage' and training_role == 'target') or role == 'damage_target')
            and fam
            and fam not in damage_types
            and fam != 'unknown'
        ):
            damage_types.append(fam)

        canonical = str(cls.get('canonical_name', '')).strip()
        if not canonical:
            continue
        agg = taxonomy_agg.setdefault(
            canonical,
            {
                'canonical_name': canonical,
                'display_name': cls.get('display_name'),
                'damage_family': fam or None,
                'damage_subtype': cls.get('damage_subtype', ''),
                'role': cls.get('role'),
                'semantic_role': cls.get('semantic_role'),
                'training_role': cls.get('training_role'),
                'status': cls.get('status'),
                'is_damage_target': bool(cls.get('is_damage_target')),
                'aliases': [],
                'source_labels': [],
                'taxonomy_source': cls.get('taxonomy_source', ''),
                'taxonomy_unresolved': bool(cls.get('taxonomy_unresolved', False)),
            },
        )
        if not agg.get('display_name') and cls.get('display_name'):
            agg['display_name'] = cls.get('display_name')
        if not agg.get('damage_family') and cls.get('damage_family'):
            agg['damage_family'] = cls.get('damage_family')
        if not agg.get('damage_subtype') and cls.get('damage_subtype'):
            agg['damage_subtype'] = cls.get('damage_subtype')
        if not agg.get('role') and cls.get('role'):
            agg['role'] = cls.get('role')
        if not agg.get('semantic_role') and cls.get('semantic_role'):
            agg['semantic_role'] = cls.get('semantic_role')
        if not agg.get('training_role') and cls.get('training_role'):
            agg['training_role'] = cls.get('training_role')
        if not agg.get('status') and cls.get('status'):
            agg['status'] = cls.get('status')
        if not agg.get('taxonomy_source') and cls.get('taxonomy_source'):
            agg['taxonomy_source'] = cls.get('taxonomy_source')
        if not agg.get('mapping_type') and cls.get('mapping_type'):
            agg['mapping_type'] = cls.get('mapping_type')
        if not agg.get('mapping_confidence') and cls.get('mapping_confidence'):
            agg['mapping_confidence'] = cls.get('mapping_confidence')
        if not agg.get('mapping_note') and cls.get('mapping_note'):
            agg['mapping_note'] = cls.get('mapping_note')
        if not agg.get('mapping_status') and cls.get('mapping_status'):
            agg['mapping_status'] = cls.get('mapping_status')
        if not agg.get('description') and cls.get('description'):
            agg['description'] = cls.get('description')
        if not agg.get('resolved_attributes') and isinstance(cls.get('resolved_attributes'), dict):
            agg['resolved_attributes'] = cls.get('resolved_attributes')
        agg['aliases'] = _merge_aliases(agg.get('aliases', []), cls.get('aliases', []))
        agg['source_labels'] = _merge_aliases(agg.get('source_labels', []), [cls.get('source_label', '')])
        agg['taxonomy_unresolved'] = bool(agg.get('taxonomy_unresolved') or cls.get('taxonomy_unresolved'))

    metadata['class_taxonomy'] = {
        'version': str(registry.get('version', 'unknown')),
        'classes': [taxonomy_agg[k] for k in sorted(taxonomy_agg.keys())],
        'damage_types': damage_types,
        'unresolved_labels': sorted(set(unresolved_labels)),
    }
    return damage_types


def _compute_country_statistics(splits, config):
    if not isinstance(splits, dict) or not splits:
        return []

    country_lookup = _build_country_lookup(config)
    country_stats = {}
    for split_name, split_stats in splits.items():
        cid = _infer_country_id_from_split(split_name, country_lookup)
        if not cid:
            continue

        label = country_lookup.get(cid, {}).get('label')
        if not label:
            label = cid.replace('_', ' ').title()

        rec = country_stats.setdefault(
            cid,
            {
                'name': label,
                'image_count': 0,
                'annotated_image_count': 0,
            },
        )

        split_payload = split_stats or {}
        split_num_images = int(split_payload.get('num_images', 0))
        split_num_annotated = int(split_payload.get('num_images_with_annotations', 0))

        rec['image_count'] += split_num_images
        rec['annotated_image_count'] += split_num_annotated

    if not country_stats:
        return []

    ordered = []
    for cid in country_lookup.keys():
        if cid in country_stats:
            rec = country_stats[cid]
            rec['annotation_coverage'] = round(
                rec['annotated_image_count'] / max(1, rec['image_count']), 4
            )
            ordered.append(rec)

    remaining = sorted([cid for cid in country_stats.keys() if cid not in country_lookup])
    for cid in remaining:
        rec = country_stats[cid]
        rec['annotation_coverage'] = round(
            rec['annotated_image_count'] / max(1, rec['image_count']), 4
        )
        ordered.append(rec)

    return ordered


def _compute_country_resolution_details(splits, config):
    if not isinstance(splits, dict) or not splits:
        return []

    country_lookup = _build_country_lookup(config)
    country_histograms = {}

    for split_name, split_stats in splits.items():
        cid = _infer_country_id_from_split(split_name, country_lookup)
        if not cid:
            continue

        label = country_lookup.get(cid, {}).get('label')
        if not label:
            label = cid.replace('_', ' ').title()

        rec = country_histograms.setdefault(
            cid,
            {
                'name': label,
                'histogram': {},
            },
        )

        histogram = (split_stats or {}).get('image_resolution_histogram', {}) or {}
        for resolution, count in histogram.items():
            res_key = str(resolution).strip()
            if not res_key:
                continue
            rec['histogram'][res_key] = rec['histogram'].get(res_key, 0) + int(count or 0)

    if not country_histograms:
        return []

    ordered = []
    for cid in country_lookup.keys():
        if cid not in country_histograms:
            continue
        rec = country_histograms[cid]
        hist = rec.pop('histogram', {})
        details = [{'resolution': key, 'count': int(value)} for key, value in hist.items()]
        details.sort(
            key=lambda item: (
                int(str(item['resolution']).split('x')[0]) if 'x' in str(item['resolution']) and str(item['resolution']).split('x')[0].isdigit() else 10**9,
                int(str(item['resolution']).split('x')[1]) if 'x' in str(item['resolution']) and str(item['resolution']).split('x')[1].isdigit() else 10**9,
            )
        )
        rec['resolutions'] = [item['resolution'] for item in details]
        rec['resolution_details'] = details
        ordered.append(rec)

    remaining = sorted([cid for cid in country_histograms.keys() if cid not in country_lookup])
    for cid in remaining:
        rec = country_histograms[cid]
        hist = rec.pop('histogram', {})
        details = [{'resolution': key, 'count': int(value)} for key, value in hist.items()]
        details.sort(
            key=lambda item: (
                int(str(item['resolution']).split('x')[0]) if 'x' in str(item['resolution']) and str(item['resolution']).split('x')[0].isdigit() else 10**9,
                int(str(item['resolution']).split('x')[1]) if 'x' in str(item['resolution']) and str(item['resolution']).split('x')[1].isdigit() else 10**9,
            )
        )
        rec['resolutions'] = [item['resolution'] for item in details]
        rec['resolution_details'] = details
        ordered.append(rec)

    return ordered


def _merge_named_entries(old_entries, new_entries, update_keys, only_existing_keys):
    """
    Refresh computed values of curated entries (matched by name, or by position
    when both lists hold a single entry) without renaming or dropping them.
    """
    old_entries = [e for e in (old_entries or []) if isinstance(e, dict)]
    by_name = {_normalized_label(e.get('name')): e for e in old_entries}
    merged = []
    used = set()
    for new in new_entries:
        old = by_name.get(_normalized_label(new.get('name')))
        if old is None and len(new_entries) == 1 and len(old_entries) == 1:
            old = old_entries[0]
        if old is None:
            merged.append(new)
            continue
        used.add(id(old))
        entry = dict(old)
        for key in update_keys:
            if key in new and (key in old or not only_existing_keys):
                entry[key] = new[key]
        merged.append(entry)
    merged.extend(e for e in old_entries if id(e) not in used)
    return merged


def _keep_integral_formatting(old, new):
    """Keep `1` instead of `1.0` where the previous file stored an integer."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key, value in new.items():
            if key in old:
                new[key] = _keep_integral_formatting(old[key], value)
        return new
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [_keep_integral_formatting(o, n) for o, n in zip(old, new)]
    if isinstance(old, int) and not isinstance(old, bool) and isinstance(new, float) and new == old:
        return old
    return new


def _refresh_derived_sections(metadata, previous, global_stats, splits, config):
    """
    Update only values computed from stats; curated fields (names, formats,
    taxonomy, publication details) stay exactly as they are in `previous`.
    """
    old_stats = previous.get('statistics') or {}
    new_stats = metadata.get('statistics') or {}
    merged_stats = dict(old_stats)
    for key, value in new_stats.items():
        if key == 'image_format' and 'image_format' in old_stats:
            continue
        if key == 'split':
            old_split = old_stats.get('split') or {}
            merged_stats['split'] = {
                name: {**(old_split.get(name) or {}), **entry} for name, entry in value.items()
            }
            continue
        merged_stats[key] = value
    if 'integrity' not in new_stats:
        merged_stats.pop('integrity', None)
    metadata['statistics'] = merged_stats

    class_distribution = global_stats.get('class_distribution', {}) or {}
    for schema in metadata.get('annotation_schema') or []:
        for entry in (schema or {}).get('classes') or []:
            name = str(entry.get('name', ''))
            if name in class_distribution:
                entry['instances'] = int(class_distribution[name])

    geo = metadata.get('geographic_coverage', {})
    computed_countries = _compute_country_statistics(splits, config)
    if computed_countries:
        geo['countries'] = _merge_named_entries(
            geo.get('countries'),
            computed_countries,
            update_keys=('image_count', 'annotated_image_count', 'annotation_coverage'),
            only_existing_keys=True,
        )
    metadata['geographic_coverage'] = geo

    imaging_setup = metadata.get('imaging_setup', {})
    if not isinstance(imaging_setup, dict):
        imaging_setup = {}
    resolution_hist = global_stats.get('image_resolution_histogram', {}) or {}
    imaging_setup['resolution_details'] = [
        {'resolution': str(key), 'count': int(value)}
        for key, value in resolution_hist.items()
    ]
    country_resolution_details = _compute_country_resolution_details(splits, config)
    multi_country = len(computed_countries or []) > 1
    if country_resolution_details and ('resolution_by_country' in imaging_setup or multi_country):
        imaging_setup['resolution_by_country'] = _merge_named_entries(
            imaging_setup.get('resolution_by_country'),
            country_resolution_details,
            update_keys=('resolutions', 'resolution_details'),
            only_existing_keys=False,
        )
    metadata['imaging_setup'] = imaging_setup

    metadata.update(_keep_integral_formatting(previous, metadata))


def enrich_metadata_from_stats(metadata_path, stats_data, config, refresh_only=False):
    """
    Enrich METADATA.json with computed statistics.

    Args:
        metadata_path: Path to METADATA.json
        stats_data: Computed stats from stats.json
        config: Config dict from config.yaml
        refresh_only: update only stats-derived sections of an existing METADATA.json
    """
    
    # Load template metadata
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    previous_metadata = copy.deepcopy(metadata)

    # Extract computed stats
    global_stats = stats_data.get('global', {})
    splits = stats_data.get('splits', {})
    
    # Images in splits without an annotation source (e.g. unlabeled test sets)
    # must not dilute per-image averages.
    annotated_split_images = global_stats.get('num_images_in_annotated_splits')
    if annotated_split_images is None:
        annotated_split_images = global_stats.get('num_images', 0)

    # Auto-fill basic statistics
    metadata['statistics'] = {
        'n_images': global_stats.get('num_images', 0),
        'n_images_in_annotated_splits': int(annotated_split_images),
        'n_annotations': global_stats.get('num_annotations', 0),
        'n_images_with_annotations': global_stats.get('num_images_with_annotations', 0),
        'average_annotations_per_image': (
            global_stats.get('num_annotations', 0) / max(1, annotated_split_images)
        ),
        'dataset_size': global_stats.get('dataset_size_human', '0 MB'),
        'dataset_size_bytes': int(global_stats.get('dataset_size_bytes', 0)),
        'dataset_file_count': int(global_stats.get('dataset_file_count', 0)),
        'image_format': config.get('format', 'coco'),
        'class_distribution': global_stats.get('class_distribution', {}),
        'split': {}
    }
    
    # Add split breakdown
    total_images = global_stats.get('num_images', 0)
    for split_name, split_stats in splits.items():
        n_images = split_stats.get('num_images', 0)
        percentage = (n_images / total_images) if total_images > 0 else 0
        
        metadata['statistics']['split'][split_name] = {
            'n_images': n_images,
            'annotated': bool(split_stats.get('annotated', True)),
            'percentage': round(percentage, 2),
            'n_images_with_annotations': int(split_stats.get('num_images_with_annotations', 0)),
            'annotation_coverage': round(float(split_stats.get('annotation_coverage', 0)), 4),
            'dataset_size': split_stats.get('dataset_size_human', '0 MB'),
            'dataset_size_bytes': int(split_stats.get('dataset_size_bytes', 0)),
            'dataset_file_count': int(split_stats.get('dataset_file_count', 0)),
        }
    
    integrity = global_stats.get('diagnostics') or {}
    if integrity:
        metadata['statistics']['integrity'] = dict(integrity)

    if refresh_only:
        _refresh_derived_sections(metadata, previous_metadata, global_stats, splits, config)
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            f.write('\n')
        print("OK Refreshed computed sections of METADATA.json")
        return

    # Update basic info from config while preserving optional fields.
    basic_info = metadata.get('basic_info', {})
    basic_info['id'] = config.get('dataset_id', basic_info.get('id', 'unknown'))
    basic_info['name'] = config.get('dataset_name', basic_info.get('name', 'Unknown Dataset'))
    basic_info['short_name'] = basic_info.get('short_name') or config.get('dataset_id', 'dataset')
    basic_info['description'] = basic_info.get('description') or config.get('description', 'Road damage dataset package')
    basic_info['year'] = config.get('year', basic_info.get('year', 2024))
    metadata['basic_info'] = basic_info
    
    project_context = metadata.get('project_context', {})
    damage_types = _normalize_class_taxonomy(
        metadata,
        metadata['statistics'].get('class_distribution', {}),
        config,
    )
    task_value = config.get('task_type', project_context.get('task', 'object_detection'))
    project_context['task'] = task_value
    # Keep task list aligned with current package task and avoid stale template defaults.
    project_context['tasks'] = [task_value]
    if damage_types:
        project_context['damage_types'] = damage_types
    elif not isinstance(project_context.get('damage_types'), list):
        project_context['damage_types'] = []
    project_context['label_taxonomy_version'] = str(
        metadata.get('class_taxonomy', {}).get('version', 'unknown')
    )

    # Keep publication/source descriptors at metadata root only.
    for dup_field in ('source_publication', 'source_dataset'):
        if dup_field in project_context:
            if dup_field not in metadata:
                metadata[dup_field] = project_context.get(dup_field)
            project_context.pop(dup_field, None)

    task_classification = resolve_task_classification(config)
    project_context['task_classification'] = task_classification
    if task_classification.get('primary_task') == 'segmentation':
        seg_type = task_classification.get('segmentation_type')
        if seg_type:
            project_context['segmentation_type'] = seg_type
            project_context['task_subtype'] = seg_type
    metadata['project_context'] = project_context
    
    # Update geographic info
    geo = metadata.get('geographic_coverage', {})
    computed_countries = _compute_country_statistics(splits, config)
    if computed_countries:
        geo['countries'] = computed_countries
    else:
        geo['countries'] = config.get('countries', geo.get('countries', []))
    geo['temporal_scope'] = config.get('temporal_scope', geo.get('temporal_scope', '2021-2024'))
    metadata['geographic_coverage'] = geo

    imaging_setup = metadata.get('imaging_setup', {})
    if not isinstance(imaging_setup, dict):
        imaging_setup = {}
    global_resolution_hist = global_stats.get('image_resolution_histogram', {}) or {}
    resolution_details = [
        {'resolution': str(key), 'count': int(value)}
        for key, value in global_resolution_hist.items()
    ]
    country_resolution_details = _compute_country_resolution_details(splits, config)
    imaging_setup['resolution_details'] = resolution_details
    if country_resolution_details:
        imaging_setup['resolution_by_country'] = country_resolution_details
    metadata['imaging_setup'] = imaging_setup
    
    # Update authors
    if 'authors' in config:
        metadata['authors'] = config['authors']
    
    # Update license and links
    if 'license' in config:
        metadata['license'] = config['license']

    links = metadata.get('links', {})
    cfg_links = config.get('links', {})
    links.update(cfg_links)
    dataset_id = metadata['basic_info']['id']
    links.setdefault('github', f"https://github.com/large-road-damage-datalake/{dataset_id}")
    links.setdefault(
        'download',
        f"https://github.com/large-road-damage-datalake/{dataset_id}/releases/latest"
    )
    metadata['links'] = links
    
    # Update citation
    citation = metadata.get('citation', {})
    if 'citations' in config and 'bibtex' in config['citations']:
        citation['bibtex'] = config['citations']['bibtex']
    citation.setdefault(
        'bibtex',
        (
            f"@dataset{{{dataset_id},\n"
            f"  title={{{metadata['basic_info']['name']}}},\n"
            "  author={Unknown},\n"
            f"  year={{{metadata['basic_info']['year']}}}\n"
            "}"
        )
    )
    metadata['citation'] = citation
    
    # Save enriched metadata
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("OK Enriched METADATA.json")
    print(f"  - Images: {metadata['statistics']['n_images']}")
    print(f"  - Annotations: {metadata['statistics']['n_annotations']}")
    print(f"  - Classes: {len(metadata['statistics']['class_distribution'])}")


def validate_metadata(metadata_path):
    """
    Validate that METADATA.json has all required fields.
    Returns tuple: (is_valid, missing_fields)
    """
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    required_fields = [
        'basic_info.id',
        'basic_info.name',
        'project_context.task',
        'statistics.n_images',
        'license',
        'citation'
    ]
    
    missing = []
    for field_path in required_fields:
        parts = field_path.split('.')
        obj = metadata
        for part in parts:
            if part not in obj:
                missing.append(field_path)
                break
            obj = obj[part]
    
    return len(missing) == 0, missing


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 3:
        stats_file = sys.argv[2]
        config_file = sys.argv[3]
        
        with open(stats_file, 'r') as f:
            stats_data = json.load(f)
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        enrich_metadata_from_stats(sys.argv[1], stats_data, config)
    else:
        print("Usage: python enrich_metadata.py <metadata_path> <stats_path> <config_path>")
