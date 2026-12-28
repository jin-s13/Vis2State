"""Runtime argument contracts shared by measurement callers and validation.

These define wire types, never visual parameters or puzzle-dependent defaults.
"""

from __future__ import annotations

import copy
import math

_TYPES = {
    "probe_points": {
        "type": "array",
        "description": "Zero to 64 integer original-pixel [x,y] points inside bbox. Empty array requests only regional RGB mean/stddev/extrema.",
    },
    "bbox": {
        "type": ["string", "array", "object"],
        "description": "Use image; integer original-pixel [left,top,right,bottom] (exclusive right/bottom); exact {normalized:[left,top,right,bottom]} in [0,1] of full width/height, outward-rounded; or exact {measurement:ID,key:bbox_pixels} from prior success. Normalized units must be explicit. Invalid bounds fail, without clipping or swapping.",
    },
    "rgb": {
        "type": "array",
        "description": "Ordered integer red, green and blue channels; choose bounds from current evidence.",
    },
    "max_edge": {
        "type": "integer",
        "minimum": 128,
        "maximum": 1600,
        "description": "Inspection image size limit, not an evidence threshold.",
    },
}
_OPERATIONS = {
    "pixel_probe": {"bbox": "bbox", "points": "probe_points"},
    "edge_view": {"bbox": "bbox", "max_edge": "max_edge"},
    "color_extent": {"bbox": "bbox", "lower": "rgb", "upper": "rgb"},
    "color_components": {"bbox": "bbox", "lower": "rgb", "upper": "rgb"},
    "crop_region": {"bbox": "bbox", "max_edge": "max_edge"},
}

# Purpose and returned evidence belong beside the callable parameter schema.
# Keeping these here prevents a separately maintained prompt from hiding a new capability.
_OBSERVATION_DESCRIPTIONS = {
    "pixel_probe": (
        "Use to read original-pixel colors. Returns samples[{point_pixels,rgb}], region_rgb "
        "(mean/stddev/extrema), pixel_count and bbox_pixels. Empty points requests region statistics only. "
        "Averages can hide small features; colors alone do not establish objects or adjacency."
    ),
    "edge_view": (
        "Use to inspect local boundaries. Returns an image of maximum absolute RGB differences "
        "to right/down neighbors, bbox_pixels and scale metadata. No segmentation or adjacency "
        "decision. Compare with the original crop: text and decoration also create edges."
    ),
    "crop_region": (
        "Use to inspect a selected region at higher display resolution. Returns the unmodified "
        "source crop as an image, bbox_pixels, view_size_pixels and scale metadata. "
        "Keep enough surrounding context to identify the region; resizing adds no source detail."
    ),
    "color_extent": (
        "Use to locate pixels within the supplied inclusive RGB bounds. Returns bbox_pixels, "
        "bbox_center_pixels, matched_pixels and an annotated image (cyan search, magenta extent). "
        "Includes all matches in the region, possibly multiple objects. No matches fails explicitly."
    ),
    "color_components": (
        "Use to separate pixels within the supplied inclusive RGB bounds by eight-connectivity. "
        "Returns all components[{bbox_pixels,pixels}], component_count and an annotated image "
        "(cyan search, magenta components). More than 200 components fails. Pixel connectivity "
        "does not determine semantic objects or relations."
    ),
}


def operation_contracts():
    return {
        name: {
            "description": _OBSERVATION_DESCRIPTIONS[name],
            "type": "object",
            "additionalProperties": False,
            "properties": {key: copy.deepcopy(_TYPES[tag]) for key, tag in fields.items()},
            "required": list(fields),
        }
        for name, fields in _OPERATIONS.items()
    }


def validate_parameters(operation, parameters):
    from .image_measurements import MeasurementFailure

    if operation not in _OPERATIONS:
        raise MeasurementFailure("unknown measurement operation: " + str(operation))
    fields = _OPERATIONS[operation]
    if not isinstance(parameters, dict):
        raise MeasurementFailure(operation + ".parameters_json must encode a JSON object")
    missing = sorted(set(fields) - set(parameters))
    extra = sorted(set(parameters) - set(fields))
    if missing or extra:
        raise MeasurementFailure(
            f"{operation} parameters: missing keys {missing}; unexpected keys {extra}; required exact keys {list(fields)}"
        )
    actual_types = {
        str: "string",
        list: "array",
        dict: "object",
        int: "integer",
        float: "number",
        bool: "boolean",
        type(None): "null",
    }
    errors = []
    for key, tag in fields.items():
        contract = _TYPES[tag]
        expected = contract["type"]
        expected = [expected] if isinstance(expected, str) else expected
        value = parameters[key]
        actual = actual_types.get(type(value), "unsupported")
        if actual not in expected and not (actual == "integer" and "number" in expected):
            errors.append(
                f"{operation}.{key}: expected {' or '.join(expected)}, received {actual}. "
                + contract.get("description", "")
            )
            continue
        if "enum" in contract and value not in contract["enum"]:
            errors.append(f"{operation}.{key}: expected one of {contract['enum']}")
        if "minimum" in contract and (
            not math.isfinite(value) or not contract["minimum"] <= value <= contract["maximum"]
        ):
            errors.append(
                f"{operation}.{key}: expected finite {contract['type']} in [{contract['minimum']},{contract['maximum']}], received {value}; choose a valid value from current evidence, do not clip silently"
            )
    if errors:
        raise MeasurementFailure("; ".join(errors))
