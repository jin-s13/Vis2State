"""Model-selected pixel measurements, with no puzzle solver or answer access."""

from __future__ import annotations

import base64
import re
from io import BytesIO

from .measurement_contracts import validate_parameters
from .protocol import sha256_bytes, strict_loads

MEASUREMENT_ID_PATTERN = "[A-Za-z][A-Za-z0-9_]{0,39}"
MEASUREMENT_ID_DESCRIPTION = (
    "Measurement name: 1 to 40 ASCII characters, starting with a letter; "
    "remaining characters may be letters, digits or underscores. "
    "A numeric label alone is invalid. IDs within one request array must be distinct."
)


class MeasurementFailure(ValueError):
    pass


def validate_measurement_id(name):
    # The model-facing description guides generation; the host enforces the contract.
    if not isinstance(name, str) or re.fullmatch(MEASUREMENT_ID_PATTERN, name) is None:
        raise MeasurementFailure(
            f"measurement id {name!r} is invalid. {MEASUREMENT_ID_DESCRIPTION}"
        )


def exact(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise MeasurementFailure(f"{where}: expected exactly {sorted(keys)}")


def rgb(value, where):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(x) is not int or not 0 <= x <= 255 for x in value)
    ):
        raise MeasurementFailure(f"{where}: expected three integer RGB channels in [0,255]")


def rectangle(value, size, measurements):
    if value == "image":
        return (0, 0, size[0], size[1])
    if isinstance(value, dict):
        if "normalized" in value:
            import math
            from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

            exact(value, {"normalized"}, "normalized bbox")
            bounds = value["normalized"]
            if (
                not isinstance(bounds, list)
                or len(bounds) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
            ):
                raise MeasurementFailure(
                    "normalized bbox requires four finite numeric fractions; booleans are not coordinates"
                )
            left, top, right, bottom = bounds
            if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
                raise MeasurementFailure(
                    "normalized bbox must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1; coordinates are not clipped or swapped"
                )
            # Outward pixel-edge rounding preserves the selected fractional window.
            # Decimal text avoids a binary-product error adding/removing a boundary pixel.
            return tuple(
                int((Decimal(str(v)) * dimension).to_integral_value(rounding=rounding))
                for v, dimension, rounding in zip(
                    bounds,
                    (size[0], size[1], size[0], size[1]),
                    (ROUND_FLOOR, ROUND_FLOOR, ROUND_CEILING, ROUND_CEILING),
                )
            )
        exact(value, {"measurement", "key"}, "bbox reference")
        if value["key"] != "bbox_pixels" or not isinstance(value["measurement"], str):
            raise MeasurementFailure(
                "bbox reference must select bbox_pixels from a named measurement"
            )
        previous = measurements.get(value["measurement"])
        name = value["measurement"]
        if previous is None:
            raise MeasurementFailure(
                f"bbox reference {name!r}: unknown measurement; available IDs: {sorted(measurements)}"
            )
        if previous["status"] != "ok":
            raise MeasurementFailure(
                f"bbox reference {name!r}: status={previous['status']!r}, requires 'ok'. Repair the named measurement or obtain the needed extent separately; changing the dependent request's ID cannot repair this reference."
            )
        if "bbox_pixels" not in previous:
            raise MeasurementFailure(
                f"bbox reference {name!r}: successful measurement has no bbox_pixels; available keys: {sorted(previous)}. Select an extent-producing observation instead."
            )
        value = previous["bbox_pixels"]
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int for x in value):
        raise MeasurementFailure(
            "bbox must be [left,top,right,bottom] integer pixels; right/bottom exclusive"
        )
    left, top, right, bottom = value
    if not 0 <= left < right <= size[0] or not 0 <= top < bottom <= size[1]:
        raise MeasurementFailure(
            f"bbox {value} outside image: width={size[0]} pixels, height={size[1]} pixels. "
            f"Expected [left, top, right, bottom] with 0 <= left < right <= {size[0]} "
            f"and 0 <= top < bottom <= {size[1]}; right/bottom are exclusive. "
            "x uses width, y uses height. Correct the coordinates; they are not swapped or clipped automatically."
        )
    return tuple(value)


def color_mask(image, lower, upper):
    from PIL import ImageChops

    rgb(lower, "lower")
    rgb(upper, "upper")
    if any(lo > hi for lo, hi in zip(lower, upper)):
        raise MeasurementFailure("lower RGB bounds exceed upper bounds")
    channels = image.split()
    masks = [
        channel.point([255 if lo <= x <= hi else 0 for x in range(256)])
        for channel, lo, hi in zip(channels, lower, upper)
    ]
    return ImageChops.multiply(ImageChops.multiply(masks[0], masks[1]), masks[2])


def component_extents(mask, origin):
    """Eight-connected components by row runs; bounded to avoid fragmented-mask blowup."""
    data = mask.tobytes()
    width, height = mask.size
    parents = []
    runs = []
    previous = []

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for y in range(height):
        row = data[y * width : (y + 1) * width]
        current = []
        position = 0
        j = 0
        while position < width:
            left = row.find(b"\xff", position)
            if left < 0:
                break
            right = row.find(b"\x00", left)
            if right < 0:
                right = width
            identifier = len(parents)
            if identifier >= 100_000:
                raise MeasurementFailure(
                    "color mask exceeds 100000 runs; restrict the region or refine the color range"
                )
            parents.append(identifier)
            runs.append((left, y, right, y + 1))
            while j < len(previous) and previous[j][1] < left:
                j += 1
            k = j
            while k < len(previous) and previous[k][0] <= right:
                old = find(previous[k][2])
                new = find(identifier)
                if old != new:
                    parents[new] = old
                k += 1
            current.append((left, right, identifier))
            position = right
        previous = current
    groups = {}
    for i, (x0, y0, x1, y1) in enumerate(runs):
        root = find(i)
        if root not in groups:
            groups[root] = [0, x0, y0, x1, y1]
        group = groups[root]
        group[0] += x1 - x0
        group[1] = min(group[1], x0)
        group[2] = min(group[2], y0)
        group[3] = max(group[3], x1)
        group[4] = max(group[4], y1)
    return sorted(
        [
            {
                "pixels": n,
                "bbox_pixels": [x0 + origin[0], y0 + origin[1], x1 + origin[0], y1 + origin[1]],
            }
            for n, x0, y0, x1, y1 in groups.values()
        ],
        key=lambda x: (-x["pixels"], x["bbox_pixels"]),
    )


class PixelMeasurements:
    def __init__(self, image_part):
        from PIL import Image

        encoded = image_part["image_url"]
        if not encoded.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
            raise MeasurementFailure("measurements require an inline PNG or JPEG")
        data = base64.b64decode(encoded.split(",", 1)[1], validate=True)
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > 20_000_000:
                raise MeasurementFailure("measurement image exceeds 20 million pixels")
            self.image = source.convert("RGB")
        self.image_sha256 = sha256_bytes(data)
        self.results = {}
        self.overlays = {}

    @property
    def image_size_pixels(self):
        """Named dimensions for model-facing packets; no implicit tuple ordering."""
        return {"width": self.image.width, "height": self.image.height}

    def run(self, request):
        exact(request, {"id", "operation", "parameters_json"}, "measurement request")
        name = request["id"]
        validate_measurement_id(name)
        params = strict_loads(request["parameters_json"])
        validate_parameters(request["operation"], params)
        self.overlays.pop(name, None)
        if request["operation"] in {"pixel_probe", "edge_view"}:
            from .observation_tools import observe

            result = observe(self, name, request["operation"], params)
        elif request["operation"] in {"color_extent", "color_components"}:
            exact(params, {"bbox", "lower", "upper"}, "color_extent parameters")
            bounds = rectangle(params["bbox"], self.image.size, self.results)
            mask = color_mask(self.image.crop(bounds), params["lower"], params["upper"])
            box = mask.getbbox()
            if box is None:
                raise MeasurementFailure(
                    f"{name}: no pixels match RGB {params['lower']}..{params['upper']} in bbox {list(bounds)} "
                    f"of original image {list(self.image.size)}. Both the region and color may be wrong. "
                    "If the location was visually estimated, locate the color with bbox='image' before restricting the search."
                )
            x0, y0, x1, y1 = box
            box = [x0 + bounds[0], y0 + bounds[1], x1 + bounds[0], y1 + bounds[1]]
            result = {
                "status": "ok",
                "bbox_pixels": box,
                "matched_pixels": mask.histogram()[255],
                "bbox_center_pixels": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
                "meaning": "extent of ALL matching pixels; not an object or connectivity certificate",
            }
            if request["operation"] == "color_components":
                components = component_extents(mask, bounds)
                if len(components) > 200:
                    raise MeasurementFailure(
                        "more than 200 color components; restrict region or refine bounds, no components silently discarded"
                    )
                result = {
                    "status": "ok",
                    "components": components,
                    "component_count": len(components),
                    "meaning": "all eight-connected matching pixel components, including equal-size objects; semantic identities require inspection",
                }
            self.color_geometry_view(name, bounds, result)
        elif request["operation"] == "crop_region":
            result = self.crop_region(name, params)
        else:
            raise MeasurementFailure(f"unknown pixel operation {request['operation']!r}")
        result["image_sha256"] = self.image_sha256
        if name in self.overlays:
            result["view_id"] = name
        self.results[name] = result
        return result

    def color_geometry_view(self, name, search_bounds, result):
        """Show measured extents, without converting pixel components to object roles."""
        from PIL import ImageDraw

        view = self.image.copy()
        draw = ImageDraw.Draw(view)
        # Display colors and line widths are annotation conventions, not segmentation parameters.
        draw.rectangle(
            (search_bounds[0], search_bounds[1], search_bounds[2] - 1, search_bounds[3] - 1),
            outline="#00aaaa",
            width=2,
        )
        boxes = (
            [c["bbox_pixels"] for c in result["components"]]
            if "components" in result
            else [result["bbox_pixels"]]
        )
        for box in boxes:
            draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline="#ff00ff", width=3)
        if "bbox_center_pixels" in result:
            x, y = result["bbox_center_pixels"]
            draw.line((max(0, x - 10), y, min(view.width - 1, x + 10), y), fill="#ff00ff", width=2)
            draw.line((x, max(0, y - 10), x, min(view.height - 1, y + 10)), fill="#ff00ff", width=2)
        view.thumbnail((1400, 1400))
        output = BytesIO()
        view.save(output, format="PNG")
        self.overlays[name] = output.getvalue()
        result["view_legend"] = {
            "cyan": "requested search region",
            "magenta": "measured component or color extent and its bbox midpoint; not a verified semantic center",
        }

    def crop_region(self, name, params):
        from PIL import Image

        exact(params, {"bbox", "max_edge"}, "crop_region parameters")
        bounds = rectangle(params["bbox"], self.image.size, self.results)
        edge = params["max_edge"]
        if type(edge) is not int or not 128 <= edge <= 1600:
            raise MeasurementFailure("max_edge must be an integer in [128,1600]")
        crop = self.image.crop(bounds)
        scale = edge / max(crop.size)
        size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
        view = crop.resize(size, Image.Resampling.NEAREST)
        output = BytesIO()
        view.save(output, format="PNG")
        self.overlays[name] = output.getvalue()
        return {
            "status": "ok",
            "bbox_pixels": list(bounds),
            "view_size_pixels": list(size),
            "original_pixels_per_view_pixel": [crop.width / size[0], crop.height / size[1]],
            "coordinate_mapping": "original pixel-edge coordinates = bbox origin + view pixel-edge coordinates * original_pixels_per_view_pixel",
            "meaning": "nearest-neighbor crop for inspection; enlargement adds no original detail or semantic measurement",
        }
