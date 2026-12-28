"""Generic original-pixel observations; no puzzle labels or semantic certification.

Inspired by vision-claw visual_reasoning probe/transform capabilities.
"""

from io import BytesIO

from PIL import Image, ImageChops, ImageStat


def observe(pixels, name, operation, params):
    from .image_measurements import MeasurementFailure, rectangle

    def point(value):
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(type(v) is not int for v in value)
            or not 0 <= value[0] < pixels.image.width
            or not 0 <= value[1] < pixels.image.height
        ):
            raise MeasurementFailure(
                "point requires two integer original-pixel coordinates inside the image"
            )
        return tuple(value)

    bounds = rectangle(params["bbox"], pixels.image.size, pixels.results)
    crop = pixels.image.crop(bounds)
    result = {
        "status": "ok",
        "bbox_pixels": list(bounds),
        "operation": operation,
        "coordinate_system": "original image pixels; bbox right/bottom exclusive",
    }
    if operation == "pixel_probe":
        points = params["points"]
        if not isinstance(points, list) or len(points) > 64:
            raise MeasurementFailure(
                "pixel_probe.points requires an array of at most 64 original-pixel points"
            )
        samples = []
        for value in points:
            x, y = point(value)
            if not bounds[0] <= x < bounds[2] or not bounds[1] <= y < bounds[3]:
                raise MeasurementFailure("pixel_probe point lies outside the requested bbox")
            samples.append({"point_pixels": [x, y], "rgb": list(pixels.image.getpixel((x, y)))})
        stats = ImageStat.Stat(crop)
        result.update(
            samples=samples,
            region_rgb={
                "mean": stats.mean,
                "stddev": stats.stddev,
                "extrema": [list(v) for v in stats.extrema],
            },
            pixel_count=crop.width * crop.height,
            meaning="Exact point RGB and aggregate crop statistics; no inferred color names, objects or adjacency",
        )
        return result
    if operation != "edge_view":
        raise MeasurementFailure("Unsupported observation operation: " + str(operation))
    if crop.width < 2 or crop.height < 2:
        raise MeasurementFailure("edge_view requires a crop at least two pixels wide and high")
    # Forward differences have an explicit unmeasured last row/column, not artificial borders.
    horizontal = Image.new("RGB", crop.size)
    vertical = Image.new("RGB", crop.size)
    horizontal.paste(
        ImageChops.difference(
            crop.crop((0, 0, crop.width - 1, crop.height)),
            crop.crop((1, 0, crop.width, crop.height)),
        ),
        (0, 0),
    )
    vertical.paste(
        ImageChops.difference(
            crop.crop((0, 0, crop.width, crop.height - 1)),
            crop.crop((0, 1, crop.width, crop.height)),
        ),
        (0, 0),
    )
    channels = ImageChops.lighter(horizontal, vertical).split()
    view = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2]).convert(
        "RGB"
    )
    result.update(
        meaning="Per-pixel maximum absolute RGB difference to right/down neighbors; "
        "no threshold, segmentation or adjacency decision. Text also creates edges.",
        missing_neighbor_policy="Right difference zero in last column; down difference zero in last row",
        value_range=[0, 255],
    )
    scale = params["max_edge"] / max(view.size)
    size = (max(1, round(view.width * scale)), max(1, round(view.height * scale)))
    view = view.resize(size, Image.Resampling.NEAREST)
    output = BytesIO()
    view.save(output, format="PNG")
    pixels.overlays[name] = output.getvalue()
    result.update(
        view_size_pixels=list(size),
        original_pixels_per_view_pixel=[crop.width / size[0], crop.height / size[1]],
    )
    return result
