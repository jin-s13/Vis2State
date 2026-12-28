"""Paper settings. Credentials are resolved only on the explicitly enabled live path."""

ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/responses"
MODEL = "deepseek-v4-1-flash-260910"
MAX_OUTPUT_TOKENS = 65536
HTTP_TIMEOUT = 1200
MAX_CALLS = 22
QUESTION_TIMEOUT = 1800
PROMPT_DIGESTS = {
    "vis2state.txt": "9439410f6b287fe372bb31bb635499ee92954fb0b57f3e7ecf8939fb13ffa847",
}
PUZZLE_CATEGORIES = {
    "triangle": "numbers",
    "grid_number": "numbers",
    "color_grid": "colors",
    "color_hexagon": "colors",
    "shape_reflect": "shapes",
    "shape_morph": "shapes",
    "size_cycle": "size",
    "size_grid": "size",
    "color_number_hexagon": "colors-numbers",
    "grid_number_color": "colors-numbers",
    "venn": "numbers-shapes",
    "polygon_sides_number": "numbers-shapes",
    "circle_size_number": "numbers-size",
    "rectangle_height_number": "numbers-size",
    "polygon_sides_color": "colors-shapes",
    "color_overlap_squares": "colors-shapes",
    "rectangle_height_color": "colors-size",
    "color_size_circle": "colors-size",
    "shape_size_hexagon": "size-shapes",
    "shape_size_grid": "size-shapes",
}
