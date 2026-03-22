"""
Astar Island — Viewport Tiler.

Generates non-overlapping viewport rectangles that cover the full map
within the 15×15 viewport size constraint.
"""

from __future__ import annotations

from config import MAX_VIEWPORT_SIZE


# Type alias for a viewport rectangle: (x, y, width, height)
Tile = tuple[int, int, int, int]


def generate_tiles(
    map_w: int,
    map_h: int,
    tile_size: int = MAX_VIEWPORT_SIZE,
) -> list[Tile]:
    """
    Produce a list of non-overlapping (x, y, w, h) tiles covering the map.

    For a 40×40 map with tile_size=15:
        x offsets: [0, 15, 25]   (last shifted so 25+15=40)
        y offsets: [0, 15, 25]
        → 9 tiles for full coverage.
    """
    xs = _axis_offsets(map_w, tile_size)
    ys = _axis_offsets(map_h, tile_size)
    return [
        (x, y, min(tile_size, map_w - x), min(tile_size, map_h - y))
        for y in ys
        for x in xs
    ]


def _axis_offsets(total: int, step: int) -> list[int]:
    """
    Compute start positions along one axis.

    Walks in `step`-sized jumps. Shifts the last position back
    so that position + step ≤ total.
    """
    offsets: list[int] = []
    pos = 0
    while pos < total:
        offsets.append(pos)
        pos += step
    if offsets and offsets[-1] + step > total:
        offsets[-1] = total - step
    return offsets
