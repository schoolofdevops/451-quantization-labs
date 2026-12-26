"""A number line in text: the grid a quantizer can store, the values, and where each value lands."""

import numpy as np

from quantkit.ref.affine import quantize

WIDTH = 65       # columns of the drawing
LABEL = 8        # columns of the row name


def number_line(x, scale, zero_point, qmin, qmax, width=WIDTH):
    """Return four lines of text, drawn in the same columns and without trailing spaces.

    grid    one `|` per value the grid can store, or a solid bar when the points are too close to draw
    values  one `x` per value of x (a digit when several share a column)
    stored  under each grid point, how many values are stored there
    (axis)  the real value at the left end, at 0 and at the right end
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    grid_lo, grid_hi = scale * (qmin - zero_point), scale * (qmax - zero_point)
    left, right = min(grid_lo, float(x.min())), max(grid_hi, float(x.max()))
    span = (right - left) or 1.0

    def column(value):
        return int(round((value - left) / span * (width - 1)))

    def marks(columns, single):
        row = [" "] * width
        for c in columns:
            count = columns.count(c)
            row[c] = single if count == 1 else str(min(count, 9))
        return "".join(row)

    grid_columns = [column(scale * (code - zero_point)) for code in range(qmin, qmax + 1)]
    steps = qmax - qmin
    if (grid_columns[-1] - grid_columns[0]) >= 2 * steps:
        grid = ["-" if grid_columns[0] <= c <= grid_columns[-1] else " " for c in range(width)]
        for c in grid_columns:
            grid[c] = "|"
    else:
        grid = ["=" if grid_columns[0] <= c <= grid_columns[-1] else " " for c in range(width)]
    codes = quantize(x, scale, zero_point, qmin, qmax).astype(np.int64)
    stored_columns = [column(scale * (int(code) - zero_point)) for code in codes]
    stored = [" "] * width
    for c in stored_columns:
        stored[c] = str(min(stored_columns.count(c), 9))

    axis = [" "] * width

    def put(text, start):
        start = min(max(start, 0), width - len(text))
        if all(ch == " " for ch in axis[max(start - 1, 0):start + len(text) + 1]):
            axis[start:start + len(text)] = text

    put(f"{left:.2f}", 0)
    put(f"{right:.2f}", width)
    if left < 0 < right:
        put("0", column(0.0))
    return [
        f"{'grid':<{LABEL}}{''.join(grid)}".rstrip(),
        f"{'values':<{LABEL}}{marks([column(float(v)) for v in x], 'x')}".rstrip(),
        f"{'stored':<{LABEL}}{''.join(stored)}".rstrip(),
        (" " * LABEL + "".join(axis)).rstrip(),
    ]
