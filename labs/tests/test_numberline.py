import numpy as np

from quantkit.ref import choose_qparams
from quantkit.ref.numberline import number_line

ROW = np.array([0.42, -0.31, 0.05, 1.89, -0.08, 0.27, -0.52, 0.12], dtype=np.float32)


def _rows(bits, clip=None):
    lines = number_line(ROW, *choose_qparams(ROW, bits=bits, scheme="symmetric", clip=clip))
    return {line.split()[0]: line for line in lines}


def test_four_bits_draws_one_mark_per_grid_point():
    rows = _rows(4)
    assert rows["grid"].count("|") == 15
    assert rows["values"].count("x") == 8


def test_values_that_share_a_code_are_counted_on_the_stored_row():
    stored = _rows(4)["stored"]
    assert "3" in stored                                   # 0.05, -0.08 and 0.12 all land on code 0
    assert sum(int(c) for c in stored if c.isdigit()) == 8


def test_no_row_ends_in_spaces():
    for bits, clip in ((4, None), (4, (-0.6, 0.6)), (8, None)):
        lines = number_line(ROW, *choose_qparams(ROW, bits=bits, scheme="symmetric", clip=clip))
        assert all(line == line.rstrip() for line in lines)


def test_a_stored_count_sits_under_a_grid_mark():
    rows = _rows(4)
    for column, char in enumerate(rows["stored"]):
        if char.isdigit():
            assert rows["grid"][column] == "|"


def test_a_grid_too_fine_to_draw_is_shown_as_a_solid_bar():
    rows = _rows(8)
    assert "|" not in rows["grid"] and "=" in rows["grid"]


def test_a_clipped_value_is_drawn_outside_the_grid():
    rows = _rows(4, clip=(-0.6, 0.6))
    last_mark = rows["grid"].rindex("|")
    assert rows["values"].rindex("x") > last_mark          # 1.89 lies beyond the last grid point
    assert rows["stored"][-1] == "1"                       # and is stored on the last grid point
    assert rows["stored"].rindex("1") == last_mark


def test_the_axis_row_names_both_ends():
    lines = number_line(ROW, *choose_qparams(ROW, bits=4, scheme="symmetric"))
    assert "-1.89" in lines[-1] and lines[-1].rstrip().endswith("1.89")
