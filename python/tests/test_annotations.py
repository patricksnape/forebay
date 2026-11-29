

def test_category_codes_follow_sorted_values_not_row_order():
    """A dataset and its bake (rows in another order) must code a class the same way."""
    from forebay.annotations import _codes

    a, names_a = _codes(["cat", "dog", None, "airplane", "cat"])
    b, names_b = _codes(["airplane", "dog", "cat", float("nan"), "cat"])
    assert names_a == names_b == ["airplane", "cat", "dog"]
    assert a.tolist() == [1, 2, -1, 0, 1] and b.tolist() == [0, 2, 1, -1, 1]
    # Numbers sort numerically before text.
    assert _codes([10, 2, "x", 2])[1] == [2, 10, "x"]
