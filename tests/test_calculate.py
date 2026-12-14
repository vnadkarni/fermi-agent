import pytest

from tools import calculate


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("10 / 4", 2.5),
        ("2 ** 10", 1024),
        ("17 % 5", 2),
        ("-3 + 5", 2),
        ("round(2.567, 2)", 2.57),
        ("min(3, 1, 2) + max(3, 1, 2)", 4),
        ("sqrt(16)", 4),
        ("log10(1000)", 3),
    ],
)
def test_arithmetic(expression, expected):
    assert calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "(1).__class__",
        "open('secrets.txt')",
        "x + 1",
        "'a' * 3",
        "[1, 2, 3]",
        "lambda: 1",
        "1 if 2 else 3",
        "True + 1",
        "1,000 * 2",
        "2 +",
        "",
    ],
)
def test_rejects_anything_else(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_huge_powers_fail_instead_of_hanging():
    with pytest.raises(OverflowError):
        calculate("9**9**9")


def test_divide_by_zero():
    with pytest.raises(ZeroDivisionError):
        calculate("1 / 0")
