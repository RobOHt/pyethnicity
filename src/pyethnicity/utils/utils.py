import functools
import math
import unicodedata
from typing import List, Sequence, SupportsFloat, SupportsIndex, TypeVar, Union

import polars as pl
import requests

from .paths import DAT_PATH
from .types import ArrayLike

Frame = TypeVar("Frame", pl.DataFrame, pl.LazyFrame)
IntoExpr = Union[str, pl.Expr]

RACES = ("asian", "black", "hispanic", "white")
RACES_6 = ("asian", "black", "hispanic", "multiple", "native", "white")


def _assert_equal_lengths(*inputs: Union[object, ArrayLike]):
    lengths = []

    for input in inputs:
        if not hasattr(input, "__len__") or isinstance(input, str):
            input = [input]

        lengths.append(len(input))

    mean_length = sum(lengths) / len(lengths)

    if any(length != mean_length for length in lengths):
        raise ValueError("All inputs need to be of equal length.")


@functools.lru_cache()
def _remove_single_chars(name: str) -> str:
    return " ".join(part for part in name.split(" ") if len(part) > 1)


# Letters Unicode does not split into a plain letter and an accent, and the
# apostrophes and dashes that phones and word processors put in names.
_PLAIN = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u02bb\u02bc\u00b4", "'"),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014", "-"),
        "\u00d8": "O",
        "\u00f8": "o",
        "\u0110": "D",
        "\u0111": "d",
        "\u0141": "L",
        "\u0142": "l",
        "\u0131": "i",
        "\u00df": "ss",
        "\u00c6": "AE",
        "\u00e6": "ae",
        "\u0152": "OE",
        "\u0153": "oe",
    }
)


@functools.lru_cache()
def _to_plain_letters(name: str) -> str:
    """García -> Garcia. The lookup tables and the name model only know A-Z."""
    if name.isascii():
        return name

    parts = unicodedata.normalize("NFKD", name.translate(_PLAIN))

    return "".join(c for c in parts if not unicodedata.combining(c))


def _std_norm(values: Sequence[float]) -> List[float]:
    total = sum(values)

    return [v / total for v in values]


def _is_null(x: Union[SupportsFloat, SupportsIndex]):
    return math.isnan(x) or x is None


def _set_name(x, name: str):
    try:
        name = x.name
    except AttributeError:
        pass

    return name


def _download(path: str):
    r = requests.get(
        f"https://raw.githubusercontent.com/CangyuanLi/pyethnicity/master/src/pyethnicity/data/{path}"
    )
    if r.status_code != 200:
        raise requests.exceptions.HTTPError(f"{r.status_code}: DOWNLOAD FAILED")

    parent_folder = path.split("/")[0]
    (DAT_PATH / parent_folder).mkdir(exist_ok=True)

    with open(DAT_PATH / path, "wb") as f:
        f.write(r.content)


def _left_join(left: Frame, right: Frame, **kwargs) -> Frame:
    """A left join that keeps the rows of `left` in order. Probabilities are multiplied
    together row by row, and since Polars 2 a plain left join can move the rows."""
    return (
        left.with_row_index("row_number")
        .join(right, how="left", **kwargs)
        .sort("row_number")
        .drop("row_number")
    )


def _as_expr(expr: IntoExpr) -> pl.Expr:
    return pl.col(expr) if isinstance(expr, str) else expr


def _sum_horizontal(*exprs: IntoExpr) -> pl.Expr:
    exprs = [_as_expr(e) for e in exprs]

    return (
        pl.when(pl.all_horizontal(e.is_null() for e in exprs))
        .then(None)
        .otherwise(pl.sum_horizontal(exprs))
    )
