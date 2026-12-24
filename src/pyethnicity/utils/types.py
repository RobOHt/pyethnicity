from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Sequence, Union

import numpy as np
import polars as pl

if TYPE_CHECKING:
    import pandas as pd

ArrayLike = Union[Sequence[Any], np.ndarray, pl.Series, "pd.Series"]

Name = Union[str, ArrayLike]
Geography = Union[int, str, ArrayLike]
GeoType = Literal["zcta", "tract", "block_group"]
Model = Literal["first_last", "first_sex"]
Year = Union[int, ArrayLike]
