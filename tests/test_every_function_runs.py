"""The calls in the README, with single values and with lists."""

import pytest

import pyethnicity

ZCTA = 27106
TRACT = 72153750502
FIRST = "mark"
LAST = "luo"

CALLS = {
    "bisg": ((LAST,), {"zcta": ZCTA}),
    "bisg6": ((LAST,), {"zcta": ZCTA}),
    "bifsg": ((FIRST, LAST), {"zcta": ZCTA, "tract": TRACT}),
    "bifsg6": ((FIRST, LAST), {"zcta": ZCTA, "tract": TRACT}),
    "predict_race_fl": ((FIRST, LAST), {}),
    "predict_race_flg": ((FIRST, LAST), {"tract": TRACT}),
    "predict_race": ((FIRST, LAST), {"zcta": ZCTA}),
    "predict_sex_f": ((FIRST,), {}),
    "predict_sex_ssa": (("john",), {"min_year": 1990, "max_year": 2000}),
}


@pytest.mark.parametrize("as_list", [False, True], ids=["value", "list"])
@pytest.mark.parametrize("name", CALLS)
def test_runs(name, as_list):
    args, kwargs = CALLS[name]
    if as_list:
        args = [[a, a] for a in args]
        kwargs = {k: v if "year" in k else [v, v] for k, v in kwargs.items()}
    df = getattr(pyethnicity, name)(*args, **kwargs)

    assert df.height >= 1
    assert None not in df.row(0)
