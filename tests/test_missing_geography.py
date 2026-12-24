"""A row with a missing geography falls back to the next one, block group -> tract -> zcta."""

import pytest

import pyethnicity

RACES = ["asian", "black", "hispanic", "white"]

# Winston-Salem, NC
ZCTA = "27106"
TRACT = "37067002501"
BLOCK_GROUP = "370670025011"

MODELS = [pyethnicity.predict_race_flg, pyethnicity.predict_race]


def answer(df, i=0):
    return df.select(RACES).row(i)


def approx(expected):
    return pytest.approx(expected, abs=1e-6)  # the model runs in 32 bit


@pytest.mark.parametrize("predict", MODELS)
@pytest.mark.parametrize("block_group", [None, "999999999999"], ids=["null", "unknown"])
def test_no_block_group_uses_tract(predict, block_group):
    got = predict(["mark"], ["luo"], [ZCTA], [TRACT], [block_group])
    want = predict(["mark"], ["luo"], [ZCTA], [TRACT])

    assert answer(got) == approx(answer(want))


@pytest.mark.parametrize("predict", MODELS)
def test_only_zcta_known(predict):
    got = predict(["mark"], ["luo"], [ZCTA], [None], [None])
    want = predict(["mark"], ["luo"], [ZCTA])

    assert answer(got) == approx(answer(want))


@pytest.mark.parametrize("predict", MODELS)
def test_no_zcta_uses_block_group(predict):
    got = predict(["mark"], ["luo"], [None], [TRACT], [BLOCK_GROUP])
    want = predict(["mark"], ["luo"], block_group=[BLOCK_GROUP])

    assert answer(got) == approx(answer(want))


@pytest.mark.parametrize("predict", MODELS)
def test_complete_and_incomplete_rows_together(predict):
    first, last = ["mark", "mercy", "mark"], ["luo", "smith", "garcia"]
    zcta, tract = [ZCTA] * 3, [TRACT, TRACT, None]
    block_group = [BLOCK_GROUP, None, None]
    df = predict(first, last, zcta, tract, block_group)

    assert df["last_name"].to_list() == last
    for i in range(3):
        alone = predict(
            [first[i]], [last[i]], [zcta[i]], [tract[i]], [block_group[i]]
        )
        assert answer(df, i) == approx(answer(alone))


def test_empty_text_and_null_side_by_side():
    df = pyethnicity.predict_race(
        ["mark", "mercy"], ["luo", "luo"], [ZCTA, ZCTA], ["", None], ["", None]
    )

    for i, first in enumerate(["mark", "mercy"]):
        assert answer(df, i) == approx(
            answer(pyethnicity.predict_race([first], ["luo"], [ZCTA]))
        )


@pytest.mark.parametrize("block_group", [BLOCK_GROUP, None], ids=["known", "null"])
def test_ensemble_is_the_mean_of_its_three_models(block_group):
    geo = dict(zcta=[ZCTA], tract=[TRACT], block_group=[block_group])
    parts = [
        answer(pyethnicity.predict_race_flg(["mark"], ["luo"], **geo)),
        answer(pyethnicity.bifsg(["mark"], ["luo"], **geo)),
        answer(pyethnicity.bisg(["luo"], **geo)),
    ]
    want = [sum(p) / 3 for p in zip(*parts)]

    assert answer(pyethnicity.predict_race(["mark"], ["luo"], **geo)) == approx(want)
