"""The same name gets the same answer however its accents and apostrophes are typed."""

import pytest

import pyethnicity

RACES = ["asian", "black", "hispanic", "white"]
ZCTA = "27106"

SAME = [
    ("García", "Garcia"),
    ("NÚÑEZ", "NUNEZ"),
    ("Nu\u0301n\u0303ez", "Nunez"),  # accents typed as separate characters
    ("Peña", "Pena"),
    ("Nguyễn", "Nguyen"),
    ("Đặng", "Dang"),
    ("Müller", "Muller"),
    ("Łukasiewicz", "Lukasiewicz"),
    ("O\u2019Brien", "O'Brien"),
    ("D\u2019Souza", "D'Souza"),
    ("García\u2013López", "Garcia-Lopez"),
]


def answer(df):
    return df.select(RACES).row(0)


@pytest.mark.parametrize("typed, plain", SAME)
def test_last_name(typed, plain):
    for typed_df, plain_df in [
        (pyethnicity.bisg([n], zcta=[ZCTA]) for n in (typed, plain)),
        (pyethnicity.bifsg(["mark"], [n], zcta=[ZCTA]) for n in (typed, plain)),
        (pyethnicity.predict_race_fl(["mark"], [n]) for n in (typed, plain)),
        (pyethnicity.predict_race(["mark"], [n], [ZCTA]) for n in (typed, plain)),
    ]:
        assert None not in answer(typed_df)
        assert answer(typed_df) == pytest.approx(answer(plain_df))


@pytest.mark.parametrize("typed, plain", [("José", "Jose"), ("Zoë", "Zoe")])
def test_first_name(typed, plain):
    assert answer(
        pyethnicity.bifsg([typed], ["garcia"], zcta=[ZCTA])
    ) == pytest.approx(answer(pyethnicity.bifsg([plain], ["garcia"], zcta=[ZCTA])))


@pytest.mark.parametrize("name, wrong", [("O'Hara", "Hara"), ("D'Souza", "Souza")])
def test_apostrophe_is_dropped_but_not_the_letter_before_it(name, wrong):
    joined = name.replace("'", "")
    got = answer(pyethnicity.bisg([name], zcta=[ZCTA]))

    assert got == pytest.approx(answer(pyethnicity.bisg([joined], zcta=[ZCTA])))
    assert got != pytest.approx(answer(pyethnicity.bisg([wrong], zcta=[ZCTA])))


def test_names_come_back_as_they_were_typed():
    df = pyethnicity.predict_race(["José"], ["García"], [ZCTA])

    assert df.select("first_name", "last_name").row(0) == ("José", "García")
