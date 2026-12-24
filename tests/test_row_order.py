"""Everyone in a batch gets their own answer, in the order they were sent in."""

import pytest

import pyethnicity

RACES = ["asian", "black", "hispanic", "white"]

# Invented spellings and names from the tables, each with one of five places
LAST = [a + b + c for a in "bcdfgklmnp" for b in "aeiou" for c in ["n", "ng", "s"]]
PLACES = ["27106", "33130", "78207", "02139", "96817"]
ZCTA = [PLACES[i % 5] for i in range(len(LAST))]


class SameAnswer:
    """Stands in for the name model, to keep the last test fast."""

    def get_inputs(self):
        return [type("Input", (), {"name": "x"})]

    def run(self, _, input_feed):
        return [[[0.25] * 4 for _ in input_feed["x"]]]


def by_person(df):
    return {(r["last_name"], r["zcta"]): [r[k] for k in RACES] for r in df.to_dicts()}


@pytest.mark.parametrize("model", ["bisg", "bifsg"])
def test_a_batch_gives_the_same_answers_as_one_call_each(model):
    first = [] if model == "bisg" else [["mark"] * len(LAST)]
    predict = getattr(pyethnicity, model)
    batch = by_person(predict(*first, LAST, zcta=ZCTA))

    assert len(batch) == len(LAST)
    for last, zcta in list(zip(LAST, ZCTA))[::7]:
        alone = by_person(predict(*[["mark"] for _ in first], [last], zcta=[zcta]))
        assert batch[last, zcta] == pytest.approx(alone[last, zcta])


def test_rows_come_back_in_the_order_they_went_in():
    first = ["mark"] * len(LAST)
    df = pyethnicity.predict_race(first, LAST, zcta=ZCTA, _model=SameAnswer())

    assert df["last_name"].to_list() == LAST
    assert df["zcta"].to_list() == ZCTA
