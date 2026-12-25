import json

import numpy as np

from conftest import ROOT
from probe import OptionsOnly, folds


def toy(n=60):
    """Questions where the correct option always contains the word 'careful'."""
    random = np.random.default_rng(0)
    answer = random.integers(0, 4, n)
    options = np.array([["careful plan number one" if i == a else "bold plan number two" for i in range(4)]
                        for a in answer], dtype=object)
    return options, answer


def test_model_finds_an_obvious_clue():
    options, answer = toy()
    probe = OptionsOnly().fit(options[:40], answer[:40])
    assert (probe.predict(options[40:]) == answer[40:]).all()


def test_a_mission_is_never_on_both_sides():
    missions = np.repeat([f"mission {i}" for i in range(20)], 7)
    tested = []
    for train, test in folds(missions):
        assert not set(missions[train]) & set(missions[test])
        tested.extend(test)
    assert sorted(tested) == list(range(len(missions)))


def test_readme_numbers_match_the_results():
    r = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = [f"{r['experiments'][k]['accuracy']:.1%}" for k in
             ("main", "seed_1", "seed_2", "random_labels", "new_tasks", "other_missions",
              "data_10", "more_data", "word_parts")]
    shown += [f"{v:.1%}" for v in r["main_interval"]]
    shown += [f"{r['words'][w]['correct']} of {r['words'][w]['options']}" for w in ("maximize", "deferring")]
    shown += [f"{r['overlap'][k]:,}" for k in ("shared", "evaluation", "pool")]
    assert [number for number in shown if number not in readme] == []
