"""Run every test and save the numbers to results/results.json."""
import json
import re
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from dataset import LETTERS, RUN_NAMES, load_questions, load_run, normalize
from probe import OptionsOnly, cross_validate, words_and_parts

RESULTS = Path(__file__).resolve().parent.parent / "results" / "results.json"
WORDS = ["deferring", "worst", "cap", "reduced", "onboard", "because", "all", "since",
         "assuming", "full", "average", "maximize"]


def tied_accuracy(questions, score):
    """Accuracy of 'choose the option with the highest score'; ties share the point."""
    total = 0.0
    for options, answer in zip(questions.options, questions.answer):
        values = [score(option) for option in options]
        best = [i for i, value in enumerate(values) if value == max(values)]
        total += (answer in best) / len(best)
    return total / len(questions)


def word_clues(questions):
    clues = {}
    for word in WORDS:
        pattern = re.compile(rf"\b{word}\b", re.IGNORECASE)
        found = np.array([[bool(pattern.search(o)) for o in row] for row in questions.options])
        correct = int(found[np.arange(len(questions)), questions.answer].sum())
        clues[word] = {"options": int(found.sum()), "correct": correct}
    return clues


def switch_to_urllc(questions):
    pattern = re.compile(r"\s*(immediately )?switch (immediately )?to URLLC", re.IGNORECASE)
    found = np.array([[bool(pattern.match(o)) for o in row] for row in questions.options])
    correct = int(found[np.arange(len(questions)), questions.answer].sum())
    return {"options": int(found.sum()), "correct": correct}


def letter_shares(letters):
    letters = list(letters)
    return {k: letters.count(k) / len(letters) for k in LETTERS}


def mission_interval(questions, hit, rounds=1000):
    """95% interval, drawing whole missions again and again."""
    random = np.random.default_rng(1)
    groups = [np.flatnonzero(questions.mission == m) for m in np.unique(questions.mission)]
    means = [np.concatenate([hit[groups[i]] for i in random.integers(0, len(groups), len(groups))]).mean()
             for _ in range(rounds)]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def pool_overlap(evaluation, pool):
    in_pool = {normalize(q["question"]): q for q in pool.raw}
    same = [in_pool.get(normalize(q["question"])) for q in evaluation.raw]
    return {
        "evaluation": len(evaluation),
        "pool": len(pool),
        "shared": sum(p is not None and p["options"] == q["options"] and p["correct"] == q["correct"]
                      for p, q in zip(same, evaluation.raw)),
    }


def main():
    start = time.time()
    evaluation, pool = load_questions("eval.zip"), load_questions("pool.zip")
    known = {normalize(q["question"]) for q in evaluation.raw}
    unused = pool.subset([normalize(q["question"]) not in known for q in pool.raw])
    other_missions = unused.subset(~np.isin(unused.mission, evaluation.mission))
    random_answers = np.random.default_rng(0).integers(0, 4, len(evaluation))

    jobs = {
        "main": {},
        "seed_1": {"seed": 1},
        "seed_2": {"seed": 2},
        "random_labels": {"answer": random_answers},
        "new_tasks": {"groups": evaluation.task},
        "data_10": {"fraction": 0.10},
        "data_25": {"fraction": 0.25},
        "data_50": {"fraction": 0.50},
        "data_75": {"fraction": 0.75},
        "more_data": {"extra": unused},
        "word_parts": {"features": words_and_parts},
    }
    outputs = dict(zip(jobs, Parallel(n_jobs=4)(
        delayed(cross_validate)(evaluation, **options) for options in jobs.values())))
    experiments = {}
    for name, (predicted, size) in outputs.items():
        truth = random_answers if name == "random_labels" else evaluation.answer
        experiments[name] = {"accuracy": float((predicted == truth).mean()), "train_questions": size}
    transfer = OptionsOnly().fit(other_missions.options, other_missions.answer)
    experiments["other_missions"] = {
        "accuracy": float((transfer.predict(evaluation.options) == evaluation.answer).mean()),
        "train_questions": len(other_missions)}

    hit = outputs["main"][0] == evaluation.answer
    runs = {}
    for name in RUN_NAMES:
        records = load_run(name)
        runs[name] = {"accuracy": sum(r["correct_flag"] for r in records) / len(records),
                      "letters": letter_shares(r["pred"] for r in records)}
    qwen = {(r["episode_id"], normalize(r["question"])): r["correct_flag"] for r in load_run("Qwen2.5-7B")}
    qwen = np.array([qwen[m, normalize(q["question"])] for m, q in zip(evaluation.mission, evaluation.raw)])

    results = {
        "questions": len(evaluation),
        "experiments": experiments,
        "main_interval": mission_interval(evaluation, hit),
        "simple_rules": {"longest_option": tied_accuracy(evaluation, len),
                         "always_B": float((evaluation.answer == 1).mean()),
                         "random_guess": 0.25},
        "words": word_clues(evaluation),
        "switch_to_urllc": switch_to_urllc(evaluation),
        "answer_key_letters": letter_shares(LETTERS[i] for i in evaluation.answer),
        "language_models": runs,
        "qwen_7b": {"when_probe_is_right": float(qwen[hit].mean()),
                    "when_probe_is_wrong": float(qwen[~hit].mean())},
        "overlap": {**pool_overlap(evaluation, pool), "unused_pool": len(unused)},
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, value in experiments.items():
        print(f"{name:15} {value['accuracy']:.1%}  ({value['train_questions']} training questions)")
    print(f"Saved {RESULTS.name} in {time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
