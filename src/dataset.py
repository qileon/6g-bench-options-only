"""Load the question files into simple arrays."""
import json
import zipfile
from dataclasses import dataclass

import numpy as np

from download import DATA

LETTERS = "ABCD"
RUN_NAMES = ["SmolLM2-135M", "Llama-3.2-1B", "Qwen2.5-1.5B", "Qwen2.5-7B"]


@dataclass
class Questions:
    options: np.ndarray   # (n, 4) option texts, in the order A to D
    answer: np.ndarray    # (n,) index of the correct option
    mission: np.ndarray   # (n,) id of the drone mission the question comes from
    task: np.ndarray      # (n,) task id, T1 to T30
    raw: list             # the original question records

    def __len__(self):
        return len(self.answer)

    def subset(self, mask):
        index = np.flatnonzero(mask)
        return Questions(self.options[index], self.answer[index], self.mission[index],
                         self.task[index], [self.raw[i] for i in index])


def normalize(text):
    return " ".join(text.lower().split())


def load_questions(name):
    raw, missions = [], []
    with zipfile.ZipFile(DATA / name) as archive:
        for info in archive.infolist():
            if info.filename.startswith("__MACOSX") or not info.filename.endswith(".json"):
                continue
            mission = json.loads(archive.read(info))
            for question in mission.get("questions", []):
                raw.append(question)
                missions.append(mission["episode_id"])
    return Questions(
        options=np.array([[q["options"][k] for k in LETTERS] for q in raw], dtype=object),
        answer=np.array([LETTERS.index(q["correct"]) for q in raw]),
        mission=np.array(missions),
        task=np.array([q["task_id"] for q in raw]),
        raw=raw,
    )


def load_run(name):
    """Answers of one language model, as published by the authors."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))["records"]
