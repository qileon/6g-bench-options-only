"""Draw the charts in docs/img from results/results.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from run import RESULTS

IMAGES = RESULTS.parent.parent / "docs" / "img"
BLUE, ORANGE, GRAY = "#0b7ab8", "#b8601b", "#6b6b6b"
INK, MUTED, GRID = "#1f1f1f", "#555555", "#e6e6e6"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": "#b5b5b5", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(figure, name):
    figure.savefig(IMAGES / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def scores(r):
    main, rules, runs = r["experiments"]["main"]["accuracy"], r["simple_rules"], r["language_models"]
    rows = [  # the first score is reported in the 6G-Bench paper
        ("Llama 4 Maverick (best in the paper)", 0.829, GRAY),
        ("Word model, options only", main, BLUE),
        ("Qwen2.5-7B", runs["Qwen2.5-7B"]["accuracy"], GRAY),
        ("Qwen2.5-1.5B", runs["Qwen2.5-1.5B"]["accuracy"], GRAY),
        ("Always pick the longest option", rules["longest_option"], BLUE),
        ("Llama-3.2-1B", runs["Llama-3.2-1B"]["accuracy"], GRAY),
        ("Always answer B", rules["always_B"], BLUE),
        ("Random guess", rules["random_guess"], BLUE)][::-1]
    figure, axis = plt.subplots(figsize=(8.6, 4.3))
    axis.barh([x[0] for x in rows], [100 * x[1] for x in rows], color=[x[2] for x in rows], height=0.58)
    for i, (_, value, _) in enumerate(rows):
        axis.text(100 * value + 1, i, f"{value:.1%}", va="center", weight="bold")
    axis.set(xlim=(0, 100), xlabel=f"Correct answers on the {r['questions']:,} evaluation questions (%)")
    axis.grid(axis="x", color=GRID)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.legend(handles=[Patch(color=GRAY, label="Language model, reads the question"),
                         Patch(color=BLUE, label="Never reads the question")],
                frameon=False, loc="lower right")
    save(figure, "scores.png")


def word_clues(r):
    rows = sorted(((w, 100 * v["correct"] / v["options"]) for w, v in r["words"].items()), key=lambda x: x[1])
    figure, axis = plt.subplots(figsize=(8.6, 4.5))
    for i, (_, share) in enumerate(rows):
        above = share > 25
        axis.plot([25, share], [i, i], color=BLUE if above else ORANGE, linewidth=2)
        axis.plot(share, i, "o", color=BLUE if above else ORANGE, markersize=8)
        axis.text(share + (2 if above else -2), i, f"{share:.0f}%", va="center", ha="left" if above else "right")
    axis.axvline(25, color=GRAY, linewidth=1)
    axis.text(26, len(rows) - 0.35, "25%: no signal", color=MUTED, fontsize=9.5)
    axis.set(xlim=(-6, 100), ylim=(-0.6, len(rows)), yticks=range(len(rows)), yticklabels=[f'"{w}"' for w, _ in rows],
             xticks=[0, 25, 50, 75, 100], xlabel="How often an option with this word is the correct answer (%)")
    axis.tick_params(length=0)
    axis.spines["left"].set_visible(False)
    save(figure, "word_clues.png")


def letters(r):
    panels = [("Answer key", r["answer_key_letters"])] + [(n, v["letters"]) for n, v in r["language_models"].items()]
    figure, axes = plt.subplots(1, len(panels), figsize=(10, 2.9), sharey=True)
    for axis, (name, shares) in zip(axes, panels):
        values = [100 * v for v in shares.values()]
        axis.bar(list(shares), values, color=GRAY if name == "Answer key" else BLUE, width=0.62)
        for i, value in enumerate(values):
            axis.text(i, value + 2, "<1" if 0 < value < 0.5 else f"{value:.0f}", ha="center", fontsize=9.5)
        axis.set_title(name, fontsize=10.5, weight="bold")
        axis.set(ylim=(0, 110), yticks=[])
        axis.tick_params(length=0)
        axis.spines["left"].set_visible(False)
    axes[0].set_ylabel("Share of answers (%)")
    save(figure, "letters.png")


def training_size(r):
    runs = [r["experiments"][k] for k in ("data_10", "data_25", "data_50", "data_75", "main", "more_data")]
    x, y = [v["train_questions"] for v in runs], [100 * v["accuracy"] for v in runs]
    figure, axis = plt.subplots(figsize=(8.6, 3.6))
    axis.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=8)
    for i, (a, b) in enumerate(zip(x, y)):
        axis.annotate(f"{b:.1f}%", (a, b), (0, 9 if i else -20), textcoords="offset points",
                      ha="center", weight="bold")
    axis.axhline(25, color=GRAY, linewidth=1)
    axis.text(x[-1], 27, "Random guess", color=MUTED, ha="right", fontsize=9.5)
    axis.set(ylim=(0, 100), xlim=(-200, 10100), xlabel="Questions used for training", ylabel="Correct answers (%)")
    axis.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    save(figure, "training_size.png")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    for draw in (scores, word_clues, letters, training_size):
        draw(data)
    print("Saved", len(list(IMAGES.glob("*.png"))), "charts")
