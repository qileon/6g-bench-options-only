# 6G-Bench, options only

How many questions of an AI benchmark can you answer **without reading the question**?

[6G-Bench](https://github.com/maferrag/6G-Bench) tests how well AI models make decisions in future 6G networks. It has 3,722 multiple-choice questions, and the best model in the paper gets 82.9% of them right. This project trains a small word model that sees only the four answer options. It gets **75.5%**.

## In short

- **The options give the answer away.** A model that never sees the question scores higher than 11 of the 22 language models in the paper.
- **Single words are strong clues.** An option with "maximize" is correct in 2 of 223 cases. An option with "deferring" is correct in 70 of 91.
- **Some small models just like one letter.** SmolLM2-135M answers A for 3,721 of the 3,722 questions.
- **The training file contains the test.** 3,712 of the 3,722 evaluation questions are also in the public pool of 10,279 questions, with the same answers.

![Scores of language models and of simple methods that never read the question](docs/img/scores.png)

## How it works

1. Every option becomes a list of word and word-pair scores (TF-IDF, which gives more weight to rare words).
2. A logistic regression model learns which words appear more often in correct options.
3. For a new question, it gives each of the four options a score and picks the highest one.

The model is always tested on questions from drone missions that it did not see in training (five-fold cross-validation, grouped by mission).

![How often an option is correct when it contains a certain word](docs/img/word_clues.png)

## Is it a mistake?

These checks try to break the result:

| Check | Correct |
|---|---|
| Main result | 75.5% (95% interval: 74.0% to 77.1%) |
| Other random splits | 75.6% and 75.9% |
| Correct answers replaced with random ones | 26.5%, close to guessing |
| Tested only on task types that were not in training | 71.7% |
| Trained only on pool questions from other missions | 62.2% |

More training does not change much. With 286 questions the model already reaches 68.2%, and with 9,538 it reaches 76.3%. A version that also looks at parts of words reaches 77.2%.

![Score by number of training questions](docs/img/training_size.png)

## What this does not mean

- **It does not show that the language models cheat.** The word model learned from the correct answers of this dataset, and the tested language models did not. The result shows that a shortcut exists, not that they use it.
- **Part of the signal is real knowledge.** Careful options are often the better choice for a drone, and planning for the worst case is what the benchmark asks for.
- **It does not make 6G-Bench useless.** The authors shared the questions, the answers and the model outputs, and this check was possible only because of that. But 75.5% is a fairer starting point for comparison than 25%.

## Letters

How often each letter is chosen, compared with the answer key:

![Share of each answer letter in the answer key and for four language models](docs/img/letters.png)

## Run it

Tested with Python 3.12. The first command after the install downloads about 80 MB from the 6G-Bench repository and checks the files.

```
pip install -r requirements.txt
python src/download.py
python src/run.py
```

`run.py` takes about a minute on a laptop, needs no GPU, and saves every number on this page to [results/results.json](results/results.json). The rest is optional:

```
python src/figures.py
python -m pytest
```

| File | What it does |
|---|---|
| `src/probe.py` | The options-only model and the cross-validation |
| `src/run.py` | All tests and numbers |
| `src/figures.py` | The charts |

## Data and credit

The questions come from 6G-Bench by M. A. Ferrag, A. Lakas and M. Debbah ([paper](https://doi.org/10.1109/OJCOMS.2026.3680457), [preprint](https://arxiv.org/abs/2602.08675), [repository](https://github.com/maferrag/6G-Bench)), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is not copied here, the code downloads it from the original repository. The 82.9% score and the count of 22 models are from the preprint.

The idea of testing without the question is not new. See [Gururangan et al. (2018)](https://doi.org/10.18653/v1/N18-2017) and [Poliak et al. (2018)](https://doi.org/10.18653/v1/S18-2023).
