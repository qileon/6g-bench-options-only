"""The options-only model: it never sees the question."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_union

FOLDS = 5


def words():
    """Scores for single words and word pairs."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)


def words_and_parts():
    """Up to three words in a row, plus parts of words."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True),
    )


class OptionsOnly:
    """Give every option a score and choose the highest one."""

    def __init__(self, features=words):
        self.vectorizer = features()
        self.model = LogisticRegression(max_iter=2000)

    def fit(self, options, answer):
        target = np.zeros(options.shape, dtype=bool)
        target[np.arange(len(answer)), answer] = True
        self.model.fit(self.vectorizer.fit_transform(options.ravel()), target.ravel())
        return self

    def scores(self, options):
        features = self.vectorizer.transform(options.ravel())
        return self.model.decision_function(features).reshape(options.shape)

    def predict(self, options):
        return self.scores(options).argmax(axis=1)


def folds(groups, seed=0):
    """Questions with the same group always stay on the same side."""
    splitter = GroupKFold(FOLDS, shuffle=True, random_state=seed)
    return splitter.split(np.zeros(len(groups)), groups=groups)


def cross_validate(questions, groups=None, seed=0, features=words, answer=None,
                   fraction=1.0, extra=None):
    """Predict every question with a model that was not trained on its group."""
    groups = questions.mission if groups is None else groups
    answer = questions.answer if answer is None else answer
    random = np.random.default_rng(0)
    predicted = np.empty(len(answer), dtype=int)
    sizes = []
    for train, test in folds(groups, seed):
        if fraction < 1:
            unique = np.unique(groups[train])
            kept = random.choice(unique, int(len(unique) * fraction), replace=False)
            train = train[np.isin(groups[train], kept)]
        options, target = questions.options[train], answer[train]
        if extra is not None:
            safe = ~np.isin(extra.mission, groups[test])
            options = np.vstack([options, extra.options[safe]])
            target = np.concatenate([target, extra.answer[safe]])
        sizes.append(len(target))
        predicted[test] = OptionsOnly(features).fit(options, target).predict(questions.options[test])
    return predicted, int(np.mean(sizes))
