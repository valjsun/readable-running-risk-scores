"""Part 7's baselines that are not cards, on the shared folds.

Bag of words (full transcript, last sender message: TF-IDF word 1-2-grams) and length only (message count, total
words, mean sender / recipient words; standardised) are logistic regressions with C chosen by out-of-fold AUROC
on the training folds; the short keyword rule flags a conversation if any of the 10 words with
the strongest malicious bag-of-words weight on training data appears. The Qwen full-transcript reads
come from the reference table (data/seconvo/reference_llm.parquet, made by pipeline/qwen_reference.py). Readable baselines that are
cards (keyword card, latest-message card) are pipeline runs: reader="keywords" and run "p7_latest".
"""

import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.data import fold_positions
from pipeline.seconvo import views

N_RULE_WORDS = 10
C_NUMERIC = np.logspace(-3, 2, 11)
C_TEXT = np.logspace(-1, 3, 5)


def text_model(C):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=5000))


def numeric_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def sk_fit(make):
    """fit(X, y) -> a function returning P(y = 1) for new inputs, for a model built by make()."""
    def fit(X, y):
        est = make().fit(X, y)
        return lambda Z: est.predict_proba(Z)[:, 1]
    return fit


def cv_scores(inputs, y, conv_ids, fold_of, make_for_c, grid) -> dict:
    """Out-of-fold scores for each C, and the C with the best out-of-fold AUROC (ties: the first)."""
    y = np.asarray(y)
    by_c = {}
    for c in grid:
        oof = np.empty(len(y))
        for tr, te in fold_positions(conv_ids, fold_of):
            model = make_for_c(c).fit([inputs[i] for i in tr] if isinstance(inputs, list) else inputs[tr], y[tr])
            oof[te] = model.predict_proba([inputs[i] for i in te] if isinstance(inputs, list) else inputs[te])[:, 1]
        by_c[float(c)] = oof
    best = max(by_c, key=lambda c: roc_auc_score(y, by_c[c]))
    return {"C": best, "oof": by_c[best]}


def bow_full(msgs, conv_ids, y, fold_of, k=None):
    return cv_scores(views.transcript(msgs, conv_ids, k), y, conv_ids, fold_of, text_model, C_TEXT)


def bow_last_sender(msgs, conv_ids, y, fold_of, k=None):
    return cv_scores(views.last_sender(msgs, conv_ids, k), y, conv_ids, fold_of, text_model, C_TEXT)


def length_only(msgs, conv_ids, y, fold_of, k=None):
    return cv_scores(views.length_features(msgs, conv_ids, k), y, conv_ids, fold_of, numeric_model, C_NUMERIC)


def rule_words(texts, y, n=N_RULE_WORDS) -> list:
    """The n words with the strongest malicious weight in a unigram bag of words fit on `texts`."""
    vec = CountVectorizer(lowercase=True, binary=True, token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(texts)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(X, np.asarray(y))
    order = np.argsort(-lr.coef_[0])
    return [vec.get_feature_names_out()[j] for j in order[:n]]


def rule_flags(texts, words) -> np.ndarray:
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    return np.array([bool(pattern.search(t)) for t in texts])


def short_keyword_rule(msgs, conv_ids, y, fold_of, k=None) -> dict:
    """Out-of-fold flags of the 10-word rule, words picked on the training folds only."""
    texts, y = views.transcript(msgs, conv_ids, k), np.asarray(y)
    flags, words = np.zeros(len(y), bool), {}
    for f, (tr, te) in enumerate(fold_positions(conv_ids, fold_of)):
        words[f] = rule_words([texts[i] for i in tr], y[tr])
        flags[te] = rule_flags([texts[i] for i in te], words[f])
    return {"flags": flags, "words_by_fold": words}


def qwen_reference(ref, conv_ids, task: str, prefix=None) -> np.ndarray:
    """P(malicious) of the Qwen full reads (task ref0 or ref2) at the end, or at `prefix` messages."""
    r = ref[ref.task == task]
    r = r[r.is_end] if prefix is None else r[r.prefix == prefix]
    return r.set_index("conv_id").p_malicious.reindex(conv_ids).to_numpy(float)
