"""Training data, the guarded test loader, and the one set of folds every run shares.

Every part is chosen on the 1,040 training conversations; the 360 test
conversations are loaded only by pipeline/final_test.py, which passes allow=FINAL_TEST.
The folds: 5-fold stratified, shuffled, seed 0, over the training conversations in conv_id order
(pipeline/metrics.folds, the earlier pilots' folds). They are made once, saved, and checked by a fingerprint.
"""

import hashlib
import json

import numpy as np

from pipeline.seconvo import views
from pipeline.metrics import folds as stratified_folds
from pipeline.config import FOLDS_FILE, N_FOLDS, SEED

N_TRAIN_CONVERSATIONS, N_TRAIN_MESSAGES = 1040, 12332
N_TEST_CONVERSATIONS, N_TEST_MESSAGES = 360, 4149
FINAL_TEST = "final_test"


def load_train():
    """(conversations, messages) of the training split, sorted by conv_id (and idx)."""
    conv, msgs = views.load()
    conv = conv[conv.split == "train"].reset_index(drop=True)
    msgs = msgs[msgs.split == "train"].reset_index(drop=True)
    if (len(conv), len(msgs)) != (N_TRAIN_CONVERSATIONS, N_TRAIN_MESSAGES):
        raise RuntimeError(f"expected {N_TRAIN_CONVERSATIONS} training conversations and {N_TRAIN_MESSAGES} "
                           f"messages, found {len(conv)} and {len(msgs)}")
    return conv, msgs


def load_test(allow=None):
    """The 360 test conversations. Only the final test may load them."""
    if allow != FINAL_TEST:
        raise PermissionError("the test conversations are loaded only by pipeline/final_test.py")
    conv, msgs = views.load()
    conv = conv[conv.split == "test"].reset_index(drop=True)
    msgs = msgs[msgs.split == "test"].reset_index(drop=True)
    if (len(conv), len(msgs)) != (N_TEST_CONVERSATIONS, N_TEST_MESSAGES):
        raise RuntimeError(f"expected {N_TEST_CONVERSATIONS} test conversations, found {len(conv)}")
    return conv, msgs


def make_folds(conv_ids, labels, n_folds=N_FOLDS, seed=SEED) -> dict:
    """{conv_id: fold} from the stratified fold function (pipeline.metrics.folds), with conversations in conv_id order."""
    conv_ids, labels = np.asarray(conv_ids), np.asarray(labels)
    order = np.argsort(conv_ids, kind="stable")
    ids = conv_ids[order]
    fold_of = {}
    for f, (_, held_out) in enumerate(stratified_folds(labels[order], n_folds, seed)):
        for i in held_out:
            fold_of[int(ids[i])] = f
    return fold_of


def fingerprint(fold_of: dict) -> str:
    blob = json.dumps(sorted((int(c), int(f)) for c, f in fold_of.items()))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def folds(conv=None, path=FOLDS_FILE) -> dict:
    """The shared {conv_id: fold} of the training conversations: made once (seed 0), then read from disk."""
    if path.exists():
        saved = json.loads(path.read_text())
        fold_of = {int(c): int(f) for c, f in saved["fold_of"].items()}
        if fingerprint(fold_of) != saved["fingerprint"]:
            raise RuntimeError(f"{path} does not match its fingerprint")
        return fold_of
    if conv is None:
        conv, _ = load_train()
    fold_of = make_folds(conv.conv_id.to_numpy(), conv.label.to_numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": SEED, "n_folds": N_FOLDS, "fingerprint": fingerprint(fold_of),
                                "fold_of": {str(c): f for c, f in sorted(fold_of.items())}}, indent=0))
    return fold_of


def fold_positions(conv_ids, fold_of: dict) -> list:
    """[(train positions, held-out positions)] into conv_ids, one pair per fold."""
    f = np.array([fold_of[int(c)] for c in conv_ids])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in sorted(set(f))]
