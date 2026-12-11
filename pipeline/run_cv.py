"""Run one named pipeline run in cross-validation on the training conversations (never the test set).

    python -m pipeline.run_cv --run design [--reader qwen] [--concept-set B]

Reads the labels tables in data/pipeline/labels/ (the reader's and, for runs that learn from true labels,
Opus's), builds the per-conversation arrays, and writes results/pipeline/cv/<run>/metrics.json
(aggregate numbers only). It refuses to run if a labels table is missing.
"""

import argparse
import json
from dataclasses import asdict, replace

import numpy as np

from pipeline.metrics import to_jsonable
from pipeline import concepts as K
from pipeline import evaluate as E
from pipeline import labels as L
from pipeline import uncertainty as U
from pipeline.config import LABELS_DIR, RESULTS, RUNS, check_wired, get_run
from pipeline.data import folds, load_train


def bundle_for(cfg, conv, msgs, concepts=None, tables=None) -> E.Bundle:
    """The training bundle for a run; `concepts` (a concept list) replaces cfg.concept_set, e.g. set B plus one
    of round 3's candidates (part 1). `tables` ({"reader": labels table}) replaces the training tables on disk, for
    conversations the card only predicts (the final test): it carries no true labels, which prediction never uses."""
    concepts = concepts if concepts is not None else K.concept_set(cfg.concept_set)
    if tables is not None:
        reader, truth = L.arrays(tables["reader"], msgs, concepts), None
    else:
        reader_path = LABELS_DIR / f"{cfg.reader}.parquet"
        if not reader_path.exists():
            raise SystemExit(f"no labels table for reader {cfg.reader!r} at {reader_path}")
        reader = L.arrays(L.read(reader_path), msgs, concepts)
        truth = None
        if cfg.train_labels == "opus":
            opus_path = LABELS_DIR / "opus.parquet"
            if not opus_path.exists():
                raise SystemExit(f"this run learns from Opus labels; none at {opus_path} yet")
            truth = L.arrays(L.read(opus_path), msgs, concepts)
    ids = conv.conv_id.to_numpy()
    P = [reader[int(c)][1] for c in ids]
    T = None if truth is None else [truth[int(c)][1] for c in ids]
    if cfg.graded_vague:        # part 3 run 3: graded levels for the set's vague concepts (the agreed weighted split)
        vague = [k for k, (_, side) in U.agreed_split().items() if side == "vague"]
        concepts, P_ext, T_ext = U.graded_bundle(concepts, P, T if T is not None else P, vague)
        P, T = P_ext, (T_ext if T is not None else None)
    return E.Bundle(conv_ids=ids, y=conv.label.to_numpy(), is_sender=[reader[int(c)][0] for c in ids],
                    P=P, concepts=concepts, T=T)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=sorted(RUNS))
    p.add_argument("--reader")
    p.add_argument("--concept-set", choices=("A", "B", "C"))
    a = p.parse_args(argv)
    cfg = get_run(a.run)
    check_wired(cfg)                     # before any data is loaded
    if a.reader:
        cfg = replace(cfg, reader=a.reader)
    if a.concept_set:
        cfg = replace(cfg, concept_set=a.concept_set)
    conv, msgs = load_train()
    result = E.cv(bundle_for(cfg, conv, msgs), cfg, folds(conv))
    out = RESULTS / "cv" / a.run
    out.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in result.items() if k not in ("oof", "models")}
    (out / "metrics.json").write_text(json.dumps(to_jsonable({"config": asdict(cfg), **keep}), indent=1))
    print(f"  {a.run}: end macro F1 {result['end']['macro_f1']:.3f}, AUROC {result['end']['auroc']:.3f} "
          f"(setting {result['setting']}) -> {out / 'metrics.json'}")
    return result


if __name__ == "__main__":
    np.seterr(over="ignore")
    main()
