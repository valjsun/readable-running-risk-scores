"""Build the pipeline's inputs from the downloaded data and the local caches, with no calls and training data only:

    python -m pipeline.prepare

- data/pipeline/folds.json: the shared folds (pipeline/data.py).
- data/pipeline/labels/keywords.parquet: the keyword flags (pipeline/seconvo/flags.py) for 1-12, 14, 15.
- data/pipeline/labels/human_check20.parquet and human_dev20.parquet: SEConvo's annotations for 1-5 on the 40
  annotated training conversations, split in half (pipeline/seconvo/human.dev_and_check). Question wordings were
  tuned on dev-20 only, so readers are checked on check-20 only.
- data/pipeline/labels/qwen.parquet: Qwen3-14B's per-message labels of the 12,332 training messages (concepts 1-15
  and 16-22), a training-time comparison only (pipeline/agreement.py, and the stratified sample of
  pipeline/label_runs.py). They were made in the development repository's earlier pilots, whose labeller is not
  part of this repository, so this table is built only if their caches (pipeline/seconvo/paths.py FLAGS_LLM,
  FLAGS_ADDON and the two label caches) are in data/seconvo/. No paper number is computed from it; it only
  stratified the GPT-6.2 sample, whose labels set the concrete/vague split that part 3's run 3 uses.

Every table is validated for full coverage before it is written. Needs `python -m pipeline.seconvo.download`,
`python -m pipeline.seconvo.load` and `python -m pipeline.seconvo.flags` first.
"""

from datetime import date

import pandas as pd

from pipeline import concepts as K
from pipeline import labels as L
from pipeline.config import LABELS_DIR
from pipeline.data import fingerprint, folds, load_train
from pipeline.seconvo.human import dev_and_check
from pipeline.seconvo.paths import FLAGS, FLAGS_ADDON, FLAGS_LLM, LLM_CACHE


def main():
    conv, msgs = load_train()
    fold_of = folds(conv)
    items = msgs[["conv_id", "idx", "role"]]
    print(f"  folds: {len(fold_of)} conversations, fingerprint {fingerprint(fold_of)}")

    qwen_caches = (FLAGS_LLM, FLAGS_ADDON, LLM_CACHE / "label_v4.jsonl", LLM_CACHE / "addon_a4.jsonl")
    tables = {}
    if all(f.exists() for f in qwen_caches):
        dates = {"v4": L.cache_dates(LLM_CACHE / "label_v4.jsonl"), "a4": L.cache_dates(LLM_CACHE / "addon_a4.jsonl")}
        q = L.qwen(pd.read_parquet(FLAGS_LLM).query("split == 'train'"), pd.read_parquet(FLAGS_ADDON), dates)
        L.validate(q, items, K.concept_set("B"))
        L.write(q, LABELS_DIR / "qwen.parquet")
        tables["qwen"] = q
    else:
        print("  qwen: skipped (its per-message label caches are not in data/seconvo/; see the docstring)")

    kw = L.keywords(pd.read_parquet(FLAGS).query("split == 'train'"), labelled_on=date.today().isoformat())
    L.validate(kw, items, K.concept_set("A"))
    L.write(kw, LABELS_DIR / "keywords.parquet")
    tables["keywords"] = kw

    requests = [K.REGISTRY[K.key(n)] for n in K.REQUESTS]
    sets = dev_and_check(conv)
    for name in ("dev20", "check20"):
        h = L.human(sets[name], msgs)
        L.validate(h, items[items.conv_id.isin(sets[name])], requests)
        L.write(h, LABELS_DIR / f"human_{name}.parquet")
        print(f"  human_{name}: {len(sets[name])} conversations, {len(h)} labels, {int(h.p.sum())} yes")
    for name, t in tables.items():
        print(f"  {name}: {len(t)} labels, {t.concept.nunique()} concepts, {t[['conv_id', 'idx']].drop_duplicates().shape[0]} messages")


if __name__ == "__main__":
    main()
