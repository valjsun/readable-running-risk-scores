"""SEConvo: where the data is downloaded and cached (all under the git-ignored data/seconvo/), and its constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "seconvo"
RAW = DATA / "raw"

MESSAGES = DATA / "messages.parquet"            # one row per message (all files)
CONVERSATIONS = DATA / "conversations.parquet"  # one row per conversation, with split and label
HUMAN_INFO = DATA / "human_info.parquet"        # human message-level info requests (annotated files)
DROPPED = DATA / "dropped_ids.json"             # training conversations dropped as test duplicates
FLAGS = DATA / "flags.parquet"                  # keyword concept flags, one row per message

SEED = 0
PREFIX = 5          # "after five messages": the first 5 messages, both speakers counted
DUP_COSINE = 0.9    # TF-IDF cosine above which a training conversation counts as a test duplicate

# Zenodo record 12170260 ("SEConvo", v1.0.0, CC-BY-4.0); md5 from the record's metadata
ZENODO = "https://zenodo.org/api/records/12170260/files/{name}/content"
FILES = {
    "annotated_train.json": "554f9698257934f415a09f09698e2905",
    "annotated_test.json": "9a40f6287bd0a49c8d17693526127ebe",
    "unannotated_train.json": "9ef599ab028186a44da441364ce52acb",
    "unannotated_test.json": "5cf3c2215ea00281ce574b46d4377191",
    "README.md": "875839ea85cdf87ce505e0404d7f8414",
}

# Qwen3-14B on a GPU server (pipeline/qwen_reference.py, pipeline/qwen_pod.py)
LLM_CACHE = DATA / "llm_cache"                  # append-only JSONL, one record per LLM call
RUNPOD = ROOT / "data" / "runpod"               # pod state, endpoint key, watchdog log
# Qwen3-14B's per-message concept labels from the development repository's earlier pilots (not made by this
# repository; see pipeline/prepare.py): concepts 1-15 and 16-22
FLAGS_LLM = DATA / "flags_llm.parquet"
FLAGS_ADDON = DATA / "flags_addon.parquet"
