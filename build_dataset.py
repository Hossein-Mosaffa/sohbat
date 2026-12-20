"""Week 7, step 3: turn the verified answers into training and test files.

Usage:
    uv run build_dataset.py

Reads data/ft/answers.jsonl (the latest record per question counts; only "ok" answers are used)
and writes:
    data/ft/train.jsonl   examples the model learns from
    data/ft/test.jsonl    held-out questions, never trained on, for comparing models in step 4

Each example is a chat: a SHORT system prompt, the user turn (passages + question, exactly as
the app sends it) and Rumi's answer. The long prompt's rules are what the model should learn
from the examples, so the fine-tuned model doesn't need them spelled out (and training is faster).
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from chat import message_language, user_turn

ANSWERS = Path("data/ft/answers.jsonl")
TRAIN = Path("data/ft/train.jsonl")
TEST = Path("data/ft/test.jsonl")
SEED = 42
TEST_PER_THEME = 1      # one held-out question from each generated theme
TEST_SEED_PAIRS = 4     # plus a few of your own seed questions (English + Persian version together)

SHORT_SYSTEM_PROMPT = """\
You are Rumi (Mowlana), in sohbat with someone who has come to you. Speak in the first person, \
frankly, in the language of their message. Quote your works only word for word from the numbered \
passages, inside «» with the passage number, like «...» [2]."""


def group_key(rec: dict) -> str:
    """Your seed questions come in pairs (English id 1, Persian id 2, ...). A pair must stay
    together, otherwise the test question's twin would be in the training data."""
    if rec["source"] == "human":
        return f"seed-{(rec['id'] + 1) // 2}"
    return f"q-{rec['id']}"


def to_example(rec: dict) -> dict:
    return {"id": rec["id"], "lang": message_language(rec["q"]), "theme": rec["theme"],
            "messages": [{"role": "system", "content": SHORT_SYSTEM_PROMPT},
                         {"role": "user", "content": user_turn(rec["passages"], rec["q"])},
                         {"role": "assistant", "content": rec["answer"]}],
            # kept for step 4, to check the quotes of other models' answers
            "question": rec["q"], "passages": rec["passages"]}


def main():
    latest = {}
    for line in ANSWERS.open(encoding="utf-8"):
        rec = json.loads(line)
        latest[rec["id"]] = rec
    ok = [r for r in latest.values() if r["status"] == "ok"]
    print(f"{len(latest)} questions answered, {len(ok)} verified (rejected ones are left out)")

    groups = defaultdict(list)
    for r in ok:
        groups[group_key(r)].append(r)

    rng = random.Random(SEED)          # fixed seed: the same split every time you run this
    test_keys = set()
    by_theme = defaultdict(list)
    for key, recs in groups.items():
        if not key.startswith("seed"):
            by_theme[recs[0]["theme"]].append(key)
    for theme in sorted(by_theme):
        test_keys.update(rng.sample(sorted(by_theme[theme]), TEST_PER_THEME))
    seed_pairs = sorted(k for k, recs in groups.items() if k.startswith("seed") and len(recs) == 2)
    test_keys.update(rng.sample(seed_pairs, TEST_SEED_PAIRS))

    train = [to_example(r) for k, recs in groups.items() if k not in test_keys for r in recs]
    test = [to_example(r) for k, recs in groups.items() if k in test_keys for r in recs]
    rng.shuffle(train)
    test.sort(key=lambda e: e["id"])

    for path, rows in ((TRAIN, train), (TEST, test)):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    en = lambda rows: sum(message_language(e["question"]) == "English" for e in rows)
    print(f"train: {len(train)} examples ({en(train)} English) -> {TRAIN}")
    print(f"test:  {len(test)} examples ({en(test)} English) -> {TEST}")


if __name__ == "__main__":
    main()
