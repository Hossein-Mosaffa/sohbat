"""Week 7, step 2: write Rumi's answer for each question, from real passages.

Usage:
    uv run make_answers.py --limit 10              # trial: the first 10 not yet answered
    uv run make_answers.py --ids 1 2 17 505 520    # specific questions
    uv run make_answers.py                         # everything not yet answered
    uv run make_answers.py --redo-rejected         # try the rejected ones again
    uv run make_answers.py --workers 5             # 5 questions at once (same cost, same answers)

For each question: reranked search -> teacher model answers as Rumi -> every quote is checked
against the passage it cites. If a quote fails, the teacher gets one retry with feedback.
Answers that still fail are saved as "rejected" and are not used for training.

Output (appended, so the script can be stopped and resumed):
    data/ft/answers.jsonl   one record per attempt; the LATEST record for each question id counts
    data/ft/review.md       the same answers, easy to read and judge
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from chat import SYSTEM_PROMPT, find_passages, format_passages, make_client, short_quotes, verify_quotes

load_dotenv()

# The teacher's licence must allow training other models on its outputs. DeepSeek V3.1/V3.2
# are MIT-licensed. The id "deepseek/deepseek-v3.2" works on OpenRouter and NanoGPT; the API
# provider is set with LLM_BASE_URL and LLM_API_KEY in .env (see chat.make_client).
TEACHER = os.getenv("TEACHER_MODEL", "deepseek/deepseek-v3.2")
MAX_TOKENS = 700      # a ~120-word answer needs far less; a cap also keeps OpenRouter's credit check low
QUESTIONS = Path("data/ft/questions.jsonl")
ANSWERS = Path("data/ft/answers.jsonl")
REVIEW = Path("data/ft/review.md")

RETRY_NOTE = """\
Some quotes in your answer could not be verified:
{problems}
Rewrite the answer. Quote ONLY whole hemistichs or sentences that appear exactly in the passages, \
with the correct passage number, or leave the quote out. Keep everything else in the same spirit."""


def user_message(passages: list[dict], question: str) -> str:
    """The exact user turn the model sees, in the app and in training."""
    return (f"Passages from Rumi's works:\n\n{format_passages(passages)}\n\n---\n"
            f"The person's message:\n{question}")


def write_answer(llm, passages, question):
    """Returns (answer, verified, problems, attempts)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(passages, question)}]
    for attempt in (1, 2):
        r = llm.chat.completions.create(model=TEACHER, messages=messages, temperature=0.7,
                                        max_tokens=MAX_TOKENS)
        answer = (r.choices[0].message.content or "").strip()
        if not answer:
            problems = ["empty answer"]
            continue
        verified, not_found, wrong = verify_quotes(answer, passages)
        problems = ([f"not found in any passage: «{q}»" for q in not_found] +
                    [f"real, but cited with the wrong passage number: «{q}»" for q in wrong] +
                    [f"a fragment, not a full hemistich or sentence: «{q}»" for q in short_quotes(answer)])
        if not problems:
            return answer, verified, [], attempt
        messages += [{"role": "assistant", "content": answer},
                     {"role": "user", "content": RETRY_NOTE.format(problems="\n".join(problems))}]
    return answer, verified, problems, 2


class LockedRetriever:
    """Lets several threads share one retriever: searches run one at a time (the models
    on your CPU are not built for parallel use), while the API calls run in parallel."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.lock = threading.Lock()
        self.seconds = 0.0          # total time spent searching, to show where the time goes

    def search(self, *args, **kwargs):
        with self.lock:
            t = time.time()
            try:
                return self.retriever.search(*args, **kwargs)
            finally:
                self.seconds += time.time() - t


FATAL = (("not a valid model", "no endpoints", "model not found", "does not exist", "invalid model"),
         ("402", "insufficient", "balance"),
         ("401", "unauthorized", "invalid api key"))
FATAL_MSG = ("Model {model!r} not found at your API provider. Check the exact model id and set "
             "TEACHER_MODEL in .env.",
             "Not enough credit at your API provider. Add credit and run again; finished answers are kept.",
             "The API key was rejected. Check LLM_API_KEY in .env.")


def fatal_message(e: Exception) -> str | None:
    msg = str(e).lower()
    for words, text in zip(FATAL, FATAL_MSG):
        if any(w in msg for w in words):
            return text.format(model=TEACHER)
    return None


def answer_one(llm, retriever, q):
    hits, search = find_passages(llm, retriever, q["q"], [], model=TEACHER)
    answer, verified, problems, attempts = write_answer(llm, hits, q["q"])
    return {**q, "model": TEACHER, "search": search, "answer": answer, "verified": verified,
            "problems": problems, "attempts": attempts,
            "status": "ok" if not problems else "rejected",
            "passages": [{k: h[k] for k in ("chunk_id", "path", "url", "kind",
                                            "first", "last", "text")} for h in hits]}


def review_entry(rec: dict) -> str:
    status = "✅ verified" if rec["status"] == "ok" else "❌ " + "; ".join(rec["problems"])
    sources = "\n".join(f"{n}. {p['path']} — {p['url']}" for n, p in enumerate(rec["passages"], 1))
    return (f"## {rec['id']} · {rec['theme']}\n\n**Q:** {rec['q']}\n\n"
            f"<small>search: {rec.get('search', '')}</small>\n\n{rec['answer']}\n\n"
            f"*{status} · {len(rec['verified'])} quotes · attempt {rec['attempts']} · {rec['model']}*\n\n"
            f"<details><summary>sources</summary>\n\n{sources}\n\n</details>\n\n---\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="answer at most this many questions")
    ap.add_argument("--ids", type=int, nargs="+", help="answer only these question ids")
    ap.add_argument("--redo-rejected", action="store_true")
    ap.add_argument("--redo", action="store_true", help="answer --ids again even if already answered")
    ap.add_argument("--workers", type=int, default=1, help="questions answered at the same time")
    args = ap.parse_args()

    questions = [json.loads(l) for l in QUESTIONS.open(encoding="utf-8") if l.strip()]
    done = {}
    if ANSWERS.exists():
        for l in ANSWERS.open(encoding="utf-8"):
            rec = json.loads(l)
            done[rec["id"]] = rec["status"]

    todo = [q for q in questions
            if (args.ids is None or q["id"] in args.ids)
            and (q["id"] not in done or (args.redo_rejected and done[q["id"]] != "ok")
                 or (args.redo and args.ids))]
    if args.limit:
        todo = todo[:args.limit]
    print(f"Teacher: {TEACHER} | {len(done)} already answered | {len(todo)} to do")
    if not todo:
        return

    from embedder import make_embedder
    from retrieval import Retriever
    print("Loading search models...")
    retriever = LockedRetriever(Retriever(make_embedder()))
    # more automatic retries (with growing waits) for rate limits when several requests run at once
    llm = make_client().with_options(max_retries=6)

    ok = rejected = 0
    started = time.time()
    # answers.jsonl keeps everything; review.md shows only this run, so it's easy to read.
    # Only this main thread writes the files; the workers just return records.
    with ANSWERS.open("a", encoding="utf-8") as out, REVIEW.open("w", encoding="utf-8") as review, \
            ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(answer_one, llm, retriever, q): q for q in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            q = futures[fut]
            try:
                rec = fut.result()
            except Exception as e:
                print(f"[{i}/{len(todo)}] id {q['id']}: error {e} (will retry next run)")
                if (fatal := fatal_message(e)):
                    for f in futures:
                        f.cancel()
                    raise SystemExit(fatal)
                continue
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            review.write(review_entry(rec))
            review.flush()
            ok += rec["status"] == "ok"
            rejected += rec["status"] != "ok"
            mark = "ok" if rec["status"] == "ok" else "REJECTED"
            print(f"[{i}/{len(todo)}] id {q['id']}: {mark} "
                  f"({len(rec['verified'])} quotes, attempt {rec['attempts']})")

    minutes = (time.time() - started) / 60
    print(f"\nDone: {ok} ok, {rejected} rejected in {minutes:.1f} min "
          f"(search took {retriever.seconds / 60:.1f} min of that). Read them in {REVIEW}")


if __name__ == "__main__":
    main()
