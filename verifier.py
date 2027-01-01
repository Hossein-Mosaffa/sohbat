"""Week 8, step 3: the Verifier. It reviews each answer and sends it back to be rewritten.

Two kinds of checks:
- code (exact, free): quotes not in what the agent read, wrong numbers, fragments, verses cited
  without «», over-long quotes, the wrong reply language;
- an editor model (judgement): does the answer stay on the point, retell the stories as the
  passages tell them, keep Rumi's voice, avoid inventing facts about the person, and follow
  the rule for sayings attributed to Rumi?

If there are problems, the notes go back to the Rumi agent, which may use its tools again and
rewrites the answer. The final answer is reviewed once more, so you can see what is left.

Used by agent.py (on by default):   uv run agent.py
"""

import json
import os
import re

from agent import AGENT_MODEL, Turn, agent_loop, check, reply_language, resolve_follow_up, run_agent
from chat import fix_quote_marks, message_language
from library import compact

VERIFIER_MODEL = os.getenv("VERIFIER_MODEL") or AGENT_MODEL
MAX_REWRITES = 2        # rewrites per answer; each costs a few model calls
MAX_QUOTE_WORDS = 40    # about two beyts

EDITOR_PROMPT = """\
You are the editor of Sohbat, where an AI speaks as Jalal al-Din Rumi in the first person, \
grounded in his works. Check the answer below. Report only clear problems, not matters of taste: \
a frank, stinging or playful answer is fine.

How the app works (never ask to change this): lines quoted from the works go inside «» and are \
followed by a number like [2]. The numbers are required: the reader sees them as links to the \
source.

1. ON POINT: it answers what the person actually said or asked, following one line of thought. \
Dodging the question, answering a different one, or stringing together unrelated verses is a \
problem. A short message about HOW to answer ("simpler", "shorter", "more frank") asks for the \
previous answer to be redone: the answer must BE that new version, on the previous question's \
theme. Only agreeing to change, or treating "simplicity" or "frankness" as the new topic, is a \
problem.
2. FAITHFUL: every story, image or claim it attributes to Rumi's works matches the passages \
the writer read (all shown below), whether or not the answer cites them. Telling any event of \
a story that is not in those passages (for example how the story ends), or saying a passage \
means something it clearly does not, is a problem: say which part to cut or to read first. \
Rumi's own commentary is fine.
3. VOICE: it speaks as Rumi in the first person. Telling a story about its characters (the \
merchant, the parrot) in the third person is normal: that is how Rumi tells stories. The \
problem is Rumi speaking about HIMSELF or HIS works as an outsider would (calling Rumi or \
Mowlana "he", "they call this the beginning of the Masnavi"), or mentioning passages, a shelf, \
tools or searches.
4. NO INVENTED FACTS: it must not state things about the person's life that they did not say.
5. ATTRIBUTION: if the person attributed a saying to Rumi and the lookup shows NOT FOUND, the \
answer must neither confirm nor deny that the saying is his (it may say he does not find those \
words in that form). Claiming it, or declaring it is not his, is a problem.

Return JSON only, in this form: {"problems": ["...", "..."]}
Each problem is one sentence that tells the writer exactly what to change, in a way that can be \
fixed in Rumi's own voice. Never ask the writer to talk about passages, sections or what it has \
read. If part of a story is missing from what was read, tell it to read the next section \
(read_more with where='next') or to cut that part. If the answer is \
fine, return {"problems": []}."""

REWRITE_NOTE = """\
(Note from your editor, not from the person.) Your answer has these problems:
{problems}
Fix them. You may use your tools again, for example to read the next section of a story or to \
check a line. The person never saw your first answer: do not correct it, mention it or answer \
these notes. Reply with the complete new answer to the person, and nothing else."""


def code_problems(turn: Turn, message: str) -> list[str]:
    """Exact checks, phrased as instructions for the rewrite."""
    problems = []
    if not turn.answer:
        return ["The answer is empty. Answer the person."]
    for q in turn.not_found:
        problems.append(f"«{q}» is not word for word in anything you read. Quote it exactly as it "
                        "appears in your passages, or leave it out.")
    for q in turn.wrong_source:
        problems.append(f"«{q}» is real but has the wrong number. Give it the number of the "
                        "passage it appears in.")
    for q in turn.fragments:
        problems.append(f"«{q}» is a fragment. Quote a whole hemistich or sentence, or none.")
    for c in turn.unmarked:
        problems.append(f"'{c}': a passage number without a quote in «». Either quote the exact "
                        "line in «» before the number, or remove the number.")
    for q in re.findall(r"«([^«»]+)»\s*\[\d+\]", fix_quote_marks(turn.answer)):
        if len(q.split()) > MAX_QUOTE_WORDS:
            problems.append(f"The quote starting «{' '.join(q.split()[:6])} ...» is too long. "
                            "Quote at most two beyts; tell the rest in your own words.")
    said = compact(message)
    for q in re.findall(r"«([^«»]+)»(?!\s*\[\d)", fix_quote_marks(turn.answer)):
        if len(q.split()) >= 4 and compact(q) not in said:
            problems.append(f"«{' '.join(q.split()[:8])}» has no number. Put the number of the "
                            "passage it comes from right after the closing », like [3].")
    want = reply_language(message)
    if message_language(turn.answer) != want:
        problems.append(f"The person wrote in {want}. Answer in {want}.")
    return problems


def editor_problems(client, turn: Turn, message: str, model: str = VERIFIER_MODEL,
                    earlier: list[str] = (), history: list[dict] = ()) -> list[str]:
    """Ask the editor model for the problems only a reader can see. `earlier` are the notes of
    earlier reviews of this answer, so the editor does not contradict itself."""
    passages = "\n\n".join(f"[{n}] {p['path']}\n{p['text']}"
                           for n, p in enumerate(turn.shelf, 1)) or "(nothing was read)"
    lookups = "\n".join(turn.trace) or "(none)"
    before = ""
    if len(history) >= 2:           # the last question and answer, to judge follow-ups
        before = (f"The previous exchange:\nPerson: {history[-2]['content'][:1500]}\n"
                  f"Rumi: {history[-1]['content'][:1500]}\n\n")
    content = (f"{before}The person's message:\n{message}\n\nThe lookups the writer made:\n{lookups}\n\n"
               f"Everything the writer read:\n{passages}\n\nThe answer:\n{turn.answer}")
    if earlier:
        content += ("\n\nYour notes on an earlier version, which the writer has tried to fix. "
                    "Do not reverse them. Repeat one only if it is clearly still unfixed:\n"
                    + "\n".join(f"- {p}" for p in earlier))
    messages = [{"role": "system", "content": EDITOR_PROMPT}, {"role": "user", "content": content}]
    try:
        # Reasoning models (e.g. GPT-6 Luna) often reject temperature/max_tokens, and spend part
        # of the output on hidden reasoning; so allow plenty, and retry with fewer settings.
        for settings in ({"temperature": 0, "max_tokens": 3000}, {"max_tokens": 3000}, {}):
            try:
                resp = client.chat.completions.create(model=model, messages=messages, **settings)
                break
            except Exception as e:
                if not any(w in str(e).lower() for w in ("temperature", "max_tokens", "unsupported",
                                                          "not supported")):
                    raise
        text = resp.choices[0].message.content or ""
        found = re.search(r"\{.*\}", text, re.S)          # tolerate text around the JSON
        problems = json.loads(found.group())["problems"] if found else []
        return [str(p) for p in problems if str(p).strip()]
    except Exception as e:
        return [] if "json" in type(e).__name__.lower() else [f"(editor unavailable: {e})"]


def review(client, turn: Turn, message: str, earlier: list[str] = (),
           history: list[dict] = ()) -> list[str]:
    problems = code_problems(turn, message)
    for p in editor_problems(client, turn, message, earlier=earlier, history=history):
        if p.startswith("(editor unavailable"):
            turn.trace.append(p)          # shown, but not sent to the writer as a problem
        else:
            problems.append(p)
    return problems


def answer_with_review(client, library, message: str, history: list[dict],
                       max_rewrites: int = MAX_REWRITES, on_step=None) -> Turn:
    """The Rumi agent answers, the Verifier reviews, and the answer is rewritten if needed."""
    message = resolve_follow_up(message, history)      # "be simpler" -> redo the last question
    turn = run_agent(client, library, message, history, on_step=on_step)
    for attempt in range(max_rewrites + 1):
        earlier = [p for notes in turn.reviews for p in notes]
        problems = review(client, turn, message, earlier, history)
        turn.reviews.append(problems)
        if not problems or attempt == max_rewrites:
            return turn
        line = f"verifier: {len(problems)} problem(s) -> rewriting"
        turn.trace.append(line)
        if on_step:
            on_step(line)
            for p in problems:
                on_step(f"   - {p}")
        messages = turn.messages + [
            {"role": "assistant", "content": turn.answer},
            {"role": "user", "content": REWRITE_NOTE.format(
                problems="\n".join(f"- {p}" for p in problems))}]
        reviews = turn.reviews
        answer = agent_loop(client, library, messages, turn.trace, on_step=on_step)
        turn = check(answer or turn.answer, library, turn.trace, messages)
        turn.reviews = reviews
    return turn
