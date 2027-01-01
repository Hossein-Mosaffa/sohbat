"""Week 8, step 2: Rumi as an agent that searches his own works.

The pipeline in chat.py always hands the model the same 5 passages. Here the model gets the
Librarian's tools instead and decides for itself: what to search for (and in which book),
when to read more of a story, and whether a saying attributed to it is really in its works.

    uv run agent.py            talk in the terminal; every tool call is shown as it happens
    uv run agent.py --no-review   the same, without the Verifier (step 3)

The loop:  model -> tool calls -> results back to the model -> ... -> final answer.
Then every «quote» is checked against everything on the shelf (what the agent read).
"""

import json
import os
import re
from dataclasses import dataclass, field

from chat import (DISCLOSURE, SYSTEM_PROMPT, fix_quote_marks, make_client, message_language,
                  short_quotes, verify_quotes)
from library import TOOLS, Library

AGENT_MODEL = os.getenv("AGENT_MODEL") or os.getenv("TEACHER_MODEL") or "deepseek/deepseek-v3.2"
MAX_ROUNDS = 6          # rounds of tool calls before the agent must answer
HISTORY = 6             # earlier messages (questions and final answers) kept for context
LOOK_FIRST = ("You have not looked in your works yet, so nothing is on your shelf and you cannot "
              "quote. First search with search_rumi, or check the lines the person mentioned with "
              "find_verse. Then answer.")

# The persona and "how you speak" part of the app's prompt, then new rules for the tools.
PERSONA = SYSTEM_PROMPT.split("Your own words (this is essential):")[0] \
    .replace("Of the passages below", "Of the passages you find")

AGENT_PROMPT = PERSONA + f"""\
Your library (you have tools to look into your own works):
- Before answering, look in your works with search_rumi. Search in Persian, with your own \
vocabulary, even when the person writes in English. If the passages don't fit, search again \
with other words or in one book (masnavi for stories, fihi for plain talk). One to three \
searches are usually enough.
- If a passage you want to use breaks off in the middle of a story or a thought, call \
read_more on it BEFORE you retell or explain that story. Masnavi stories often continue in the \
next sections: keep calling read_more with where='next' until you have read how the story ends \
(the section titles say what happens). Tell only the parts of a story you have read.
- If the person quotes words as yours, call find_verse on those words first. If they are \
FOUND, own them. If NOT FOUND, neither confirm nor deny them: say you don't find those words, \
in that form, in your works, then give what your works do say on the theme.
- Never quote a verse from memory. If you remember one, check it with find_verse first.
- A short message about HOW you speak ("simpler", "shorter", "more frank", "in English") is \
about your previous answer, not a new topic: don't preach about simplicity or frankness, and \
don't say that you will change. Answer their previous question again, right now, in that way. \
Your shelf is empty at each new message, so search again for that question's theme.
- At most {MAX_ROUNDS} rounds of tool calls, then answer. Never mention tools, searches, the \
shelf, passages, sections, or what you have or have not read: you are Rumi, speaking of your \
own works.

Your own words (this is essential):
- Everything you looked up is on your shelf, numbered [1], [2], ... Quote ONLY from the shelf, \
word for word. Open every quote with « and close it with », and put its shelf number after it: \
«بشنو این نی چون شکایت می‌کند» [2]
- EVERY line of your works that you use goes inside «» with its number. Never put a shelf \
number after words that are not inside «».
- Each quote is a whole hemistich, beyt or sentence, at most two beyts or about 30 words of \
prose. To use more, quote two short parts separately and tell the rest in your own words. Your explanation goes outside the marks. In English, quote the Persian, then give your \
own short translation.
- If you name the work, take it from the passage's source line. Never name a different work.
- Tell stories from your works only as they appear on your shelf.
- If the person teases or challenges you, enjoy it and answer in kind, with wit.

If someone sincerely asks whether you are really Rumi, answer honestly: an AI speaking in his \
voice, grounded in his writings. Then carry on.
"""


# A short message about HOW to answer, not WHAT: "simpler", "be franker", "کوتاه‌تر بگو", ...
STYLE_REQUEST = re.compile(
    r"\b(simpl|short|brief|frank|blunt|plain|clear|easier|again|in english|in persian|in farsi)\w*"
    r"|ساده|کوتاه|رک|صریح|خلاصه|دوباره|روشن‌تر|راحت‌تر|به انگلیسی|به فارسی", re.I)
REPLY_IN = re.compile(r"\(reply in (English|Persian)\)")


def resolve_follow_up(message: str, history: list[dict]) -> str:
    """Models tend to treat "be simpler" as a new topic and preach about simplicity. So a short
    style request becomes an explicit instruction to answer the previous question again."""
    previous = [m["content"] for m in history if m["role"] == "user"]
    if not previous or len(message.split()) > 8 or not STYLE_REQUEST.search(message) \
            or REPLY_IN.search(message):
        return message
    if re.search(r"english|انگلیسی", message, re.I):
        lang = "English"
    elif re.search(r"persian|farsi|فارسی", message, re.I):
        lang = "Persian"
    else:
        lang = message_language(message)        # the language the person just wrote in
    return (f"{message}\n\n(This asks you to redo your previous answer, not to talk about style. "
            f"My previous question was: «{previous[-1]}». Answer it again now, in the way I just "
            f"asked, with new searches.) (reply in {lang})")


def reply_language(message: str) -> str:
    """The language the answer must be in: an explicit (reply in ...) wins."""
    found = REPLY_IN.search(message)
    return found.group(1) if found else message_language(message)


@dataclass
class Turn:
    answer: str
    shelf: list[dict]
    trace: list[str] = field(default_factory=list)       # what the agent did, step by step
    verified: list[str] = field(default_factory=list)
    not_found: list[str] = field(default_factory=list)
    wrong_source: list[str] = field(default_factory=list)
    fragments: list[str] = field(default_factory=list)
    unmarked: list[str] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)   # the full exchange, to continue it
    reviews: list[list[str]] = field(default_factory=list)  # the Verifier's notes, per attempt


def unmarked_citations(answer: str) -> list[str]:
    """Shelf numbers like [3] that do not follow a «quote»: a verse cited without quote marks,
    which the quote check cannot see. Returns the text just before each such number."""
    text = fix_quote_marks(answer)
    found = []
    for m in re.finditer(r"\[\d+\]", text):
        before = text[:m.start()].rstrip()
        if before.endswith("»") or before.endswith("]"):    # after a quote, or [1][2]
            continue
        words = re.split(r"[».!?؟\n]", before)[-1].strip() or before[-40:]
        found.append(f"{words[-80:]} {m.group()}")
    return found


def describe(name: str, args: dict, result: str, numbers: range) -> str:
    """One readable line for the trace."""
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if result.startswith(("NOT FOUND", "No passages", "There is no", "Tool error", "Unknown")):
        outcome = result.split(":")[0].split(".")[0]
    elif numbers:
        outcome = f"[{numbers.start}]" + (f"-[{numbers.stop - 1}]" if len(numbers) > 1 else "")
    else:
        again = re.search(r"already on your shelf as \[(\d+)\]", result)
        outcome = f"[{again.group(1)}] (already on the shelf)" if again else "already on the shelf"
    return f"{name}({shown}) -> {outcome}"


def agent_loop(client, library: Library, messages: list[dict], trace: list[str],
               model: str = AGENT_MODEL, on_step=None) -> str:
    """Run model -> tools -> model ... until the model answers (or the rounds run out).
    `messages` and `trace` are extended in place. Returns the answer text."""
    for round_no in range(MAX_ROUNDS + 1):
        last_round = round_no == MAX_ROUNDS
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS,
                tool_choice="none" if last_round else "auto", max_tokens=900)
        except Exception as e:
            if last_round:          # some providers refuse tool_choice="none": ask without tools
                messages.append({"role": "user", "content": "Now answer the person."})
                resp = client.chat.completions.create(model=model, messages=messages,
                                                      max_tokens=900)
            else:
                raise RuntimeError(f"The model call failed: {e}") from e
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            nudged = any(t.startswith("answered without looking") for t in trace)
            if not library.shelf and not last_round and not nudged:
                # it tried to answer from memory: send it back to the library once
                messages += [{"role": "assistant", "content": msg.content or ""},
                             {"role": "user", "content": LOOK_FIRST}]
                trace.append("answered without looking -> sent back to search first")
                if on_step:
                    on_step(trace[-1])
                continue
            return (msg.content or "").strip()
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name,
                                                      "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:
            before = len(library.shelf)
            result = library.call(c.function.name, c.function.arguments)
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"raw": c.function.arguments}
            line = describe(c.function.name, args, result, range(before + 1, len(library.shelf) + 1))
            trace.append(line)
            if on_step:
                on_step(line)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
    return ""


def check(answer: str, library: Library, trace: list[str], messages: list[dict]) -> Turn:
    """The code checks: every «quote» against everything on the shelf, and the citation rules."""
    shelf = list(library.shelf)
    verified, not_found, wrong_source = verify_quotes(answer, shelf)
    return Turn(answer=answer, shelf=shelf, trace=trace, verified=verified, not_found=not_found,
                wrong_source=wrong_source, fragments=short_quotes(answer),
                unmarked=unmarked_citations(answer), messages=messages)


def run_agent(client, library: Library, message: str, history: list[dict],
              model: str = AGENT_MODEL, on_step=None) -> Turn:
    """Let the agent research and answer one message. on_step(line) is called for each tool
    call, so a caller can show progress live."""
    library.new_turn()
    message = resolve_follow_up(message, history)
    messages = [{"role": "system", "content": AGENT_PROMPT}, *history[-HISTORY:],
                {"role": "user", "content": message}]
    trace: list[str] = []
    answer = agent_loop(client, library, messages, trace, model, on_step)
    return check(answer, library, trace, messages)


def print_checks(turn: Turn):
    for label, items in (("Quotes NOT found in what was read (do not trust these)", turn.not_found),
                         ("Real quotes, cited with the wrong number", turn.wrong_source),
                         ("Fragments instead of whole lines", turn.fragments),
                         ("Cited without quote marks (not checked)", turn.unmarked)):
        if items:
            print(f"  ⚠ {label}:")
            for q in items:
                print(f"     {q}")
    if turn.verified and not (turn.not_found or turn.wrong_source or turn.unmarked):
        print(f"  ✓ All {len(turn.verified)} quotes verified against what was read.")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", turn.answer)}
    if turn.shelf:
        print("  Read (* = cited in the answer):")
        for n, p in enumerate(turn.shelf, 1):
            mark = "*" if n in cited else " "
            unit = "paragraphs" if p["kind"] == "prose" else "beyts"
            print(f"  {mark}[{n}] {p['path'][:60]} ({unit} {p['first']}-{p['last']})  {p['url']}")


def main():
    import sys
    from embedder import make_embedder
    from retrieval import Retriever
    from verifier import VERIFIER_MODEL, answer_with_review
    review = "--no-review" not in sys.argv

    client = make_client()
    print("Loading search models and texts...")
    library = Library(Retriever(make_embedder()))
    print(DISCLOSURE)
    print(f"Agent model: {AGENT_MODEL}. "
          + (f"Verifier: {VERIFIER_MODEL}." if review else "Verifier off.")
          + " Type 'exit' to stop.\n")

    history: list[dict] = []
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower().strip(" .!?؟") in {"exit", "quit", "خروج"}:
            break
        if not message:
            continue
        try:
            step = lambda line: print(f"  · {line}")
            turn = (answer_with_review(client, library, message, history, on_step=step) if review
                    else run_agent(client, library, message, history, on_step=step))
        except Exception as e:
            print(f"[Error: {e}]\n")
            continue
        print(f"\nRumi: {turn.answer}\n")
        print_checks(turn)
        if review and turn.reviews:
            left = turn.reviews[-1]
            print("  ✓ The Verifier found no problems." if not left else
                  "  ⚠ The Verifier still sees:\n" + "\n".join(f"     - {p}" for p in left))
        print()
        history += [{"role": "user", "content": message},
                    {"role": "assistant", "content": turn.answer}]


if __name__ == "__main__":
    main()
