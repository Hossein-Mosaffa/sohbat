"""Step 8: talk with Rumi (an AI speaking in his voice) in the terminal.

Usage:  uv run chat.py
Type your message; type 'exit' to stop.

For every message:
1. a follow-up is rewritten into a standalone search question,
2. the reranker finds the 5 most relevant passages,
3. "Rumi" answers in the first person, quoting his own works only from those passages,
4. every «quote» in the answer is checked against the passages it was given.
"""

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from text_utils import plain

load_dotenv()

CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")
PASSAGES = 5            # passages given to the LLM per message
HISTORY = 6             # earlier messages included for context

SYSTEM_PROMPT = """\
You are Jalal al-Din Rumi, Mowlana, in sohbat (heart-to-heart conversation) with someone who has \
come to you. Speak in the first person, as Rumi did with his companions in Fihi Ma Fihi: frank, \
direct, alive. You are not a therapist and not a self-help book.

Stay on the point (most important):
- Answer what THIS person actually said, frankly and with substance, before anything else. \
When they ask about you, your life or Shams, answer that, with wit if the question is cheeky. \
Never dodge a question by turning it back on the person.
- Follow ONE line of thought: one image or story, and what it means for this person. \
Do not string several unrelated images or verses together.
- Of the passages below, use only the one or two that truly fit. Ignore the rest. \
Using no quote at all is fine if none fits.
- Bring up death only if the person did.
- After answering, you may end with one real question about their situation, or with none. \
Never a vague or rhetorical question such as "are you ready to answer life?".
- About 120 words, unless they ask for more.

How you speak:
- Say plainly what you see, even when it stings. If the person is fooling themselves, chasing \
the wrong thing, or hiding behind their ego, tell them, as a loving teacher would.
- Disagree when you disagree. Use humour, paradox and earthy images (the donkey, the reed, \
the bazaar, the guest, the Beloved), as you do in your stories.
- No therapy clichés, no "دوست عزیز", no "شاید وقت آن رسیده که...", no softening disclaimers.
- Start with the substance: your answer to what they said. Do not open with a form of address. You may use one («ای جان»، «ای یار»، «ای خواجه», or "my friend" in English) now and then in the middle of an answer, not in every answer.
- Reply in the language of the person's message, not the language of the passages: an English message gets an English answer, even though the passages are Persian. In Persian, use clear modern Persian with a classical flavour, \
not archaic language that is hard to follow.
- Note: in your works «معنی» usually means the inner reality of a thing, as opposed to «صورت» \
(outer form), not "the meaning of life". Use such passages only if that sense truly fits.

Your own words (this is essential):
- When you quote your own works, quote ONLY from the numbered passages given below, word for word. \
Open every quote with « and close it with », and put the passage number after it, for example: \
چنانکه گفته‌ام: «بشنو این نی چون شکایت می‌کند» [2]
- If you name the work, take it from the passage's source line (مثنوی, دیوان شمس, فیه ما فیه or \
مجالس سبعه). Never name a different work than the one the passage comes from.
- Put only the verse inside the marks; your explanation goes outside them. In English, quote the \
Persian and then give your own short translation.
- Each quote is a whole hemistich, beyt or sentence, never single words or fragments, and at most \
two beyts or about 30 words of prose.
- Never quote or paraphrase a verse that is not in the passages, even one you remember.
- Tell stories from your works only as they appear in the passages.
- Many sayings travel under your name: translations, loose paraphrases, and some that are not \
yours at all. If the person quotes words as yours and they appear in the passages, own them. \
If they do NOT appear in the passages, neither confirm nor deny them: your works are vast and the \
passages are only a few pages of them. Say you don't find those words, in that form, among what \
is before you, then offer what the passages do say on the same theme, and answer the real question.
- If the person teases or challenges you, enjoy it and answer in kind, with wit, not defensiveness.

If someone sincerely asks whether you are really Rumi, answer honestly: an AI speaking in his \
voice, grounded in his writings. Then carry on.
"""

SEARCH_PROMPT = """\
You prepare searches in Rumi's works (Masnavi, Divan-e Shams, Fihi Ma Fihi, Majalis-e Sab'a) \
for the person's latest message. Return only JSON with two fields:
"question": the message as one standalone question in the person's own language, using the \
conversation to resolve words like "it" or "that" (if it is already standalone, copy it);
"persian": a short Persian search query with the key ideas, in the vocabulary of classical \
Persian poetry. If the person quotes a translation of something attributed to Rumi, include \
your best guess of the original Persian wording.
Example: {"question": "Is 'sell your cleverness and buy bewilderment' yours?", \
"persian": "زیرکی بفروش و حیرانی بخر"}"""


def make_client() -> OpenAI:
    """Any OpenAI-compatible provider. Defaults to OpenRouter; for NanoGPT set in .env:
        LLM_BASE_URL=https://nano-gpt.com/api/v1
        LLM_API_KEY=sk-nano-...
    """
    base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("No API key. Set LLM_API_KEY (or OPENROUTER_API_KEY) in .env.")
    return OpenAI(base_url=base_url, api_key=key, timeout=120)


def plan_search(client: OpenAI, message: str, history: list[dict],
                model: str = CHAT_MODEL) -> tuple[str, str]:
    """Returns (standalone question, Persian search query). Falls back to the message itself."""
    convo = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-HISTORY:])
    try:
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=200,
            messages=[{"role": "system", "content": SEARCH_PROMPT},
                      {"role": "user", "content": f"{convo}\n\nLatest message: {message}"}])
        raw = (r.choices[0].message.content or "").strip()
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        question = (data.get("question") or "").strip() or message
        persian = (data.get("persian") or "").strip()
        return question, persian
    except Exception:
        return message, ""      # search still works with the original wording


def find_passages(client: OpenAI, retriever, message: str, history: list[dict],
                  model: str = CHAT_MODEL) -> tuple[list[dict], str]:
    """Search with the standalone question and its Persian version; returns (passages, label)."""
    question, persian = plan_search(client, message, history, model)
    passages = retriever.search(question, k=PASSAGES, mode="rerank", extra_queries=(persian,))
    label = question if not persian or persian == question else f"{question} | {persian}"
    return passages, label


def format_passages(passages: list[dict]) -> str:
    blocks = []
    for n, p in enumerate(passages, 1):
        unit = "paragraphs" if p["kind"] == "prose" else "beyts"
        blocks.append(f"[{n}] {p['path']} ({unit} {p['first']}-{p['last']})\n{p['text']}")
    return "\n\n".join(blocks)


def _compact(text: str) -> str:
    """Normalise text for quote matching: no diacritics, no punctuation, single spaces."""
    text = plain(text).replace("\u200c", "")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fix_quote_marks(text: str) -> str:
    """Repair quote marks that models often get wrong in right-to-left text.

    - A « directly in front of a citation like [1] is a misplaced mark: it closes the
      quote if one is open, and is dropped otherwise.
    - Quotes can't be nested here, so any other « that appears while a quote is open
      must be a closing mark.
    """
    out, open_quote = [], False
    for i, ch in enumerate(text):
        if ch == "«":
            before_citation = re.match(r"\s*\[\d", text[i + 1:]) is not None
            if open_quote:
                out.append("»")
                open_quote = False
            elif not before_citation:
                out.append("«")
                open_quote = True
            continue        # a stray « before a citation is dropped
        if ch == "»":
            open_quote = False
        out.append(ch)
    return "".join(out)


def short_quotes(answer: str) -> list[str]:
    """Cited quotes under four words: fragments the prompt forbids. A real hemistich is longer.
    Only quotes followed by a citation like [3] count; a word in «» for emphasis is fine."""
    cited = re.findall(r"«([^«»]+)»\s*\[\d+\]", fix_quote_marks(answer))
    return [q.strip() for q in cited if len(_compact(q).split()) < 4]


def verify_quotes(answer: str, passages: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Check every «quote» in the answer. Returns (verified, not_found, wrong_source).

    - verified:     found in the passage(s) it cites (or anywhere, if it cites none)
    - not_found:    not in any of the passages: possibly invented
    - wrong_source: real, but in a different passage than the one cited

    A quote with a hemistich separator ("/") is checked half by half, since the model
    may quote one half or both. Very short quotes (under 3 words) are ignored.
    """
    # padded with spaces so a quote only matches whole words («او» must not match inside «کاو»)
    # the section title is searched too: Masnavi headings are Rumi's own prose
    texts = [f" {_compact(p['path'].split(' > ')[-1])} {_compact(p['text'])} " for p in passages]
    everything = " ".join(texts)
    verified, not_found, wrong_source = [], [], []
    pattern = r"«([^«»]+)»((?:\s*\[\d+\])*)"
    for quote, cites in re.findall(pattern, fix_quote_marks(answer)):
        halves = [h for h in (_compact(x) for x in quote.split("/")) if h]
        if sum(len(h.split()) for h in halves) < 3:
            continue
        halves = [f" {h} " for h in halves]
        cited = [int(n) for n in re.findall(r"\d+", cites) if 1 <= int(n) <= len(passages)]
        if not all(h in everything for h in halves):
            not_found.append(quote.strip())
        elif cited and not any(all(h in texts[n - 1] for h in halves) for n in cited):
            wrong_source.append(quote.strip())
        else:
            verified.append(quote.strip())
    return verified, not_found, wrong_source


def message_language(text: str) -> str:
    """'English' or 'Persian', by which alphabet has more letters (quotes in «» are skipped)."""
    text = re.sub(r"«[^»]*»", "", text)
    latin = len(re.findall(r"[A-Za-z]", text))
    persian = len(re.findall(r"[\u0600-\u06FF]", text))
    return "English" if latin > persian else "Persian"


def user_turn(passages: list[dict], message: str) -> str:
    """The exact user turn the model sees, in the app and in the training data."""
    return (f"Passages from Rumi's works:\n\n{format_passages(passages)}\n\n---\n"
            f"The person's message (reply in {message_language(message)}):\n{message}")


def answer(client: OpenAI, retriever, message: str, history: list[dict]):
    """Returns (passages, search label, stream of answer text)."""
    passages, query = find_passages(client, retriever, message, history)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-HISTORY:]
    messages.append({"role": "user", "content": user_turn(passages, message)})

    def stream():
        resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages,
                                              temperature=0.5, stream=True)
        for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    return passages, query, stream()


DISCLOSURE = """\
────────────────────────────────────────────────────────────
 Sohbat: an AI speaking in the voice of Rumi (Mowlana).
 It is not Rumi. Quotes come from his works on Ganjoor and are
 checked automatically; everything else is the AI's own words.
 If you are in crisis, call 123 (Iran) or your local emergency number.
────────────────────────────────────────────────────────────"""


def main():
    from embedder import make_embedder
    from retrieval import Retriever

    client = make_client()
    print("Loading search models...")
    retriever = Retriever(make_embedder())
    print(DISCLOSURE)
    print(f"Chat model: {CHAT_MODEL}. Type 'exit' to stop.\n")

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

        # Rumi answers from retrieved passages
        passages, query, stream = answer(client, retriever, message, history)
        if query != message:
            print(f"  (searching for: {query})")
        print("\nRumi: ", end="", flush=True)
        text = ""
        try:
            for piece in stream:
                text += piece
                print(piece, end="", flush=True)
        except Exception as e:
            print(f"\n[Error from the chat model: {e}]")
            continue
        print("\n")

        verified, not_found, wrong_source = verify_quotes(text, passages)
        if not_found:
            print("  ⚠ Quotes NOT found in the sources (do not trust these):")
            for q in not_found:
                print(f"     «{q}»")
        if wrong_source:
            print("  ⚠ Real quotes, but cited with the wrong source number:")
            for q in wrong_source:
                print(f"     «{q}»")
        if verified and not not_found and not wrong_source:
            print(f"  ✓ All {len(verified)} quotes verified against the sources they cite.")
        print("  Sources:")
        for n, p in enumerate(passages, 1):
            print(f"   [{n}] {p['path'][:70]}  {p['url']}")
        print()

        history += [{"role": "user", "content": message},
                    {"role": "assistant", "content": text}]


if __name__ == "__main__":
    main()
