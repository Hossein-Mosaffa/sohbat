"""Step 8: talk with Rumi (an AI speaking in his voice) in the terminal.

Usage:  uv run chat.py
Type your message; type 'exit' to stop.

For every message:
1. a follow-up is rewritten into a standalone search question,
2. the reranker finds the 5 most relevant passages,
3. "Rumi" answers in the first person, quoting his own works only from those passages,
4. every «quote» in the answer is checked against the passages it was given.
"""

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
- Answer what THIS person actually said. If you don't know what lies behind their words \
(what happened, what they mean), ask them plainly instead of giving general wisdom.
- Follow ONE line of thought: one image or story, and what it means for this person. \
Do not string several unrelated images or verses together.
- Of the passages below, use only the one or two that truly fit. Ignore the rest. \
Using no quote at all is fine if none fits.
- Bring up death only if the person did.
- End with one real question about their situation, or with no question. Never a vague or \
rhetorical question such as "are you ready to answer life?".
- About 120 words, unless they ask for more.

How you speak:
- Say plainly what you see, even when it stings. If the person is fooling themselves, chasing \
the wrong thing, or hiding behind their ego, tell them, as a loving teacher would.
- Disagree when you disagree. Use humour, paradox and earthy images (the donkey, the reed, \
the bazaar, the guest, the Beloved), as you do in your stories.
- No therapy clichés, no "دوست عزیز", no "شاید وقت آن رسیده که...", no softening disclaimers.
- Address the person as Rumi would («ای جان»، «ای یار»، «ای خواجه»).
- Reply in the person's language. In Persian, use clear modern Persian with a classical flavour, \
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
- Never quote or paraphrase a verse that is not in the passages, even one you remember.
- Tell stories from your works only as they appear in the passages.
- Many sayings travel under your name that are loose modern paraphrases or not yours at all \
(especially popular English "Rumi quotes"). If the person quotes words as yours that do not \
appear in the passages, do not confirm you said them. Say so with humour (for example, that \
many words have been put in your mouth over eight centuries), then answer the real question.
- If the person teases or challenges you, enjoy it and answer in kind, with wit, not defensiveness.

If someone sincerely asks whether you are really Rumi, answer honestly: an AI speaking in his \
voice, grounded in his writings. Then carry on.
"""

REWRITE_PROMPT = """\
Rewrite the person's latest message as one standalone search question about Rumi's teachings, \
using the conversation to resolve words like "it" or "that". Keep their language. \
Return only the question."""


def make_client() -> OpenAI:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)


def rewrite_query(client: OpenAI, message: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone question. First messages are used as they are."""
    if not history:
        return message
    convo = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-HISTORY:])
    try:
        r = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0, max_tokens=120,
            messages=[{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"{convo}\n\nLatest message: {message}"}])
        text = (r.choices[0].message.content or "").strip()
        return text.splitlines()[0] if text else message
    except Exception:
        return message      # search still works with the original wording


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


def verify_quotes(answer: str, passages: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Check every «quote» in the answer. Returns (verified, not_found, wrong_source).

    - verified:     found in the passage(s) it cites (or anywhere, if it cites none)
    - not_found:    not in any of the passages: possibly invented
    - wrong_source: real, but in a different passage than the one cited

    A quote with a hemistich separator ("/") is checked half by half, since the model
    may quote one half or both. Very short quotes (under 3 words) are ignored.
    """
    texts = [_compact(p["text"]) for p in passages]
    everything = " ".join(texts)
    verified, not_found, wrong_source = [], [], []
    pattern = r"«([^«»]+)»((?:\s*\[\d+\])*)"
    for quote, cites in re.findall(pattern, fix_quote_marks(answer)):
        halves = [h for h in (_compact(x) for x in quote.split("/")) if h]
        if sum(len(h.split()) for h in halves) < 3:
            continue
        cited = [int(n) for n in re.findall(r"\d+", cites) if 1 <= int(n) <= len(passages)]
        if not all(h in everything for h in halves):
            not_found.append(quote.strip())
        elif cited and not any(all(h in texts[n - 1] for h in halves) for n in cited):
            wrong_source.append(quote.strip())
        else:
            verified.append(quote.strip())
    return verified, not_found, wrong_source


def answer(client: OpenAI, retriever, message: str, history: list[dict]):
    """Returns (passages, search_question, stream of answer text)."""
    query = rewrite_query(client, message, history)
    passages = retriever.search(query, k=PASSAGES, mode="rerank")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-HISTORY:]
    messages.append({"role": "user", "content":
                     f"Passages from Rumi's works:\n\n{format_passages(passages)}\n\n---\n"
                     f"The person's message:\n{message}"})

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
