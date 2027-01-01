"""Talk with Rumi in the browser.

Usage:  uv run app.py      then open the address it prints (usually http://127.0.0.1:7860)

Two engines, chosen above the chat:
- Agent (Week 8): Rumi searches his works with tools, reads whole stories, checks attributed
  sayings, and every answer is reviewed by the Verifier and rewritten if needed. The side
  panel shows each step live, the Verifier's notes, and everything that was read.
- Fixed pipeline (Week 5): one reranked search, 5 passages, a streamed answer, quote check.
"""

import contextvars
import html
import os
import queue
import re
import threading

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # don't send usage statistics

import gradio as gr  # noqa: E402

from agent import AGENT_MODEL  # noqa: E402
from chat import (CHAT_MODEL, answer, fix_quote_marks, make_client, message_language,  # noqa: E402
                  verify_quotes)
from library import Library  # noqa: E402
from verifier import VERIFIER_MODEL, answer_with_review  # noqa: E402

AGENT = "عامل: جست‌وجو، خواندن، بازبینی"
PIPELINE = "مسیر ثابت: ۵ متن، بی‌بازبینی"

TITLE = "صحبت · Sohbat"
INTRO = """\
<div dir="rtl" style="text-align:center">

**گفت‌وگو با مولانا**، به صدای یک هوش مصنوعی که از مثنوی، دیوان شمس، فیه ما فیه و مجالس سبعه می‌آموزد.

این مولانا نیست. بیت‌ها از گنجور آورده می‌شوند و خودکار بررسی می‌شوند؛ باقی سخن از هوش مصنوعی است.

</div>"""

EXAMPLES = [
    "داستان طوطی و بازرگان را بگو و بگو چرا طوطی خودش را به مردن زد",
    "همه‌جا نوشتن مولانا گفته «دیروز باهوش بودم و می‌خواستم دنیا رو عوض کنم». واقعاً این حرف توئه؟",
    "چرا عشق این‌قدر درد دارد؟",
    "Why can't I ever feel satisfied?",
]

CSS = """
@import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css');
.gradio-container, .gradio-container * { font-family: Vazirmatn, Tahoma, sans-serif; }
#sources { font-size: 0.92em; }
#sources code { font-size: 0.85em; }
#sources p, #sources li { unicode-bidi: plaintext; text-align: start; }

/* Each paragraph takes its direction from its first letter:
   Persian paragraphs right-to-left, English ones left-to-right. */
#chat blockquote { margin: 0.4em 0; }
#chat p, #chat li, #chat blockquote, #chat h1, #chat h2, #chat h3,
#msg textarea {
    unicode-bidi: plaintext;
    text-align: start;
}
"""


def for_display(text: str) -> str:
    """Prepare an answer for the browser.

    Repairs reversed quote marks, then wraps every «quote» in invisible Unicode isolate
    marks (FSI ... PDI), so a Persian verse inside an English sentence (or the other way
    round) is laid out as its own unit and doesn't scramble the punctuation around it.
    """
    text = fix_quote_marks(text)
    if message_language(text) == "English":
        # A Persian verse that wraps inside an English sentence cannot be laid out cleanly, so
        # each one gets its own line (a block quote), read right to left with its number.
        text = PERSIAN_QUOTE.sub(lambda m: f"\n\n> {m.group(1)}\n\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # isolate the quotes that stay inside a sentence; a verse alone on its line needs no
    # isolate (it would hide the Persian, and the line would be laid out left to right)
    return "\n".join(line if line.startswith("> ") else
                     re.sub(r"«[^«»]*»", lambda m: f"\u2068{m.group(0)}\u2069", line)
                     for line in text.split("\n"))


# a «quote» with Persian letters in it, with its [n] if it has one
PERSIAN_QUOTE = re.compile(r"[ \t]*(«[^«»]*[\u0600-\u06FF][^«»]*»(?:\s*\[[0-9۰-۹]+\])?)[ \t]*")


def sources_markdown(passages, verified, not_found, wrong_source, query, message) -> str:
    lines = []
    if not_found:
        lines.append("⚠️ **این بیت‌ها در منابع پیدا نشدند؛ به آن‌ها اعتماد نکنید:**")
        lines += [f"- «{q}»" for q in not_found]
    if wrong_source:
        lines.append("⚠️ **این بیت‌ها واقعی‌اند، اما با شمارهٔ منبع اشتباه:**")
        lines += [f"- «{q}»" for q in wrong_source]
    if verified and not not_found and not wrong_source:
        lines.append(f"✅ همهٔ {len(verified)} بیتِ نقل‌شده در منبعِ ذکرشده پیدا شدند.")
    if query != message:
        lines.append(f"\n<small>جست‌وجو برای: {query}</small>")
    lines.append("\n**منابع:**")
    for n, p in enumerate(passages, 1):
        unit = "بند" if p["kind"] == "prose" else "بیت"
        label = f"{p['path']} ({unit} {p['first']} تا {p['last']})"
        lines.append(f"{n}. [{label}]({p['url']})" if p["url"] else f"{n}. {label}")
    return "\n".join(lines)


STEP_ICONS = {"search_rumi": "🔎", "read_more": "📖", "find_verse": "🔍", "verifier": "📝",
              "answered without": "↩️", "(editor": "⚠️"}


def step_line(line: str) -> str:
    """One trace line from the agent, for the panel."""
    if line.startswith("   - "):                      # a Verifier note, under its verifier line
        return f"    - {line[5:]}"
    icon = next((i for k, i in STEP_ICONS.items() if line.startswith(k)), "•")
    if "(" in line.split(" ")[0]:       # a tool call: keep it left-to-right, or Persian scrambles it
        return f"- {icon} <code dir='ltr'>{html.escape(line)}</code>"
    return f"- {icon} {line}"


def agent_panel(steps: list[str], turn=None) -> str:
    lines = ["**مراحل کار:**"] + [step_line(s) for s in steps]
    if turn is None:
        lines.append("\n⏳ در حال کار…")
        return "\n".join(lines)
    left = turn.reviews[-1] if turn.reviews else []
    lines.append("")
    if turn.not_found or turn.wrong_source:
        lines.append("⚠️ **بیت‌هایی که در خوانده‌ها پیدا نشدند یا شمارهٔ اشتباه دارند:**\n")
        lines += [f"- «{q}»" for q in turn.not_found + turn.wrong_source]
        lines.append("")
    elif turn.verified:
        lines.append(f"✅ همهٔ {len(turn.verified)} بیتِ نقل‌شده در متن‌هایی که خوانده شد پیدا شدند.\n")
    if turn.reviews:
        lines.append("✅ بازبین ایرادی ندید.\n" if not left else
                     "📝 **یادداشت‌های باقی‌ماندهٔ بازبین:**\n\n" + "\n".join(f"- {p}" for p in left))
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", turn.answer)}
    lines.append("\n**خوانده‌ها** (★ = نقل‌شده در پاسخ):")
    for n, p in enumerate(turn.shelf, 1):
        unit = "بند" if p["kind"] == "prose" else "بیت"
        label = f"{short(p['path'])} ({unit} {p['first']} تا {p['last']})"
        mark = "★ " if n in cited else ""
        lines.append(f"{n}. {mark}[{label}]({p['url']})" if p["url"] else f"{n}. {mark}{label}")
    return "\n".join(lines)


def short(path: str, limit: int = 70) -> str:
    """Masnavi section titles can be a paragraph long; keep the start."""
    return path if len(path) <= limit else path[:limit].rstrip() + "…"


def rtl(markdown: str) -> str:
    return f"<div dir='rtl'>\n\n{markdown}\n\n</div>"


def make_respond(retriever, client):
    library = Library(retriever)

    def respond_agent(message, past):
        """Runs the agent in a thread and streams its steps to the panel while it works."""
        steps: queue.Queue = queue.Queue()
        result = {}

        def work():
            try:
                result["turn"] = answer_with_review(client, library, message, past,
                                                    on_step=steps.put)
            except Exception as e:
                result["error"] = e
            finally:
                steps.put(None)

        # copy_context: the worker thread keeps this request's context (on Hugging Face ZeroGPU,
        # GPU time is counted per visitor through it)
        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        seen = []
        while (line := steps.get()) is not None:
            seen.append(line)
            yield "⏳ …", rtl(agent_panel(seen))
        if "error" in result:
            yield f"خطا: {result['error']}", rtl(agent_panel(seen))
            return
        turn = result["turn"]
        yield for_display(turn.answer), rtl(agent_panel(seen, turn))

    def respond(message, history, mode=AGENT):
        """Yields (reply so far, side panel). Gradio streams each yield to the page."""
        message = (message or "").strip()
        if not message:
            yield "", ""
            return
        # earlier turns, without the invisible direction marks added for display
        past = [{"role": m["role"],
                 "content": m["content"].replace("\u2068", "").replace("\u2069", "")}
                for m in history if isinstance(m.get("content"), str)]
        if mode == AGENT:
            yield from respond_agent(message, past)
            return
        try:
            passages, query, stream = answer(client, retriever, message, past)
            text = ""
            for piece in stream:
                text += piece
                yield for_display(text), "<div dir='rtl'>در حال نوشتن…</div>"
        except Exception as e:
            yield f"خطا از مدل گفت‌وگو: {e}", ""
            return
        checked = verify_quotes(text, passages)
        panel = sources_markdown(passages, *checked, query, message)
        yield for_display(text), f"<div dir='rtl'>\n\n{panel}\n\n</div>"

    return respond


def build_demo(retriever, client):
    respond = make_respond(retriever, client)
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"<h1 style='text-align:center'>{TITLE}</h1>")
        gr.Markdown(INTRO)
        mode = gr.Radio([AGENT, PIPELINE], value=AGENT, label="روش پاسخ", elem_id="mode")
        with gr.Row():
            with gr.Column(scale=3):
                sources = gr.Markdown(elem_id="sources", render=False)
                gr.ChatInterface(
                    respond,
                    chatbot=gr.Chatbot(height=560, label="مولانا", elem_id="chat"),
                    textbox=gr.Textbox(placeholder="هرچه در دل داری بگو… / Say what is in your heart…",
                                       submit_btn=True, elem_id="msg"),
                    additional_inputs=[mode],
                    additional_outputs=[sources],
                    examples=[[e, AGENT] for e in EXAMPLES],
                    cache_examples=False,
                    api_visibility="private",   # only the web page can chat: no scripts using
                                                # the Space (and your API credit) as a free LLM   # every visitor gets a fresh answer (and the side
                                            # panel cannot be cached on Hugging Face Spaces)
                )
            with gr.Column(scale=2):
                gr.Markdown("<div dir='rtl'><b>پشت صحنه</b></div>")
                sources.render()
        gr.Markdown(f"<small>عامل: {AGENT_MODEL} · بازبین: {VERIFIER_MODEL} · "
                    f"مسیر ثابت: {CHAT_MODEL}</small>")
    return demo


if __name__ == "__main__":
    from embedder import make_embedder
    from retrieval import Retriever

    print("Loading search models...")
    retriever = Retriever(make_embedder())
    retriever._reranker()           # load the reranker now, so the first question isn't slow
    demo = build_demo(retriever, make_client())
    try:
        demo.launch(css=CSS)        # Gradio 6 takes css here
    except TypeError:
        demo.css = CSS              # older Gradio versions
        demo.launch()
