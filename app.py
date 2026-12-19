"""Step 9: talk with Rumi in the browser.

Usage:  uv run app.py      then open the address it prints (usually http://127.0.0.1:7860)

Same engine as chat.py: reranked search over Rumi's works, the Rumi prompt, and quote
checking. The panel under the chat shows the sources of the latest answer, with links
to Ganjoor, and whether each quote was found in the source it cites.
"""

import os
import re

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # don't send usage statistics

import gradio as gr  # noqa: E402

from chat import CHAT_MODEL, answer, fix_quote_marks, make_client, verify_quotes  # noqa: E402

TITLE = "صحبت · Sohbat"
INTRO = """\
<div dir="rtl" style="text-align:center">

**گفت‌وگو با مولانا**، به صدای یک هوش مصنوعی که از مثنوی، دیوان شمس، فیه ما فیه و مجالس سبعه می‌آموزد.

Chat with Rumi, in the voice of an AI that learns from the Masnavi, Divan-e Shams, Fihi Ma Fihi, and Majalis-e Sab’a

</div>"""

EXAMPLES = [
    "احساس می‌کنم زندگی‌ام معنایی ندارد",
    "از مرگ می‌ترسم",
    "چرا عشق این‌قدر درد دارد؟",
    "Why can't I ever feel satisfied?",
]

CSS = """
@import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css');
.gradio-container, .gradio-container * { font-family: Vazirmatn, Tahoma, sans-serif; }
#sources { font-size: 0.92em; }

/* Each paragraph takes its direction from its first letter:
   Persian paragraphs right-to-left, English ones left-to-right. */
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
    return re.sub(r"«[^«»]*»", lambda m: f"\u2068{m.group(0)}\u2069", text)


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


def make_respond(retriever, client):
    def respond(message, history):
        """Yields (reply so far, sources panel). Gradio streams each yield to the page."""
        message = (message or "").strip()
        if not message:
            yield "", ""
            return
        past = [{"role": m["role"], "content": m["content"]} for m in history
                if isinstance(m.get("content"), str)]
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
        sources = gr.Markdown(elem_id="sources", render=False)
        gr.ChatInterface(
            respond,
            chatbot=gr.Chatbot(height=480, label="مولانا", elem_id="chat"),
            textbox=gr.Textbox(placeholder="هرچه در دل داری بگو… / Say what is in your heart…",
                               submit_btn=True, elem_id="msg"),
            additional_outputs=[sources],
            examples=EXAMPLES,
        )
        sources.render()
        gr.Markdown(f"<small>مدل گفت‌وگو: {CHAT_MODEL}</small>")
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
