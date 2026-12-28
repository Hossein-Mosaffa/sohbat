"""Sohbat on Hugging Face Spaces (ZeroGPU): talk with Rumi, answered by the fine-tuned model.

Search over Rumi's works (BGE-M3 + BM25, reranked) finds 5 passages, then the QLoRA
fine-tuned Qwen3-14B answers in Rumi's voice from them, and every quote is checked against
its source. No external API: everything runs in this Space.

Files this app expects next to it (the deploy notebook puts them there):
    retrieval.py embedder.py text_utils.py chat.py import_embeddings.py
    data/chunks.jsonl data/embeddings.npy data/embedding_ids.json
"""

import os

os.environ.setdefault("EMBEDDING_BACKEND", "local")
os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-m3")
os.environ.setdefault("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import spaces  # noqa: E402  (must come before anything touches CUDA)

import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from threading import Thread  # noqa: E402

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-14B"
ADAPTER = os.getenv("ADAPTER", "Hossein-Mosaffa/sohbat-qwen3-14b-lora")
TOKEN = os.getenv("HF_TOKEN")          # only needed if the adapter repo is private

# ---- the search index: built from the vectors once, when the Space starts -------------------
if not Path("data/chroma").exists():
    subprocess.run([sys.executable, "import_embeddings.py"], check=True)

from chat import fix_quote_marks, message_language, user_turn, verify_quotes  # noqa: E402
from embedder import make_embedder  # noqa: E402
from retrieval import Retriever  # noqa: E402

retriever = Retriever(make_embedder())
retriever._reranker()
# On ZeroGPU, models are moved to the GPU here and actually run on it inside @spaces.GPU.
retriever.embedder.st.to("cuda")
ce = retriever._ce
(ce if isinstance(ce, torch.nn.Module) else ce.model).to("cuda")

# ---- the fine-tuned model: base + LoRA adapter, merged for speed ---------------------------
tokenizer = AutoTokenizer.from_pretrained(ADAPTER, token=TOKEN)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
# torch_device="cpu": on ZeroGPU there is no real GPU at startup, so the adapter file must be read
# on the CPU; the merged model is moved to the GPU on the next line, as ZeroGPU expects.
model = PeftModel.from_pretrained(base, ADAPTER, token=TOKEN, torch_device="cpu").merge_and_unload()
model.to("cuda")
model.eval()

SYSTEM = ("You are Rumi (Mowlana), in sohbat with someone who has come to you. Speak in the first "
          "person, frankly, in the language of their message. Quote your works only word for word "
          "from the numbered passages, inside «» with the passage number, like «...» [2].")
QUERY_PROMPT = ("Rewrite the user's message as a short Persian search query (3 to 8 words) for "
                "finding passages in Rumi's works: use the Persian words Rumi himself would use. "
                "Reply with the query only.")


def generate(messages, max_new_tokens, streamer=None, sample=True):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    kwargs = dict(**inputs, max_new_tokens=max_new_tokens, streamer=streamer)
    if sample:
        kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**kwargs)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def clean(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


@spaces.GPU(duration=45)
def search_and_answer(message: str):
    """Runs on the GPU. Yields ("passages", list) once, then ("text", answer so far)."""
    extra = ()
    if message_language(message) == "English":
        # Rumi's works are Persian: keyword search needs a Persian query
        persian = clean(generate([{"role": "system", "content": QUERY_PROMPT},
                                  {"role": "user", "content": message}], 30, sample=False))
        extra = (persian.splitlines()[0][:120],) if persian else ()
    passages = retriever.search(message, k=5, mode="rerank", extra_queries=extra)
    yield "passages", passages

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_turn(passages, message)}]
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    failed = []

    def run():
        try:
            generate(messages, 450, streamer)
        except Exception as e:          # without this, the loop below would wait forever
            failed.append(e)
            streamer.end()

    thread = Thread(target=run)
    thread.start()
    text = ""
    for piece in streamer:
        text += piece
        yield "text", clean(text)
    thread.join()
    if failed:
        raise failed[0]


# ---- the page ------------------------------------------------------------------------------
TITLE = "صحبت · Sohbat"
INTRO = """\
<div dir="rtl" style="text-align:center">

**گفت‌وگو با مولانا**، با مدلی که روی گفت‌وگوهای بررسی‌شده آموزش دیده (Qwen3-14B با QLoRA).
بیت‌ها از مثنوی، دیوان شمس، فیه ما فیه و مجالس سبعه در گنجور می‌آیند و خودکار بررسی می‌شوند.

این مولانا نیست؛ هوش مصنوعی است که به صدای او و از نوشته‌های او سخن می‌گوید.

</div>

<div style="text-align:center"><small>Each question is answered on its own (no memory of earlier
turns) and uses about 20–40 seconds of your free daily GPU time.
<a href="https://github.com/Hossein-Mosaffa/sohbat">Code</a> ·
<a href="https://huggingface.co/Hossein-Mosaffa/sohbat-qwen3-14b-lora">Model</a> ·
<a href="https://huggingface.co/datasets/Hossein-Mosaffa/sohbat-rumi-conversations">Dataset</a></small></div>"""

EXAMPLES = [
    "چرا عشق این‌قدر درد دارد؟",
    "از مرگ می‌ترسم",
    "Why can't I ever feel satisfied?",
    "Rumi, have you ever considered that maybe the problem isn't the world, but you?",
]

CSS = """
@import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css');
.gradio-container, .gradio-container * { font-family: Vazirmatn, Tahoma, sans-serif; }
#chat p, #chat li, #msg textarea, #sources p, #sources li {
    unicode-bidi: plaintext; text-align: start;
}
#sources { font-size: 0.92em; }
"""


def for_display(text: str) -> str:
    """Repair reversed quote marks and isolate each «quote», so mixed Persian and English
    lines don't scramble."""
    text = fix_quote_marks(text)
    return re.sub(r"«[^«»]*»", lambda m: f"\u2068{m.group(0)}\u2069", text)


def panel(passages, answer=None) -> str:
    lines = []
    if answer is not None:
        verified, not_found, wrong = verify_quotes(answer, passages)
        if not_found or wrong:
            lines.append("⚠️ **این بیت‌ها در منبعِ ذکرشده پیدا نشدند؛ به آن‌ها اعتماد نکنید:**\n")
            lines += [f"- «{q}»" for q in not_found + wrong]
            lines.append("")
        elif verified:
            lines.append(f"✅ همهٔ {len(verified)} بیتِ نقل‌شده در منبعِ ذکرشده پیدا شدند.\n")
    lines.append("**منابع:**\n")
    for n, p in enumerate(passages, 1):
        unit = "بند" if p["kind"] == "prose" else "بیت"
        path = p["path"] if len(p["path"]) < 70 else p["path"][:70] + "…"
        lines.append(f"{n}. [{path} ({unit} {p['first']} تا {p['last']})]({p['url']})")
    return "<div dir='rtl'>\n\n" + "\n".join(lines) + "\n\n</div>"


def respond(message, history):
    message = (message or "").strip()
    if not message:
        yield "", ""
        return
    passages, text = [], ""
    try:
        for kind, value in search_and_answer(message):
            if kind == "passages":
                passages = value
                yield "⏳ …", panel(passages)
            else:
                text = value
                yield for_display(text), panel(passages)
    except Exception as e:
        msg = str(e)
        if "quota" in msg.lower():
            msg = "Your free daily GPU time on Hugging Face is used up. Sign in for more, or try tomorrow."
        yield f"⚠️ {msg}", panel(passages) if passages else ""
        return
    yield for_display(text), panel(passages, text)


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"<h1 style='text-align:center'>{TITLE}</h1>")
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=3):
            sources = gr.Markdown(elem_id="sources", render=False)
            gr.ChatInterface(
                respond,
                chatbot=gr.Chatbot(height=520, label="مولانا", elem_id="chat"),
                textbox=gr.Textbox(placeholder="هرچه در دل داری بگو… / Say what is in your heart…",
                                   submit_btn=True, elem_id="msg"),
                additional_outputs=[sources],
                examples=EXAMPLES,
                cache_examples=False,
            )
        with gr.Column(scale=2):
            sources.render()

demo.launch(css=CSS)
