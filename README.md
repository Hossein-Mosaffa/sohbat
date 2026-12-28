# صحبت · Sohbat

[![Try it on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/Hossein-Mosaffa/sohbat)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen3--14B%20LoRA-blue)](https://huggingface.co/Hossein-Mosaffa/sohbat-qwen3-14b-lora)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Rumi%20conversations-orange)](https://huggingface.co/datasets/Hossein-Mosaffa/sohbat-rumi-conversations)

**[Try it live](https://huggingface.co/spaces/Hossein-Mosaffa/sohbat)**: the fine-tuned model answering from Rumi's works, free in your browser. Each question uses about half a minute of your free daily GPU time on Hugging Face.

**Talk with Rumi.** Sohbat is a conversational AI that speaks in the voice of Jalal al-Din Rumi (Mowlana), grounded in his actual writings: the Masnavi, Divan-e Shams, Fihi Ma Fihi and Majalis-e Sab'a. Ask it about love, loss, fear, meaning or death, in Persian or English, and it answers as Rumi would, quoting his real verses with links to the source on [Ganjoor](https://ganjoor.net).

Many "Rumi quotes" online are loose paraphrases or simply invented. Sohbat's core rule is that **it never invents a quote**: every verse it cites is retrieved from Rumi's works and automatically checked, word for word, against the exact source it cites.

In its agent mode, Rumi looks things up himself: he searches his works, reads a story through to its end before retelling it, and checks whether a saying attributed to him is really his. An editor model then reviews every answer and sends it back to be rewritten when it finds a problem. A side panel shows all of this live.

![Demo](demo.gif)

> Sohbat is an AI speaking in Rumi's voice. It is not Rumi. Quoted verses come from his works and are verified; everything else is the AI's own words.

## Features

- **Rumi in the first person:** a frank, warm voice in the style of his conversations in Fihi Ma Fihi. It answers what the person actually said, in Persian or English.
- **Retrieval over all of Rumi's works:** 6,329 poems and sections (67,102 beyts and prose paragraphs), split into 8,838 searchable chunks.
- **Search built for classical Persian:** multilingual embeddings (BGE-M3), keyword search (BM25) that handles diacritics, half-spaces and verb prefixes, and a cross-encoder reranker.
- **Cross-language search:** an English question like "why do people suffer?" finds the right Persian passage.
- **Quote verification:** every «quote» in an answer is checked against the passage it cites. Invented quotes and quotes cited with the wrong source are flagged.
- **Follow-up questions:** "and what about love?" is rewritten into a full search question using the conversation so far.
- **Web app:** a Gradio chat that handles right-to-left and left-to-right text per paragraph, with a panel showing the sources of every answer as Ganjoor links.
- **Evaluation:** a hand-written test set and a script that scores each search method with Hit@1, Hit@5 and MRR.
- **Agent mode:** Rumi as a tool-using agent with three tools (search, read more, find a verse) and a Verifier that reviews and rewrites answers, shown step by step beside the chat.
- **Fine-tuned model:** Qwen3-14B trained with QLoRA on 445 verified Rumi conversations, so it speaks in his voice from a three-sentence prompt instead of a page of rules.

## Results

Each search method was scored on a hand-written test set of questions, each paired with the passages a Rumi reader would point to:

| Search method | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| Keyword (BM25) | 17% | 17% | 0.21 |
| Vector (BGE-M3) | 33% | 67% | 0.46 |
| Hybrid (vector + keyword) | 33% | 83% | 0.47 |
| **Hybrid + reranker** | **67%** | 67% | **0.69** |

- The **reranker** gave the biggest improvement: MRR rose from 0.47 to 0.69, and the right passage came first twice as often.
- For embeddings, **BGE-M3** clearly beat OpenAI's `text-embedding-3-small` on the same questions (vector-search MRR 0.46 vs 0.14).
- [Hakim](https://huggingface.co/MCINext/Hakim), which leads the Persian FaMTEB benchmark, was considered, but its weights are not published and its API was not reachable, so it could not be tested.

The test set is still small (6 questions), so these numbers are early indications; it is being extended. Run `uv run evaluate.py` to reproduce them.

## Fine-tuning (QLoRA)

The prompted model needs a long list of rules to stay in Rumi's voice, and still drifts. So an open model was fine-tuned on examples of good answers.

**The dataset.** 520 questions: 81 written by hand (sarcastic, philosophical and personal, each in English and Persian), plus generated ones across 22 themes such as grief, fear, love, faith and work. For each question, the full RAG pipeline found the passages, and DeepSeek V3.2 (MIT-licensed, so its outputs may be used for training) wrote Rumi's answer with the long prompt. Every answer went through the same quote verification as the app; answers with unverifiable quotes got one retry with feedback, and the rest were rejected. Two quality problems were found by script and fixed before training: all English questions had been answered in Persian, and 75% of answers opened with «ای جان». 518 answers passed; 30 questions were held out for testing, keeping each English/Persian pair together.

**Training.** Each example is a short system prompt, the five passages with the question, and Rumi's answer; the loss is computed on the answer only. Qwen3-14B in 4-bit with LoRA adapters (rank 16, all linear layers, 64M trainable parameters, 0.43%), 2 epochs, learning rate 2e-4, with [Unsloth](https://github.com/unslothai/unsloth). It took 18 minutes on an A100. Training loss fell from 1.48 to about 0.9, and loss on the held-out questions from 1.10 to 1.07, so the model learned the style without memorising answers.

**Results** on the 30 held-out questions, both models given the same passages:

| Check | Qwen3-14B + full prompt | **Fine-tuned + 3-sentence prompt** |
|---|---|---|
| «Quotes» found in the cited passage | 22 | **24** |
| «Quotes» not in the passages (invented or from memory) | 6 | **1** |
| Replies in the person's language | 30/30 | 30/30 |
| Opens with the same stock phrase («چنانکه گفته‌ام») | 22 | **2** |
| Ends with a question | 27 | **7** |

- Fine-tuning almost eliminated invented quotes. The base model quoted the Masnavi's famous opening line from memory three times, although it was in none of the passages, and once presented the user's own words as Rumi's.
- It removed the repetitive habits the base model picked up from the prompt, and its English moved from self-help ("you're not failing; you're learning") towards Rumi's images and stories.
- It needs a three-sentence system prompt instead of a page of rules, so each request is shorter.
- **What fine-tuning did not fix:** the Persian of both models is often unidiomatic or confused. This comes from the base model (Qwen3-14B's Persian), not from the training, and would need a stronger base model. The fine-tuned model also sometimes cites verses without quote marks, which escapes verification, and occasionally retells a story that is not in its passage.

## Agents: Rumi who looks things up, and an editor who checks him

The fixed pipeline always gives the model the same five passages. That fails in predictable ways: a Masnavi story is cut off mid-way, so the model invents its ending; a famous line is quoted from memory; a saying wrongly attributed to Rumi is confirmed or denied without looking. The agent version replaces the fixed passages with tools and adds a reviewer.

```
person ─► Rumi agent ──tool calls──► Librarian tools ──► numbered "shelf" of everything read
              │   ▲                    search_rumi(query, book)
              │   └──── results ───    read_more(passage, around | next | previous)
              ▼                        find_verse(text)
          answer ─► Verifier ─ code checks (quotes, numbers, «» marks, length, language)
              ▲         └──── editor model (on point, faithful to the story, voice, attribution)
              └── notes ──┘  rewrite with tools again (at most 2 times) ──► answer + panel
```

**The Librarian's tools** ([library.py](library.py)):

| Tool | What it does | Why |
|---|---|---|
| `search_rumi(query, book)` | the reranked hybrid search, optionally in one book | the agent searches as often as it needs, in Rumi's own Persian vocabulary |
| `read_more(passage, where)` | the whole ghazal, the lines around a passage, or the next or previous section | Masnavi stories run across several sections; the agent follows one to its end |
| `find_verse(text)` | exact lookup of a line across all four works, ignoring diacritics and half-spaces | checks sayings attributed to Rumi, and lines remembered rather than read |

Everything the agent reads goes on a numbered shelf. The numbers stay fixed for the whole answer, so every quote can be checked against exactly what was read.

**The Rumi agent** ([agent.py](agent.py)) uses OpenAI-style tool calling with DeepSeek V3.2. It has the same persona as the app, plus rules for the tools: search before answering, read a story to its end before retelling it, check attributed sayings with `find_verse`, never quote from memory. One rule is enforced in code, because the prompt alone was not enough: if the model answers without looking anything up, the answer is sent back once with "search first".

**The Verifier** ([verifier.py](verifier.py)) has two parts. Code checks what can be checked exactly: quotes not word for word in what was read (matching whole words only), wrong passage numbers, fragments, passage numbers without a quote in «», quotes longer than two beyts, the wrong reply language. An editor model (GPT-6 Luna, a different model family from the writer, so they do not share blind spots) judges what code cannot: does the answer stay on the point, are stories told as the passages tell them, does Rumi keep his own voice, does it invent facts about the person, and does it neither confirm nor deny a saying that `find_verse` did not find. The editor sees everything the agent read and its own earlier notes, so it does not contradict itself. Problems go back to the agent, which may use its tools again before rewriting.

**What the test questions showed:**
- *"Tell me the story of the mule and the camel"*: the agent read more of two passages (the story appears in both Daftar 3 and 4) before retelling it; all quotes verified.
- *"What does «بشنو این نی» mean?"*: the first answer explained the line from outside; the editor caught it, and the rewrite speaks as the reed («این نی منم که از نیستان بریده‌ام»).
- *A saying attributed to Rumi on social media*: `find_verse` returned NOT FOUND, and the answer says he does not find those words in that form, instead of confirming or denying them. In one run the editor also caught a verse whose meaning had been reversed and a line about a man in silk attributed to "the world": errors no code check can see.
- *The parrot and the merchant* (a story spread over a dozen Masnavi sections): the agent followed it section by section with `read_more(where='next')`. When it told the ending without having read it, the editor caught it, and the rewrite searched again and found the real line: «مُرده شو چون من که تا یابی خلاص».

**Lessons:**
- The editor's notes must be fixable *in Rumi's voice*. An early version told the writer to say "in the sections I have read…", and the next review then flagged that as breaking the voice.
- The editor must see everything the agent read, not only what it cites; otherwise an uncited invented ending passes.
- Quote matching must use whole words: «او به فعلم پند داد» matched inside «کاو به فعلم پند داد».
- Rewrites have diminishing returns. Two are allowed; problems that remain are shown to the reader instead of hidden.

## How it works

```
question ─► rewrite follow-ups ─► hybrid search (BGE-M3 + BM25) ─► rerank top 20 ─► top 5 passages
                                                                                        │
answer + sources ◄── verify every «quote» against its cited passage ◄── Rumi persona (LLM)
```

1. **Data:** Rumi's four works are extracted from Ganjoor's database. The two hemistichs of each beyt are joined, and prose stays as paragraphs.
2. **Chunking:** ghazals and rubaiyat stay whole; Masnavi sections are split into windows of 12 beyts that overlap by 2, keeping the section title (which describes the story); prose is grouped into pieces of about 1,200 characters. Each chunk keeps its source, beyt range and Ganjoor link, plus a copy without diacritics for searching.
3. **Embeddings:** chunks are embedded with BGE-M3 on a Colab GPU; the vectors and the model are copied back and stored in Chroma, so questions are embedded locally with the same model.
4. **Search:** vector search and BM25 each return 30 candidates, merged with Reciprocal Rank Fusion; a cross-encoder (BGE-Reranker-v2-M3) then reads the question together with each of the top 20 and reorders them.
5. **Answer:** the five best passages go to the LLM with a prompt that makes it speak as Rumi, stay on the person's point, and quote only from those passages, citing each one.
6. **Verification:** quote marks are repaired (models often reverse « and » in right-to-left text), then each quote is compared, without diacritics or punctuation, against the passage it cites.

## Project structure

```
Data preparation
  explore_db.py               look inside the Ganjoor database
  extract_rumi.py             extract Rumi's four works to data/rumi.jsonl
  chunk_rumi.py               split them into search-sized chunks
  text_utils.py               shared Persian text normalisation

Embeddings and search
  embed_on_colab.ipynb        embed all chunks with BGE-M3 on a Colab GPU
  import_embeddings.py        load the Colab vectors into the local Chroma database
  verify_model.py             check the local model reproduces Colab's vectors
  build_index.py              alternative: embed locally or through OpenRouter
  embedder.py                 embedding backends (local model or OpenRouter)
  get_reranker_on_colab.ipynb download the reranker model
  retrieval.py                vector, keyword, hybrid and reranked search
  search.py                   search from the command line

Evaluation
  test_questions.jsonl        test questions with their correct Ganjoor passages
  evaluate.py                 Hit@1, Hit@5 and MRR for each search method

Conversation
  chat.py                     Rumi persona, follow-up rewriting, quote verification, terminal chat
  app.py                      Gradio web app: agent or fixed pipeline, with a live side panel

Agents
  library.py                  the Librarian's tools (search, read more, find a verse) and the shelf
  try_library.py              try the tools by hand, without a model
  agent.py                    Rumi as a tool-using agent; terminal chat with every step shown
  verifier.py                 code checks + editor model; sends answers back to be rewritten

Fine-tuning dataset
  seed_questions.txt          the hand-written seed questions
  make_questions.py           generate more questions across 22 themes
  make_answers.py             answer each question with the RAG pipeline and a teacher model, verify, retry
  answers_on_colab.ipynb      the same, with search on a Colab GPU
  build_dataset.py            verified answers -> train.jsonl and test.jsonl

Fine-tuning and comparison
  finetune/finetune.py        QLoRA training on any NVIDIA GPU (Unsloth); answers the test questions
  finetune/baseline_hf.py     the untrained model answers the same questions, for comparison
  finetune_on_colab.ipynb     QLoRA training on a free Colab T4
  baseline_on_colab.ipynb     the baseline run on Colab

Live demo (Hugging Face Space, ZeroGPU)
  space/app.py                search + the fine-tuned model, no external API
  space/deploy_space.ipynb    collects the code and data and uploads the Space
```

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), an [OpenRouter](https://openrouter.ai) API key, and a Google account for Colab (to embed the texts on a free GPU).

**1. Install and configure**

```bash
git clone https://github.com/Hossein-Mosaffa/sohbat.git
cd sohbat
uv sync
```

Create a `.env` file:

```
OPENROUTER_API_KEY=your_key_here
EMBEDDING_BACKEND=local
EMBEDDING_MODEL=models/bge-m3
CHAT_MODEL=openai/gpt-4o-mini
AGENT_MODEL=deepseek/deepseek-v3.2
VERIFIER_MODEL=openai/gpt-6-luna
```

The agent's model must support tool calling.

**2. Prepare the texts.** Download Ganjoor's database (the SQLite file distributed with the Ganjoor desktop app) into `data/`, then:

```bash
uv run extract_rumi.py data/ganjoor.s3db
uv run chunk_rumi.py
```

**3. Embed on Colab.** Upload `data/chunks.jsonl` to a `sohbat` folder in Google Drive and run `embed_on_colab.ipynb` and `get_reranker_on_colab.ipynb` on Colab. Download `embeddings.npy` and `embedding_ids.json` into `data/`, and the `bge-m3` and `bge-reranker-v2-m3` folders into `models/`. Then:

```bash
uv run import_embeddings.py
uv run verify_model.py        # should report agreement of about 0.99 or higher
```

**4. Talk with Rumi**

```bash
uv run app.py                 # web app, usually at http://127.0.0.1:7860
uv run agent.py               # the agent in the terminal, every step shown
uv run chat.py                # the fixed pipeline in the terminal
```

Any OpenAI-compatible API works: to use another provider, add `LLM_BASE_URL` and `LLM_API_KEY` to `.env` (for example `https://nano-gpt.com/api/v1`).

The database, the index, the models (about 4 GB) and the fine-tuning data are not included in this repository.

## Limitations

- The web app still uses a prompted API model; the fine-tuned model needs a GPU to run and is not yet served.
- The fine-tuned model's Persian is limited by Qwen3-14B's Persian.
- Quote verification checks that a quote exists in its source, not that it is interpreted correctly. The editor model helps here, but it can be too strict, and it sometimes misses things.
- The agent is slower than the pipeline: an answer takes several model calls (searches, reading, one to three reviews). The app answers one visitor at a time, because the shelf is shared.
- Rumi's vocabulary is not modern Persian: «معنی», for example, usually means inner reality rather than "meaning of life", which can mislead both search and answers.
- This is a literary and educational project, not a substitute for professional help.

## Roadmap

- [ ] Larger evaluation set (25+ questions)
- [x] Fine-tune an open-source model (Qwen3-14B, QLoRA) on verified Rumi conversations, and compare it with the prompted model
- [ ] Second training run: require «» around every cited verse in the training data, and keep the 43 examples longer than 4,096 tokens
- [x] Rumi as a tool-using agent, with a Verifier that reviews and rewrites answers
- [ ] Score the agent against the fixed pipeline on the held-out questions (verified quotes, editor problems, cost and time)
- [ ] Use the fine-tuned model as the agent's voice
- [ ] Serverless deployment

## Credits

Texts from [Ganjoor](https://ganjoor.net), the open archive of classical Persian poetry. Agent: DeepSeek V3.2 with tool calling; editor: OpenAI GPT-6 Luna. Training answers written by [DeepSeek V3.2](https://huggingface.co/deepseek-ai) (MIT licence); fine-tuned model [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) (Apache 2.0). Models: [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [BGE-Reranker-v2-M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) by BAAI; chat model through [OpenRouter](https://openrouter.ai).

