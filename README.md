# صحبت · Sohbat

**Talk with Rumi.** Sohbat is a conversational AI that speaks in the voice of Jalal al-Din Rumi (Mowlana), grounded in his actual writings: the Masnavi, Divan-e Shams, Fihi Ma Fihi and Majalis-e Sab'a. Ask it about love, loss, fear, meaning or death, in Persian or English, and it answers as Rumi would, quoting his real verses with links to the source on [Ganjoor](https://ganjoor.net).

Many "Rumi quotes" online are loose paraphrases or simply invented. Sohbat's core rule is that **it never invents a quote**: every verse it cites is retrieved from Rumi's works and automatically checked, word for word, against the exact source it cites.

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
  app.py                      Gradio web app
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
```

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
uv run chat.py                # or in the terminal
```

The database, the index and the models (about 4 GB) are not included in this repository.

## Limitations

- The voice comes from prompting a general model (`gpt-4o-mini` by default), so answers can still drift into generic wisdom. A smaller model fine-tuned on examples of good answers is planned.
- Quote verification checks that a quote exists in its source, not that it is interpreted correctly.
- Rumi's vocabulary is not modern Persian: «معنی», for example, usually means inner reality rather than "meaning of life", which can mislead both search and answers.
- This is a literary and educational project, not a substitute for professional help.

## Roadmap

- [ ] Larger evaluation set (25+ questions)
- [ ] Fine-tune an open-source model (Qwen, QLoRA) on reviewed Rumi conversations, and compare it with the prompted model
- [ ] Split the system into agents (retrieval, interpretation, voice, verification)
- [ ] Serverless deployment

## Credits

Texts from [Ganjoor](https://ganjoor.net), the open archive of classical Persian poetry. Models: [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [BGE-Reranker-v2-M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) by BAAI; chat model through [OpenRouter](https://openrouter.ai).

Built as part of the *AI Engineer Core Track: LLM Engineering, RAG, QLoRA and Agents* course.
