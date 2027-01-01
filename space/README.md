---
title: Sohbat · Talk with Rumi
emoji: 🪈
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Talk with Rumi, grounded in his own works
models:
  - BAAI/bge-m3
  - BAAI/bge-reranker-v2-m3
tags:
  - rag
  - agents
  - persian
  - rumi
---

# Sohbat · صحبت

Talk with Rumi, grounded in his real writings, in Persian or English.

**Agent mode (default):** Rumi looks things up himself. He searches his four works on [Ganjoor](https://ganjoor.net), reads a story through to its end before retelling it, and checks whether a saying attributed to him is really his. An editor model then reviews the answer: every «quote» is checked word for word against what was read, and the answer is sent back to be rewritten if it strays from the point, from the story, or from Rumi's voice. The side panel shows each step live.

**Fixed pipeline:** one search, five passages, a streamed answer, and the same quote check.

Search: BGE-M3 embeddings and BM25 over 8,838 passages, reranked by BGE-Reranker-v2-M3, on ZeroGPU. Rumi: DeepSeek V3.2 with tool calling. Editor: GPT-6 Luna.

An AI speaking in Rumi's voice, not Rumi: only the quoted verses are his. The persona is deliberately frank and is not a source of mental-health support.

Full project, with evaluation, a QLoRA fine-tuned model and its results: [github.com/Hossein-Mosaffa/sohbat](https://github.com/Hossein-Mosaffa/sohbat)
