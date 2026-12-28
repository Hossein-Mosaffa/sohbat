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
  - Qwen/Qwen3-14B
  - Hossein-Mosaffa/sohbat-qwen3-14b-lora
  - BAAI/bge-m3
  - BAAI/bge-reranker-v2-m3
datasets:
  - Hossein-Mosaffa/sohbat-rumi-conversations
tags:
  - rag
  - qlora
  - persian
  - rumi
---

# Sohbat · صحبت

Talk with Rumi, grounded in his real writings, in Persian or English.

1. **Search:** BGE-M3 embeddings and BM25 over 8,838 passages from Rumi's four works on [Ganjoor](https://ganjoor.net), reranked by BGE-Reranker-v2-M3. English questions also get a Persian search query.
2. **Answer:** Qwen3-14B fine-tuned with QLoRA on 445 verified conversations ([adapter](https://huggingface.co/Hossein-Mosaffa/sohbat-qwen3-14b-lora), [dataset](https://huggingface.co/datasets/Hossein-Mosaffa/sohbat-rumi-conversations)) answers in Rumi's voice from the 5 passages found.
3. **Check:** every «quote» in the answer is compared word for word with the passage it cites, and the result is shown beside the chat.

An AI speaking in Rumi's voice, not Rumi: only the quoted verses are his. The persona is deliberately frank and is not a source of mental-health support.

Full project, with evaluation, fine-tuning results and an agent version: [github.com/Hossein-Mosaffa/sohbat](https://github.com/Hossein-Mosaffa/sohbat)
