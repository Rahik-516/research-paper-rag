---
title: Research Paper RAG
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Ask grounded questions on research papers with citations.
tags:
  - rag
  - research-papers
  - qwen
  - faiss
  - gradio
  - open-source
---

# Research Paper RAG

An open-source, self-contained Retrieval-Augmented Generation (RAG) app for asking grounded questions on academic papers and technical documents—with **exact page citations** and **zero external API keys required**.

## Features
* **Multi-format upload:** Supports `.pdf`, `.txt`, and `.md` files (single or multiple documents at once).
* **Transparent citations:** Expandable **Retrieved Context & Citations** panel showing exact source filenames, page numbers, chunk text, and cosine similarity scores.
* **Strict grounding:** Uses a tightened system prompt and `temperature=0.0` to minimize hallucinations and refuse unsupported questions.
* **100% open-source & self-contained:** Runs locally inside the Space with no paid inference APIs or tokens required.

## Tech Stack
* **UI:** [Gradio](https://www.gradio.app/)
* **Embeddings:** [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) via `sentence-transformers`
* **Vector Store:** [FAISS](https://github.com/facebookresearch/faiss) (`IndexFlatIP` with normalized embeddings for cosine similarity)
* **Generator LLM:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) via `transformers`
* **PDF Parsing:** `pypdf`

## How to Use
1. Upload one or more research papers (`.pdf`, `.txt`, or `.md`).
2. Click **Build Index** to extract, chunk (800 chars, 150 overlap), embed, and index the text into FAISS.
3. Adjust **Chunks to Retrieve (Top-K)** if needed (default: `3`).
4. Enter your question and click **Generate Answer**.
5. Open **Retrieved Context & Citations** to inspect the exact passages used to answer your question.

## Notes & Limitations
* **PDF layout:** Standard single-column and most LaTeX-compiled IEEE two-column PDFs work well; scanned image PDFs (without embedded text) are not currently supported.
* **Session storage:** The FAISS index is stored in memory and resets when the Space restarts or when a new batch of documents is indexed.
* **Small-model scope:** Because the app uses a compact 1.5B parameter model for self-contained deployment, complex multi-table synthesis may occasionally require increasing **Top-K**.

## Run Locally
```bash
git clone [https://huggingface.co/spaces/Rahik-07/research-paper-rag](https://huggingface.co/spaces/Rahik-07/research-paper-rag)
cd research-paper-rag
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py