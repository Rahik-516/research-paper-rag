from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer




def extract_text_from_file(file_path: str) -> List[Dict]:
    """Extract text with metadata (source filename, page number) from PDF, TXT, or MD."""
    path = Path(file_path)
    ext = path.suffix.lower()
    pages = []

    if ext == ".pdf":
        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({
                    "text": text,
                    "source": path.name,
                    "page": i + 1,
                })
    elif ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            pages.append({
                "text": text,
                "source": path.name,
                "page": 1,
            })
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return pages


def chunk_documents(
    pages: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """Split extracted pages into overlapping character chunks while preserving metadata."""
    chunks = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page["text"]
        # Normalize excessive whitespace so chunks stay clean
        text = " ".join(text.split())

        if len(text) <= chunk_size:
            chunks.append({
                "text": text,
                "source": page["source"],
                "page": page["page"],
            })
            continue

        for start in range(0, len(text), step):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                })
            if end >= len(text):
                break

    return chunks


EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"


class VectorStore:
    """In-memory FAISS vector store using cosine similarity via normalized embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name, model_kwargs={"dtype": "float32"})
        self.index = None
        self.chunks: List[Dict] = []

    def build_index(self, chunks: List[Dict]) -> None:
        """Encode chunks and build a FAISS IndexFlatIP index."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.chunks = chunks

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Retrieve the top_k most similar chunks for a given query."""
        if self.index is None or not self.chunks:
            return []

        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
        )
        query_vec = np.asarray(query_vec, dtype="float32")

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)

        return results


LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def build_rag_prompt(query: str, retrieved_chunks: List[Dict]) -> List[Dict]:
    """Build chat messages grounding the LLM strictly in retrieved chunks."""
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Chunk {i} | Source: {chunk['source']}, p. {chunk['page']} | Score: {chunk['score']:.3f}]\n"
            f"{chunk['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise, helpful research assistant answering questions strictly "
        "from the provided document context.\n"
        "Rules:\n"
        "1. Answer ONLY using facts explicitly stated in the context below.\n"
        "2. If the context does not contain the answer, say: "
        "'I could not find this information in the uploaded documents.'\n"
        "3. Cite your sources inline like [filename, p. X].\n"
        "4. Be concise, clear, and accurate."
    )
    
    

    user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


_llm_cache = {}


def load_local_llm(model_name: str = LLM_MODEL_NAME):
    """Load and cache the local instruction LLM once in memory."""
    if model_name not in _llm_cache:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
        )
        model.eval()
        _llm_cache[model_name] = (tokenizer, model)
    return _llm_cache[model_name]


def generate_answer(
    query: str,
    retrieved_chunks: List[Dict],
    model_name: str = LLM_MODEL_NAME,
    max_tokens: int = 256,
    temperature: float = 0.2,
) -> str:
    """Generate a grounded RAG answer locally using Qwen2.5-1.5B-Instruct."""
    if not retrieved_chunks:
        return "No relevant context was found in the uploaded documents."

    tokenizer, model = load_local_llm(model_name)
    messages = build_rag_prompt(query, retrieved_chunks)

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )

    # Slice off the prompt tokens so we return only the newly generated reply
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()



  
  
  
  
  
  