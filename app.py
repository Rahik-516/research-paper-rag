import spaces
import gradio as gr
from rag_pipeline import (
    VectorStore,
    chunk_documents,
    extract_text_from_file,
    generate_answer,
)

# Load embedding store once at startup
vector_store = VectorStore()


def process_files(files):
    """Extract, chunk, and index uploaded documents into FAISS."""
    if not files:
        return "Please upload at least one PDF, TXT, or MD file."

    all_pages = []
    file_names = []
    for file_obj in files:
        path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        pages = extract_text_from_file(path)
        all_pages.extend(pages)
        file_names.append(path.split("\\")[-1].split("/")[-1])

    if not all_pages:
        return "No readable text could be extracted from the uploaded files."

    chunks = chunk_documents(all_pages)
    vector_store.build_index(chunks)
    return (
        f"Indexed {len(file_names)} file(s) ({len(all_pages)} pages, "
        f"{len(chunks)} chunks): {', '.join(file_names)}"
    )


def answer_question(question: str, top_k: int):
    """Retrieve top chunks and generate a grounded answer."""
    if not question or not question.strip():
        return "Please enter a question.", ""

    if vector_store.index is None:
        return "Please upload and index at least one document first.", ""

    retrieved = vector_store.search(question.strip(), top_k=int(top_k))
    answer = generate_answer(question.strip(), retrieved)

    sources_md = "\n\n---\n\n".join(
        f"**Chunk {i}** — `{r['source']}` (Page {r['page']}) | **Score:** `{r['score']:.3f}`\n\n{r['text']}"
        for i, r in enumerate(retrieved, start=1)
    )
    return answer, sources_md


with gr.Blocks(title="Research Paper RAG") as demo:
    gr.Markdown(
        "# Research Paper RAG\n"
        "Upload academic papers (PDF, Markdown, or TXT) and ask questions grounded strictly in their content, with exact page citations.\n\n"
        "*Powered by `Qwen/Qwen3-Embedding-0.6B`, `FAISS`, and `Qwen/Qwen2.5-1.5B-Instruct`.*"
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload Research Papers (PDF, TXT, MD)",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md"],
            )
            index_btn = gr.Button("Build Index", variant="primary")
            index_status = gr.Textbox(label="Index Status", interactive=False)
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=6,
                value=3,
                step=1,
                label="Chunks to Retrieve (Top-K)",
            )

        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="Ask a Question About the Paper(s)",
                placeholder="e.g., What dataset and train/test split did the authors use?",
                lines=2,
            )
            ask_btn = gr.Button("Generate Answer", variant="primary")
            answer_output = gr.Textbox(label="Answer", lines=6, interactive=False)
            with gr.Accordion("Retrieved Context & Citations", open=False):
                sources_output = gr.Markdown()


    index_btn.click(
        fn=process_files,
        inputs=[file_input],
        outputs=[index_status],
    )
    ask_btn.click(
        fn=answer_question,
        inputs=[question_input, top_k_slider],
        outputs=[answer_output, sources_output],
    )

if __name__ == "__main__":
    demo.launch()