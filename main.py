import os
import uuid
import base64
import json
import pickle
import argparse
import time
from pathlib import Path
from dotenv import load_dotenv
import fitz  # PyMuPDF

# Setup
load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import (
    Table,
    CompositeElement,
    Image as UnstructuredImage,
)

# ── Config ───────────────────────────────────────────────────────────────────
OUTPUT_PATH = Path("./content/")
FILE_PATH = OUTPUT_PATH / "attention.pdf"
CHUNKS_PATH = OUTPUT_PATH / "chunks.pkl"        # raw extracted elements
SUMMARIES_PATH = OUTPUT_PATH / "summaries.json" # text/table/image summaries
DOCSTORE_PATH = OUTPUT_PATH / "docstore.pkl"    # {id: original element}
CHROMA_PATH = OUTPUT_PATH / "chroma_db"         # persistent vectorstore
OUTPUT_PATH.mkdir(exist_ok=True)

gemini = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
groq_llm = ChatGroq(model="llama-3.1-8b-instant")


# ── 1. Extract PDF ───────────────────────────────────────────────────────────
def extract_pdf(file_path: Path) -> list:
    """Partition PDF into text, table, and image elements via unstructured."""
    print(f"Extracting PDF: {file_path}")
    return partition_pdf(
        filename=str(file_path),
        strategy="hi_res",                          # required for table inference
        infer_table_structure=True,                 # extract table structure
        extract_image_block_types=["Image"],        # extract embedded images
        extract_image_block_to_payload=True,        # embed images as base64 in metadata
        chunking_strategy="by_title",               # group related content together
        max_characters=10000,
        combine_text_under_n_chars=2000,
        new_after_n_chars=6000,
    )


# ── 2. Separate elements ─────────────────────────────────────────────────────
def separate_elements(chunks: list) -> tuple[list, list, list]:
    """Split chunks into tables, text blocks, and base64 image strings."""
    tables, texts = [], []
    for chunk in chunks:
        if isinstance(chunk, Table):
            tables.append(chunk)
        elif isinstance(chunk, CompositeElement):
            texts.append(chunk)

    # Images are embedded inside CompositeElements as orig_elements metadata
    images = []
    for chunk in chunks:
        if isinstance(chunk, CompositeElement):
            for el in chunk.metadata.orig_elements or []:
                if isinstance(el, UnstructuredImage) and el.metadata.image_base64:
                    images.append(el.metadata.image_base64)

    return tables, texts, images


# ── 3. Summarize ─────────────────────────────────────────────────────────────
_text_table_prompt = ChatPromptTemplate.from_template(
    "You are an assistant tasked with summarizing tables and text. "
    "Respond only with the summary, no additional comment. "
    "Do not start your message by saying 'Here is a summary' or anything like that. "
    "Just give the summary as it is.\n\nTable or text chunk: {element}"
)
_groq_with_retry = groq_llm.with_retry(stop_after_attempt=8, wait_exponential_jitter=True)
_text_table_chain = _text_table_prompt | _groq_with_retry | StrOutputParser()

# Image summarization uses multimodal Gemini input
_image_chain = (
    RunnableLambda(
        lambda x: [
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Describe the image in detail. Focus on: "
                            "main content and purpose, key data/findings, graphs/plots/visualizations, "
                            "labels and numerical values, and any concepts illustrated. "
                            "Be specific and concrete."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{x['image']}"},
                    },
                ]
            )
        ]
    )
    | gemini
    | StrOutputParser()
)


def summarize_elements(
    tables: list, texts: list, images: list
) -> tuple[list[str], list[str], list[str]]:
    print(f"Summarizing {len(texts)} text chunks...")
    text_summaries = _text_table_chain.batch(
        [{"element": t.text} for t in texts],
        config={"max_concurrency": 1},
    )

    print(f"Summarizing {len(tables)} tables...")
    table_summaries = _text_table_chain.batch(
        [{"element": t.metadata.text_as_html} for t in tables],
        config={"max_concurrency": 1},
    )

    print(f"Summarizing {len(images)} images...")
    image_summaries = []
    for i, img in enumerate(images):
        print(f"  Processing image {i+1}/{len(images)}...")
        summary = _image_chain.invoke({"image": img})
        image_summaries.append(summary)
        if i < len(images) - 1:
            time.sleep(2)

    return text_summaries, table_summaries, image_summaries


# ── 4. Load to vectorstore ───────────────────────────────────────────────────
def build_retriever(
    tables: list,
    texts: list,
    images: list,
    text_summaries: list[str],
    table_summaries: list[str],
    image_summaries: list[str],
) -> MultiVectorRetriever:
    """
    MultiVectorRetriever pattern:
      - vectorstore holds summaries (used for semantic search)
      - docstore holds original chunks/images (returned to the LLM as context)
      - each summary is linked to its original via a shared doc_id
    """
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    id_key = "doc_id"
    vectorstore = Chroma(
        collection_name="multi_modal_rag",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )
    store = InMemoryStore()
    docstore_data: dict = {}

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key=id_key,
    )

    def _add(summaries: list[str], originals: list, store_summaries: bool = False) -> None:
        if not originals or not summaries:
            return
        ids = [str(uuid.uuid4()) for _ in originals]
        summary_docs = [
            Document(page_content=summary, metadata={id_key: ids[i]})
            for i, summary in enumerate(summaries)
        ]
        retriever.vectorstore.add_documents(summary_docs)
        # Store summaries for images (to avoid raw base64), originals for text/tables
        to_store = summaries if store_summaries else originals
        retriever.docstore.mset(list(zip(ids, to_store)))
        docstore_data.update(dict(zip(ids, to_store)))

    print("Loading texts into vectorstore...")
    _add(text_summaries, texts, store_summaries=False)

    print("Loading tables into vectorstore...")
    _add(table_summaries, tables, store_summaries=False)

    print("Loading images into vectorstore...")
    _add(image_summaries, images, store_summaries=True)

    # Persist docstore so query stage can reload it without re-indexing
    with open(DOCSTORE_PATH, "wb") as f:
        pickle.dump(docstore_data, f)

    print(f"Vectorstore saved to {CHROMA_PATH}")
    print(f"Docstore saved to {DOCSTORE_PATH}")
    return retriever


def load_retriever() -> MultiVectorRetriever:
    """Reload the persisted vectorstore and docstore for querying."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    id_key = "doc_id"
    vectorstore = Chroma(
        collection_name="multi_modal_rag",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )
    store = InMemoryStore()
    with open(DOCSTORE_PATH, "rb") as f:
        docstore_data = pickle.load(f)
    store.mset(list(docstore_data.items()))

    return MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key=id_key,
    )


# ── 5. RAG Pipeline ──────────────────────────────────────────────────────────
def parse_docs(docs: list) -> dict:
    """
    Split retrieved docs (original elements from docstore) into:
      - images: list of base64 strings
      - texts: list of text strings
    """
    b64_images, text_chunks = [], []

    for doc in docs:
        if isinstance(doc, str):
            # Raw base64 image string stored directly
            try:
                base64.b64decode(doc, validate=True)
                b64_images.append(doc)
            except Exception:
                text_chunks.append(doc)
        elif isinstance(doc, UnstructuredImage):
            if doc.metadata.image_base64:
                b64_images.append(doc.metadata.image_base64)
        elif isinstance(doc, Table):
            text_chunks.append(doc.metadata.text_as_html or doc.text)
        elif isinstance(doc, CompositeElement):
            text_chunks.append(doc.text)
        else:
            text_chunks.append(str(doc))

    return {"images": b64_images, "texts": text_chunks}


def build_prompt(kwargs: dict) -> list:
    """Build a multimodal HumanMessage from parsed context + question."""
    docs_by_type = kwargs["context"]
    user_question = kwargs["question"]

    context_text = "\n\n".join(docs_by_type["texts"])

    prompt_content: list = [
        {
            "type": "text",
            "text": (
                "Answer the question based only on the following context, "
                "which can include text, tables, and images.\n\n"
                f"Context:\n{context_text}\n\n"
                f"Question: {user_question}"
            ),
        }
    ]

    for img in docs_by_type["images"]:
        prompt_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img}"},
        })

    return [HumanMessage(content=prompt_content)]


def build_chain(retriever: MultiVectorRetriever, vision: bool = True):
    """
    Returns two chains:
      chain             — returns the answer string
      chain_with_sources — returns {"context": ..., "question": ..., "response": ...}

    vision=False uses Groq (text-only) instead of Gemini — use when no images are indexed.
    """
    llm = gemini if vision else groq_llm

    chain = (
        {
            "context": retriever | RunnableLambda(parse_docs),
            "question": RunnablePassthrough(),
        }
        | RunnableLambda(build_prompt)
        | llm
        | StrOutputParser()
    )

    chain_with_sources = (
        {
            "context": retriever | RunnableLambda(parse_docs),
            "question": RunnablePassthrough(),
        }
        | RunnablePassthrough.assign(
            response=RunnableLambda(build_prompt) | llm | StrOutputParser()
        )
    )

    return chain, chain_with_sources


# ── Visualization ────────────────────────────────────────────────────────────
def _annotate_element(el, pdf, annotated_count: int) -> int:
    """Draw a bounding box for a single element that has coordinate metadata."""
    coords = getattr(getattr(el, "metadata", None), "coordinates", None)
    if coords is None:
        return annotated_count

    page_num = getattr(el.metadata, "page_number", None)
    if page_num is None:
        return annotated_count

    points = coords.points
    layout_w = coords.system.width
    layout_h = coords.system.height

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    page = pdf[page_num - 1]  # fitz is 0-indexed
    pw, ph = page.rect.width, page.rect.height

    rect = fitz.Rect(
        x_min / layout_w * pw,
        y_min / layout_h * ph,
        x_max / layout_w * pw,
        y_max / layout_h * ph,
    )
    annot = page.add_rect_annot(rect)
    annot.set_colors(stroke=(1, 0, 0))
    annot.set_border(width=2)
    annot.update()
    return annotated_count + 1


def visualize_retrieved_chunks(docs: list, pdf_path: Path, query: str, out_dir: Path) -> None:
    """
    Open the PDF once, draw bounding boxes for every retrieved chunk, then save.

    CompositeElements from chunking lose their own coordinates, so we fall back
    to annotating each orig_element inside them (the pre-chunking pieces).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "".join(c if c.isalnum() or c == "_" else "_" for c in query[:40])
    output_path = out_dir / f"{prefix}.pdf"

    pdf = fitz.open(str(pdf_path))
    annotated = 0

    for chunk in docs:
        # Try the chunk's own coordinates first
        if getattr(getattr(chunk, "metadata", None), "coordinates", None) is not None:
            annotated = _annotate_element(chunk, pdf, annotated)
        else:
            # Fall back to orig_elements (pre-chunking pieces with coordinates)
            orig_els = getattr(getattr(chunk, "metadata", None), "orig_elements", None) or []
            for el in orig_els:
                annotated = _annotate_element(el, pdf, annotated)

    pdf.save(str(output_path))
    print(f"Saved {annotated} annotation(s) to {output_path}")


def visualize_chunk(chunk, pdf_path: Path, output_path: Path) -> None:
    """Draw a red bounding box on a single chunk and save as a PDF."""
    visualize_retrieved_chunks([chunk], pdf_path, query="chunk", out_dir=output_path.parent)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal RAG pipeline")
    parser.add_argument(
        "stage",
        choices=["extract", "summarize", "index", "query"],
        help=(
            "extract  — partition PDF and save chunks\n"
            "summarize — generate summaries (reads chunks, writes summaries)\n"
            "index    — embed summaries into Chroma (reads chunks+summaries)\n"
            "query    — ask a question (reads Chroma+docstore)\n"
        ),
    )
    parser.add_argument("--question", "-q", type=str, help="Question for the query stage")
    parser.add_argument("--limit", "-n", type=int, default=None, help="Max chunks per type to summarize (for testing)")
    parser.add_argument("--test-image", action="store_true", help="Test mode: only summarize 1 image (skips text/tables)")
    parser.add_argument("--skip-images", action="store_true", help="Skip image summarization (uses Gemini)")
    parser.add_argument("--no-vision", action="store_true", help="Use Groq instead of Gemini for the query answer (text-only)")
    args = parser.parse_args()

    # ── extract ──────────────────────────────────────────────────────────────
    if args.stage == "extract":
        if not FILE_PATH.exists():
            raise FileNotFoundError(f"PDF not found at {FILE_PATH}.")
        chunks = extract_pdf(FILE_PATH)
        tables, texts, images = separate_elements(chunks)
        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump({"tables": tables, "texts": texts, "images": images}, f)
        print(f"\nSaved: {len(texts)} texts, {len(tables)} tables, {len(images)} images → {CHUNKS_PATH}")

    # ── summarize ────────────────────────────────────────────────────────────
    elif args.stage == "summarize":
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(f"No chunks found. Run 'extract' first.")
        with open(CHUNKS_PATH, "rb") as f:
            data = pickle.load(f)
        tables, texts, images = data["tables"], data["texts"], data["images"]

        if args.test_image:
            tables, texts, images = [], [], images[:1]
            print("Test mode: processing 1 image only")
        elif args.limit:
            tables, texts, images = tables[:args.limit], texts[:args.limit], images[:args.limit]
            print(f"Limiting to {args.limit} chunks per type for testing")

        if args.skip_images:
            print("Skipping image summarization.")
            images = []

        text_summaries, table_summaries, image_summaries = summarize_elements(
            tables, texts, images
        )
        with open(SUMMARIES_PATH, "w") as f:
            json.dump({"texts": text_summaries, "tables": table_summaries, "images": image_summaries}, f)
        print(f"\nSaved summaries → {SUMMARIES_PATH}")

    # ── index ─────────────────────────────────────────────────────────────────
    elif args.stage == "index":
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(f"No chunks found. Run 'extract' first.")
        if not SUMMARIES_PATH.exists():
            raise FileNotFoundError(f"No summaries found. Run 'summarize' first.")
        with open(CHUNKS_PATH, "rb") as f:
            data = pickle.load(f)
        with open(SUMMARIES_PATH, "r") as f:
            sums = json.load(f)
        build_retriever(
            data["tables"], data["texts"], data["images"],
            sums["texts"], sums["tables"], sums["images"],
        )

    # ── query ─────────────────────────────────────────────────────────────────
    elif args.stage == "query":
        if not CHROMA_PATH.exists() or not DOCSTORE_PATH.exists():
            raise FileNotFoundError("Index not found. Run 'index' first.")
        question = args.question or input("Question: ")
        retriever = load_retriever()
        chain, chain_with_sources = build_chain(retriever, vision=not args.no_vision)

        retrieved_docs = retriever.invoke(question)
        print(f"\nRetrieved {len(retrieved_docs)} docs:")
        for i, doc in enumerate(retrieved_docs):
            doc_type = type(doc).__name__
            coords = getattr(getattr(doc, "metadata", None), "coordinates", None)
            page = getattr(getattr(doc, "metadata", None), "page_number", None)
            orig_els = getattr(getattr(doc, "metadata", None), "orig_elements", None) or []
            preview = (doc.text[:80] if hasattr(doc, "text") else str(doc)[:80])
            print(f"  [{i}] {doc_type} | page={page} | coords={'yes' if coords else 'NO'} | {preview!r}")
            for j, el in enumerate(orig_els):
                el_coords = getattr(getattr(el, "metadata", None), "coordinates", None)
                el_page = getattr(getattr(el, "metadata", None), "page_number", None)
                print(f"      orig[{j}] {type(el).__name__} | page={el_page} | coords={'yes' if el_coords else 'NO'}")

        visualize_retrieved_chunks(
            retrieved_docs, FILE_PATH, query=question, out_dir=OUTPUT_PATH / "visualizations"
        )

        result = chain_with_sources.invoke(question)
        print(f"\nAnswer:\n{result['response']}")
