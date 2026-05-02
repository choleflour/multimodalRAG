# Multimodal RAG Pipeline

A retrieval-augmented generation system that extracts and indexes text, tables, and images from PDFs, then answers questions using semantic search over summarized content.

---

## Setup

### Dependencies

Install the following system packages:

```bash
# macOS
brew install poppler tesseract libmagic

# Ubuntu/Debian
sudo apt install poppler-utils tesseract-ocr libmagic1
```

### Environment Variables

```bash
GEMINI_API_KEY=your_key_here
LANGCHAIN_API_KEY=your_key_here
LANGCHAIN_TRACING_V2=true
```

---

## Usage

```bash
python main.py extract        # Partition PDF → saves content/chunks.pkl
python main.py summarize      # Generate LLM summaries → saves content/summaries.json
python main.py index          # Embed into Chroma → saves content/chroma_db/
python main.py query -q "Your question here"
```

---

## Pipeline Overview

### 1. Extract

Uses `unstructured` (not LangChain's built-in loader) to partition the PDF with a high-resolution strategy, pulling out **text**, **tables** (with structure), and **images** (as base64 payloads).

```python
from unstructured.partition.pdf import partition_pdf

chunks = partition_pdf(
    strategy="hi_res",                          # Required for table inference
    infer_table_structure=True,
    extract_image_block_types=["Image"],        # Add "Table" to also extract table images
    extract_image_block_to_payload=True,        # Stores base64 image in metadata
    chunking_strategy="by_title",               # Groups related content together
    max_characters=10000,
    combine_text_under_n_chars=2000,
    new_after_n_chars=6000,
)
```

Extracted chunks are separated into three lists: `texts`, `tables`, and `images`.

> **Note:** The chunking parameters (`max_characters`, `combine_text_under_n_chars`, `new_after_n_chars`) can be tuned — automating a search for the optimal chunking strategy is a potential improvement.

---

### 2. Summarize

Generates a short LLM summary for each extracted element. **Summaries are what get embedded**, not the raw chunks — this keeps the vector space focused and reduces irrelevant retrieval.

| Element | Model | Prompt focus |
|--------|-------|--------------|
| Text / Tables | Llama 3.1 via Groq | Concise factual summary |
| Images | Gemini (multimodal) | Detailed visual description, graph-aware |

**Text/Table prompt:**
> "You are an assistant tasked with summarizing tables and text. Respond only with the summary, no additional commentary."

**Image prompt:**
> "Describe the image in detail. Focus on: main content and purpose, key data/findings, graphs/plots/visualizations, labels and numerical values, and any concepts illustrated. Be specific and concrete."

Uses `ChatPromptTemplate`, `StrOutputParser`, and `chain.batch()` from LangChain.

---

### 3. Index

Loads summaries and original chunks into a `MultiVectorRetriever`:

```python
from langchain.vectorstores import Chroma
from langchain.storage import InMemoryStore
from langchain.retrievers.multi_vector import MultiVectorRetriever

vectorstore = Chroma(
    collection_name="multi_modal_rag",
    embedding_function=OpenAIEmbeddings()
)
store = InMemoryStore()

retriever = MultiVectorRetriever(
    vectorstore=vectorstore,   # Stores embedded summaries (used for semantic search)
    docstore=store,            # Stores original chunks (returned at query time)
    id_key="doc_id",
)
```

Each summary is linked to its original chunk via a UUID `doc_id`. What gets stored differs by element type:

| Element | Chroma (vectorstore) | InMemoryStore (docstore) |
|---------|---------------------|--------------------------|
| Text | Summary (embedded) | Original chunk |
| Table | Summary (embedded) | Original chunk |
| Image | Summary (embedded) | **Image summary (text)** ← not raw base64 |

> **Why store image summaries instead of raw base64?**
> At query time, we want original text/table chunks fed directly into the prompt (accurate, no info loss), but for images we want the text summary — not the raw base64. Storing image summaries in the docstore keeps retrieval consistent: `parse_docs` only ever handles text, and the prompt stays clean without needing a live vision model at query time.

---

### 4. Query

At query time, the retriever finds the most relevant summaries, fetches the stored docs, builds a prompt, and passes everything to Gemini.

**Prompt template:**
> "Answer the question based only on the following context, which can include text, tables, and the below image.
> Context: {context_text}
> Question: {user_question}"

The chain is built with `RunnablePassthrough` and `RunnableLambda`:
- `parse_docs` splits retrieved docs — all content is text (original chunks for text/tables, summaries for images)
- No base64 decoding needed at query time

---

## Architecture

```
PDF
 └── unstructured.partition_pdf
      ├── texts ──────────────────► text summaries ──► Chroma (embeddings)
      │                                                      │
      │   docstore: original chunks ◄─────────────────────── │
      │                                                      │
      ├── tables ─────────────────► table summaries ──► Chroma (embeddings)
      │                                                      │
      │   docstore: original chunks ◄─────────────────────── │
      │                                                      │
      └── images ─────────────────► image summaries ──► Chroma (embeddings)
                                          │                   │
                                          └──► docstore ◄──── │
                                          (summary as text,
                                           not raw base64)
                                                  │
                                                  ▼
                                        MultiVectorRetriever
                                        (returns: text chunks +
                                         table chunks +
                                         image summaries as text)
                                                  │
                                                  ▼
                                        Gemini prompt (text only)
                                                  │
                                                  ▼
                                              Answer
```

---

## Retrieval Visualization

The pipeline can output an annotated PDF with **red boxes highlighting the exact chunks retrieved** for a given query. This is useful for debugging retrieval quality — if the boxes are in the wrong places, your summaries or embeddings likely need improvement.

> If retrieved chunks map to unexpected sections, revisit your chunking parameters, summarization prompts, or embedding model.

---

## Known Issues / TODOs
- [ ] Vision model integration incomplete
- [ ] **Next step:** Build frontend GUI