# Project RAG Pipeline Workflow
> **Single Source of Truth** for the `Doc` ➔ `Chunking` ➔ `Late Chunking Embeddings` ➔ `Pinecone Vector Store` Pipeline.

---

## 1. High-Level Architecture

The workflow leverages **Late Chunking** to overcome context loss (e.g., pronoun references, thematic continuity) that occurs when splitting text into chunks prior to embedding. Instead of embedding chunks in isolation, the entire document is passed through the model first to capture contextualized token-level representations, which are then pooled according to character offset boundaries.

```mermaid
graph TD
    A[Raw Document / MD / TXT] --> B[Sentence / Regex Chunking]
    B --> C[Extract Boundaries: start_char & end_char]
    A --> D[Encode Full Document using Transformer]
    D --> E[Contextual Token-level Embeddings]
    C --> F[Align Character Spans to Token Indices]
    E --> G[Late Chunking: Mean Pool Token Spans]
    G --> H[Pinecone Upsert: Vectors + Metadata]
```

---

## 2. Detailed Pipeline Steps

### Step 1: Ingestion & Text Segmentation
The document is read as a raw string and chunked into semantically coherent segments (e.g., sentences or semantic boundaries). For each chunk, the character-level boundaries (`start_char` and `end_char`) are tracked.
- **Data Structure**: `{"text": "...", "start_char": 0, "end_char": 42}`

### Step 2: Full Document Tokenization & Encoding
The entire document is tokenized as a single sequence.
- The tokenizer is configured to return `offset_mapping=True`. This mapping informs us which character positions in the original text correspond to each token index.
- The tokenized input sequence is sent to the transformer model (e.g., Jina AI's `jina-embeddings-v2-small-en` or Nomic AI's `nomic-embed-text-v1.5`) to output contextual token-level embeddings.

### Step 3: Offset Alignment & Late Pooling
For each chunk defined in Step 1:
1. Locate all token indices whose character start and end offsets fall within the chunk's `[start_char, end_char]` bounds.
2. Group the token vectors matching those indices.
3. Apply **Mean Pooling** (averaging) over the selected token vectors.
4. Apply **L2 Normalization** to output the final chunk vector.

### Step 4: Pinecone DB Operations
1. **Lifecycle Checks**: Ensure the serverless vector index exists with matching dimension sizes (e.g., 768) and a metric (`cosine`).
2. **Upsert records**: Format vectors along with a composite ID (`doc_id#chunk_idx`) and metadata properties:
   - `doc_id`: Unique identifier of parent document
   - `text`: Raw text of the chunk
   - `chunk_index`: Sequence order of the chunk
3. **Selective Cleanup**: Delete existing vectors using metadata filters `{"doc_id": {"$eq": doc_id}}` before updating documents to avoid duplication.

---

## 3. Query & Retrieval Flow

When a user asks a question, the retrieval flow targets the most relevant chunks using the same context-aware embedding model.

```mermaid
sequenceDiagram
    autonumber
    User->>RAG System: Query Text ("What is Late Chunking?")
    RAG System->>Embedder: Tokenize + Mean Pool query tokens
    Embedder->>RAG System: Query Vector (768d)
    RAG System->>Pinecone: Query vector + Namespace + Top-K (optional Metadata Filter)
    Pinecone-->>RAG System: Matches (ID, Similarity Score, Metadata Text)
    RAG System->>LLM Agent: Prompt (Retrieved Contexts + Query)
    LLM Agent-->>User: Grounded Answer
```

---

## 4. Code Usage Reference

To use these modular components in your application, reference the classes in [Late_Chunking.py](file:///d:/Personlich/AIO/AIO2025%20-%20Main/_2026_Research/VIN%20Practitioner/Day07-Lab-Data-Foundations/Late_Chunking.py):

```python
from Late_Chunking import LateChunkingEmbedder, PineconeRAGManager

# 1. Initialize
embedder = LateChunkingEmbedder(model_name="jinaai/jina-embeddings-v2-small-en")
manager = PineconeRAGManager(api_key="your-api-key")

# 2. Process & Embed Document
text = "Your long RAG document goes here..."
chunks = embedder.chunk_text_by_sentences(text)
embeddings = embedder.embed_late_chunking(text, chunks)

# 3. Store in Pinecone
manager.create_index_if_not_exists("rag-index", dimension=768)
manager.upsert_rag_chunks("rag-index", "doc_101", chunks, embeddings)

# 4. Search
query_text = "specific question about the document"
query_chunks = [{"start_char": 0, "end_char": len(query_text), "text": query_text}]
query_vector = embedder.embed_late_chunking(query_text, query_chunks)[0]

results = manager.query_rag("rag-index", query_vector, top_k=3)
for match in results:
    print(match["score"], match["text"])
```
