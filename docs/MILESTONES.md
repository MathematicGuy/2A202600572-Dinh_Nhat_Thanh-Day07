# Lab 7 Milestones & Progress Tracking
> **Roadmap for Day 7 — Data Foundations: Embedding & Vector Store**

Use this document to track your progress and coordinate deliverables with your group.

---

## 🗺️ Progress Overview

```mermaid
gantt
    title Lab 7 Progress Status
    dateFormat  X
    axisFormat %s
    section Phase 1
    Part 1: Warm-up Answers      :done, p1, 0, 10
    Part 2: Core Coding Tasks    :done, p2, 10, 20
    section Phase 2
    Part 3: Document Gathering   :done, p3, 20, 30
    Part 3: Custom Chunking      :done, p4, 30, 40
    Part 3: Benchmark Queries    :done, p5, 40, 50
    Part 3: Evaluative Runs      :done, p6, 50, 60
```

---

## 🎯 Detailed Milestones

### Milestone 1 — Warm-up (Individual) ➔ `[COMPLETE]`
*Answers should be written in your individual report: `report/REPORT.md` (Section 1).*

- [x] **Task 1.1 — Cosine Similarity Concept**: Explain conceptually what high cosine similarity means and provide high/low similarity sentence examples. Discuss why it is preferred over Euclidean distance for text.
- [x] **Task 1.2 — Chunking Math**: Solve the chunking mathematical estimations:
  - Calculate the expected chunk count for a 10,000-char document using `chunk_size=500`, `overlap=50`.
  - Re-estimate for `overlap=100` and explain the pros and cons of larger overlaps.

---

### Milestone 2 — Core Coding Tasks (Individual) ➔ `[COMPLETE]`
*All local test suites pass. Code implemented in `src/`.*

- [x] **`src/models.py`**: Document data model.
- [x] **`src/chunking.py`**:
  - [x] `FixedSizeChunker` (character-level chunks).
  - [x] `SentenceChunker` (regular expression sentence splits).
  - [x] `RecursiveChunker` (prioritized hierarchical splits).
  - [x] `compute_similarity` (cosine similarity metric).
  - [x] `ChunkingStrategyComparator` (averages and length stats).
  - [x] `LateChunker` & `PropositionChunker` abstract wrappers.
- [x] **`src/store.py`**:
  - [x] `EmbeddingStore` constructor & schema.
  - [x] `add_documents` indexing.
  - [x] Dot-product similarity searches (`search`, `search_with_filter`).
  - [x] Document lifecycle (`get_collection_size`, `delete_document`).
- [x] **`src/agent.py`**:
  - [x] `KnowledgeBaseAgent` RAG prompt assembly and answer extraction.
- [x] **Validation**: Passed 50/50 test cases via `pytest tests/ -v`.

---

### Milestone 3 — Document Selection & Custom Strategy (Group) ➔ `[COMPLETE]`
*Collaborate with your group to choose a topic and design ingestion.*

- [x] **Task 3.1 — Ingest Group Documents**: Collect 5-10 text/markdown documents in a specific domain (e.g., FAQ, SOP, policies) and store them under `data/`.
- [x] **Task 3.2 — Metadata Schema**: Define at least 2 metadata fields per document (e.g., `category`, `date`, `difficulty`).
- [x] **Task 3.3 — Implement Custom Chunking Strategy**: Create your custom chunking class (e.g., Q&A splitter, header splitter) and compare it against the baseline.
- [x] **Task 3.4 — Cosine Similarity Predictions**: Select 5 pairs of sentences, predict their similarities, calculate actual scores with `compute_similarity`, and document reflections.

---

### Milestone 4 — Benchmark Evaluation & Reporting (Group) ➔ `[COMPLETE]`
*Perform RAG retrieval comparisons.*

- [x] **Task 4.1 — Benchmark Queries**: Write 5 benchmark query prompts along with their "Gold Answers". At least 1 query must require metadata pre-filtering.
- [x] **Task 4.2 — Group Runs**: Run the queries with your custom strategies, document the top-3 returns, and compare retrieval quality (Precision, recall trade-offs, chunk coherence).
- [x] **Task 4.3 — Failure Analysis**: Identify at least 1 failure case (e.g., bad boundaries, missing metadata, vague prompt) and outline mitigation steps.
- [x] **Task 4.4 — Final Submission**:
  - Verify tests: `pytest tests/ -v`
  - Complete your individual report: `report/REPORT.md`
  - Submit the zip package containing code and report to LMS.
