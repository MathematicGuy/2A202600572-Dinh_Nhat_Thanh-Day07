"""
run_rag_eval.py
---------------
End-to-end RAG evaluation script.

What it does:
  1. Reads benchmark Q&A pairs from data/law_documents/qa_dataset.csv
  2. Loads & chunks law documents with ArticleChunker → indexes into EmbeddingStore
  3. Calls the REAL Groq LLM (llama-3.1-8b-instant) to answer each query via RAG
  4. Scores each answer with cosine retrieval score + keyword-overlap vs gold answer
  5. Prints a summary table and saves full results to eval_results.json

Run from the project root:
    conda activate vin
    python tests/run_rag_eval.py
"""

import csv
import json
import os
import re
import sys

# ---------------------------------------------------------------------------
# Path setup so `src` package is importable when run from any directory
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"))

from src.chunking import ArticleChunker, compute_similarity
from src.embeddings import get_active_embedder
from src.store import EmbeddingStore
from src.models import Document
from src.agent import KnowledgeBaseAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_article_number(text: str) -> int:
    match = re.search(r'(?i)Điều\s+(\d+)', text)
    return int(match.group(1)) if match else -1


def load_qa_dataset(csv_path: str) -> list[dict]:
    """
    Parse qa_dataset.csv.
    Columns: STT, Benchmark Query, Gold Answer
    STT values have markdown bold markers like **1**, **2**, ...
    """
    queries = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stt_raw = (row.get("STT") or row.get("\ufeffSTT") or "").replace("*", "").strip()
            if not stt_raw.isdigit():
                continue
            q_id      = int(stt_raw)
            query_txt = row.get("Benchmark Query", "").strip()
            gold      = row.get("Gold Answer", "").strip()

            # Map query ID to law domain (matches document filenames)
            if 1 <= q_id <= 5:
                law_type = "BHXH"
            elif 6 <= q_id <= 10:
                law_type = "Hon Nhan"
            else:
                law_type = "Lao Dong"

            queries.append({
                "id":          q_id,
                "query":       query_txt,
                "gold_answer": gold,
                "law_type":    law_type,
            })
    return queries


def guess_law_type(filename: str) -> str:
    fname = filename.lower()
    if "bhxh" in fname:
        return "BHXH"
    if "hon_nhan" in fname or "honnhan" in fname or "hon-nhan" in fname:
        return "Hon Nhan"
    if "lao_dong" in fname or "laodong" in fname or "lao-dong" in fname:
        return "Lao Dong"
    return "Unknown"


def build_groq_llm(api_key: str, model: str = "llama-3.1-8b-instant"):
    """Return a callable that sends a prompt to Groq and returns the text reply."""
    from groq import Groq
    import time
    client = Groq(api_key=api_key)

    def call(prompt: str) -> str:
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Bạn là trợ lý pháp lý. Hãy trả lời câu hỏi dựa trên các đoạn văn bản luật "
                                "được cung cấp trong ngữ cảnh. Trả lời ngắn gọn, chính xác, bằng tiếng Việt."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=400,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait_time = (attempt + 1) * 6
                    print(f"\n⚠️  Groq Rate limit hit. Waiting {wait_time}s before retrying...", flush=True)
                    time.sleep(wait_time)
                else:
                    raise e
        raise Exception("Failed to get response from Groq after multiple attempts due to rate limit.")

    return call


def keyword_overlap(answer: str, gold: str) -> float:
    """
    Simple lexical recall: fraction of unique gold-answer words
    that also appear in the RAG answer (0.0 – 1.0).
    """
    gold_tokens = set(re.findall(r'\w+', gold.lower()))
    ans_tokens  = set(re.findall(r'\w+', answer.lower()))
    if not gold_tokens:
        return 0.0
    return round(len(gold_tokens & ans_tokens) / len(gold_tokens), 3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    docs_dir = os.path.join(BASE_DIR, "data", "law_documents")
    csv_path = os.path.join(BASE_DIR, "tests", "laws_qa_dataset.csv")

    # --- 1. Load QA benchmark ------------------------------------------
    if not os.path.exists(csv_path):
        print('DATA PATH:', csv_path)
        print(f"[ERROR] laws_qa_dataset.csv not found at: {csv_path}")
        sys.exit(1)

    queries = load_qa_dataset(csv_path)
    print(f"✅  Loaded {len(queries)} benchmark Q&A pairs from qa_dataset.csv")

    # --- 2. Load & chunk law documents ----------------------------------
    chunker = ArticleChunker()
    store   = EmbeddingStore(collection_name="article_based")
    all_docs: list[Document] = []
    chunk_idx = 0

    for filename in sorted(os.listdir(docs_dir)):
        if not filename.endswith(".txt") or filename == "test_file.txt":
            continue
        law_type = guess_law_type(filename)
        filepath = os.path.join(docs_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            continue
        for chunk in chunker.chunk(content):
            all_docs.append(Document(
                id=f"{filename}_chunk_{chunk_idx}",
                content=chunk,
                metadata={
                    "doc_id":          filename,
                    "law_type":        law_type,
                    "article_number":  extract_article_number(chunk),
                },
            ))
            chunk_idx += 1

    store.add_documents(all_docs)
    print(f"✅  Indexed {len(all_docs)} article chunks into EmbeddingStore\n")

    # --- 3. Wire up REAL Groq LLM --------------------------------------
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        print("[ERROR] GROQ_API_KEY is missing from .env")
        sys.exit(1)

    llm_fn = build_groq_llm(groq_key)
    agent  = KnowledgeBaseAgent(store=store, llm_fn=llm_fn)

    # --- 4. Evaluate ---------------------------------------------------
    embedder = get_active_embedder()
    
    results              = []
    total_ret_score      = 0.0
    total_overlap        = 0.0
    total_semantic_sim   = 0.0

    header = f"{'ID':>3}  {'Law':>9}  {'Cos':>6}  {'Overlap':>7}  {'Semantic':>8}  Query"
    print("=" * 102)
    print(header)
    print("=" * 102)

    for q in queries:
        # Retrieve with metadata filter (law domain)
        retrieved = store.search_with_filter(
            q["query"], top_k=3, metadata_filter={"law_type": q["law_type"]}
        )
        top1_text  = retrieved[0]["content"] if retrieved else ""
        top1_score = retrieved[0]["score"]   if retrieved else 0.0

        # Real LLM generates an answer from retrieved context
        rag_answer = agent.answer(q["query"], top_k=3)

        # Score lexical overlap
        overlap = keyword_overlap(rag_answer, q["gold_answer"])
        
        # Score semantic similarity
        ans_vector = embedder(rag_answer)
        gold_vector = embedder(q["gold_answer"])
        semantic_sim = compute_similarity(ans_vector, gold_vector)

        total_ret_score += top1_score
        total_overlap   += overlap
        total_semantic_sim += semantic_sim

        results.append({
            "id":                  q["id"],
            "law_type":            q["law_type"],
            "query":               q["query"],
            "gold_answer":         q["gold_answer"],
            "retrieval_score":     round(top1_score, 3),
            "top_1_preview":       top1_text[:120].replace("\n", " ") + "...",
            "rag_answer":          rag_answer,
            "keyword_overlap":     overlap,
            "semantic_similarity": round(semantic_sim, 3)
        })

        print(
            f"{q['id']:>3}  {q['law_type']:>9}  {top1_score:>6.3f}  {overlap:>7.3f}  {semantic_sim:>8.3f}"
            f"  {q['query'][:52]}..."
        )

    n             = len(queries)
    avg_cos       = total_ret_score / n if n else 0
    avg_overlap   = total_overlap   / n if n else 0
    avg_semantic  = total_semantic_sim / n if n else 0

    print("=" * 102)
    print(f"{'AVG':>3}  {'':>9}  {avg_cos:>6.3f}  {avg_overlap:>7.3f}  {avg_semantic:>8.3f}")
    print("=" * 102)
    print(
        f"\n📊  {n} queries evaluated  |  "
        f"avg retrieval cosine = {avg_cos:.3f}  |  "
        f"avg keyword overlap  = {avg_overlap:.3f}  |  "
        f"avg semantic similarity = {avg_semantic:.3f}"
    )

    # --- 5. Save full report -------------------------------------------
    out_path = os.path.join(BASE_DIR, "eval_results.json")
    report = {
        "queries_run":           n,
        "avg_retrieval_cosine":  round(avg_cos, 4),
        "avg_keyword_overlap":   round(avg_overlap, 4),
        "avg_semantic_similarity": round(avg_semantic, 4),
        "results":               results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"✅  Full report saved → {out_path}")


if __name__ == "__main__":
    main()
