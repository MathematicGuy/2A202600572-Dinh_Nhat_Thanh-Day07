import os
import sys
import json

# Add parent directory to path so src package can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chunking import FixedSizeChunker, SentenceChunker, RecursiveChunker, ArticleChunker, LateChunker, PropositionChunker

def main():
    docs_dir = os.path.join("data", "law_documents")
    if not os.path.exists(docs_dir):
        print(f"Directory {docs_dir} not found. Creating it...")
        os.makedirs(docs_dir, exist_ok=True)
        # Create a sample test file if no files exist
        with open(os.path.join(docs_dir, "test_file.txt"), "w", encoding="utf-8") as f:
            f.write("Điều 1. Phạm vi điều chỉnh\nĐây là phạm vi điều chỉnh.\nĐiều 2. Đối tượng áp dụng\nĐây là đối tượng áp dụng.")

    # Read all text files
    texts = []
    for filename in os.listdir(docs_dir):
        if filename.endswith(".txt") and filename != "test_file.txt":
            filepath = os.path.join(docs_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    texts.append(content)

    print(f"Loaded {len(texts)} law documents for evaluation.")

    # Define chunkers
    chunkers = {
        "fixed_size": FixedSizeChunker(chunk_size=500, overlap=50),
        "by_sentences": SentenceChunker(max_sentences_per_chunk=3),
        "recursive": RecursiveChunker(chunk_size=500),
        "article_based": ArticleChunker(),
        "late_chunker": LateChunker(),
        "proposition_chunker": PropositionChunker()
    }

    # Evaluate each strategy
    evaluation_results = {}
    for name, chunker in chunkers.items():
        total_chunks = 0
        total_chars = 0
        min_len = float('inf')
        max_len = 0
        sample_chunk = ""

        for text in texts:
            doc_chunks = chunker.chunk(text)
            total_chunks += len(doc_chunks)
            for c in doc_chunks:
                c_len = len(c)
                total_chars += c_len
                if c_len < min_len:
                    min_len = c_len
                if c_len > max_len:
                    max_len = c_len
                if not sample_chunk and c_len > 10:
                    sample_chunk = c

        avg_length = total_chars / total_chunks if total_chunks > 0 else 0.0
        
        evaluation_results[name] = {
            "total_chunks": total_chunks,
            "avg_length": round(avg_length, 2),
            "min_length": min_len if min_len != float('inf') else 0,
            "max_length": max_len,
            "sample_preview": sample_chunk[:150] + "..." if len(sample_chunk) > 150 else sample_chunk
        }

    # Write to log.json
    output_path = "log.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, ensure_ascii=False, indent=2)

    print(f"Saved evaluation results of all chunking strategies to {output_path}:")
    print(json.dumps(evaluation_results, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
