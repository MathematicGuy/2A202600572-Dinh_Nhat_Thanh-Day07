import os
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Safe torch import
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class LateChunkingEmbedder:
    """
    Late Chunking Embedder.
    If PyTorch/transformers are available, runs client-side contextual pooling.
    Otherwise, calls the cloud JINA API for late-chunking embeddings.
    """
    def __init__(self, model_name: str = "jina-embeddings-v5-text-small"):
        self.model_name = model_name
        self.jina_api_key = os.getenv("JINA_API_KEY")
        self._use_local = False
        
        if HAS_TORCH:
            try:    
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                # Lazy imports to avoid heavy startup time if not needed immediately
                from transformers import AutoModel, AutoTokenizer
                
                # Map model name to local counterpart if using defaults
                local_model = "jinaai/jina-embeddings-v2-small-en" if "small" in model_name else "jinaai/jina-embeddings-v2-base-en"
                self.tokenizer = AutoTokenizer.from_pretrained(local_model, trust_remote_code=True)
                self.model = AutoModel.from_pretrained(local_model, trust_remote_code=True).to(self.device)
                self.model.eval()
                self._use_local = True
            except Exception as e:
                print(f"[WARNING] Local torch model loading failed: {e}. Falling back to JINA API.", flush=True)
                if not self.jina_api_key:
                    raise ValueError(f"Local model load failed ({e}) and JINA_API_KEY is missing from .env.")
        else:
            if not self.jina_api_key:
                raise ValueError("Torch is not installed and JINA_API_KEY is missing from .env.")

    def chunk_text_by_sentences(self, text: str) -> list[dict]:
        """
        Splits text into sentence chunks and returns text along with character offsets.
        """
        import re
        # Simple regex-based sentence splitter that tracks offsets
        sentences = []
        for match in re.finditer(r'[^.!?]+[.!?]?', text):
            sentence_text = match.group(0).strip()
            if sentence_text:
                sentences.append({
                    "text": sentence_text,
                    "start_char": match.start(),
                    "end_char": match.end()
                })
        return sentences

    def embed_late_chunking(self, text: str, chunks: list[dict], task: str = "retrieval.passage") -> list[list[float]]:
        """
        Embed the full text, then pool token embeddings based on chunk spans.
        Each chunk is dict containing keys: 'start_char', 'end_char', 'text'.
        """
        if HAS_TORCH and self._use_local:
            try:
                # Tokenize the full document with offset mapping to align characters with token indices
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=8192  # Supported context length for Jina v2
                )
                
                # Move inputs to device (except offset_mapping which is not supported by model forward)
                offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    model_output = self.model(**inputs)
                    # The first element is the sequence/token embeddings [1, sequence_length, embedding_dim]
                    token_embeddings = model_output[0][0] # shape: [sequence_length, embedding_dim]

                chunk_embeddings = []
                for chunk in chunks:
                    start_char = chunk["start_char"]
                    end_char = chunk["end_char"]
                    
                    # Find the token indices corresponding to character boundaries
                    token_indices = []
                    for idx, (tok_start, tok_end) in enumerate(offset_mapping):
                        # Skip padding or special tokens that have 0,0 mappings
                        if tok_start == 0 and tok_end == 0:
                            continue
                        # If token overlap with the chunk boundaries, select it
                        if tok_start >= start_char and tok_end <= end_char:
                            token_indices.append(idx)
                    
                    if len(token_indices) == 0:
                        # Fallback to mean pooling of all tokens if no exact match
                        chunk_emb = token_embeddings.mean(dim=0)
                    else:
                        # Mean pool the selected token embeddings for this chunk
                        chunk_emb = token_embeddings[token_indices].mean(dim=0)
                    
                    # Normalize vector
                    chunk_emb = chunk_emb / torch.norm(chunk_emb, p=2, dim=-1, keepdim=True)
                    chunk_embeddings.append(chunk_emb.cpu().tolist())
                    
                return chunk_embeddings
            except Exception as e:
                print(f"[WARNING] Local late chunking embedding execution failed: {e}. Falling back to JINA API.", flush=True)

        # Fallback to JINA Cloud API for late chunking
        import requests
        url = "https://api.jina.ai/v1/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.jina_api_key}"
        }
        payload = {
            "model": self.model_name,
            "task": task,
            "normalized": True,
            "input": [c["text"] for c in chunks],
            "late_chunking": True
        }
        resp = requests.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]


class PineconeRAGManager:
    """
    Manages Pinecone DB index lifecycle and CRUD operations for RAG MVP.
    """
    def __init__(self, api_key: str = None):
        api_key = api_key or os.getenv("PINECONE_API")
        if not api_key:
            raise ValueError("Pinecone API key is required. Set PINECONE_API env var or pass it in.")
        self.pc = Pinecone(api_key=api_key)

    def create_index_if_not_exists(self, index_name: str, dimension: int = 768, metric: str = "cosine"):
        """
        Creates index if it doesn't already exist.
        """
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if index_name not in existing_indexes:
            print(f"Creating Pinecone index: {index_name}...")
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print("Index created successfully.")
        else:
            print(f"Index '{index_name}' already exists.")

    def delete_index(self, index_name: str):
        """
        Deletes the Pinecone index.
        """
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if index_name in existing_indexes:
            print(f"Deleting Pinecone index: {index_name}...")
            self.pc.delete_index(index_name)
            print("Index deleted.")

    def get_index(self, index_name: str):
        """
        Gets an Index handle.
        """
        return self.pc.Index(index_name)

    def upsert_rag_chunks(self, index_name: str, doc_id: str, chunks: list[dict], embeddings: list[list[float]], namespace: str = "default"):
        """
        Upserts chunk vectors and metadata.
        Each chunk should contain keys: 'text'.
        """
        index = self.get_index(index_name)
        records = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            metadata = {
                "doc_id": doc_id,
                "chunk_index": idx,
                "text": chunk["text"]
            }
            # Merge any other keys present in the chunk dictionary
            for k, v in chunk.items():
                if k not in ["text"]:
                    metadata[k] = v
            records.append({
                "id": f"{doc_id}#chunk{idx}",
                "values": embedding,
                "metadata": metadata
            })
            
        # Upsert records in batch
        index.upsert(vectors=records, namespace=namespace)
        print(f"Successfully upserted {len(records)} chunks for document '{doc_id}' into namespace '{namespace}'.")

    def query_rag(self, index_name: str, query_vector: list[float], top_k: int = 3, namespace: str = "default", filter_dict: dict = None) -> list[dict]:
        """
        Queries Pinecone index for top_k most similar chunks.
        """
        index = self.get_index(index_name)
        response = index.query(
            namespace=namespace,
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict
        )
        results = []
        for match in response.get("matches", []):
            results.append({
                "id": match["id"],
                "score": match["score"],
                "text": match["metadata"]["text"] if match.get("metadata") else "",
                "metadata": match.get("metadata", {})
            })
        return results

    def delete_document_chunks(self, index_name: str, doc_id: str, namespace: str = "default"):
        """
        Deletes all vector chunks belonging to a specific document ID using a metadata filter.
        """
        index = self.get_index(index_name)
        # Delete using metadata filter
        index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=namespace)
        print(f"Deleted all chunks for document '{doc_id}' in namespace '{namespace}'.")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    print("Testing LateChunkingEmbedder...")
    embedder = LateChunkingEmbedder(model_name="jina-embeddings-v5-text-small")
    
    test_text = (
        "Quyền lợi bảo hiểm xã hội rất quan trọng. "
        "Người lao động cần nắm rõ điều kiện hưởng trợ cấp thai sản. "
        "Thời gian đóng BHXH tối thiểu là 6 tháng."
    )

    # Chunking
    chunks = embedder.chunk_text_by_sentences(test_text)
    print(f"\nGenerated {len(chunks)} sentence chunks:")
    for idx, c in enumerate(chunks):
        print(f"  [{idx}] ({c['start_char']} -> {c['end_char']}): {c['text']}")
        
    # Embedding
    print("\nEmbedding chunks using Late Chunking...")
    try:
        embeddings = embedder.embed_late_chunking(test_text, chunks)
        print(f"Successfully generated {len(embeddings)} vectors.")
        print(f"Vector dimensions: {len(embeddings[0])}")
        print(f"Sample values of first chunk vector (first 5 dimensions): {embeddings[0][:5]}")
    except Exception as e:
        print(f"Late chunking embedding failed: {e}")


