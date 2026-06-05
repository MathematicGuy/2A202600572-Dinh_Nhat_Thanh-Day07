import os
import sys
import json
import re
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.chunking import FixedSizeChunker, SentenceChunker, RecursiveChunker, ArticleChunker, LateChunker, PropositionChunker
from src.embeddings import get_active_embedder
from advance_chunking.late_chunking import PineconeRAGManager

def extract_article_number(text: str) -> int:
    match = re.search(r'(?i)Điều\s+(\d+)', text)
    return int(match.group(1)) if match else -1

def guess_law_type(filename: str) -> str:
    fname = filename.lower()
    if "bhxh" in fname:
        return "BHXH"
    if "hon_nhan" in fname or "honnhan" in fname or "hon-nhan" in fname:
        return "Hon Nhan"
    if "lao_dong" in fname or "laodong" in fname or "lao-dong" in fname:
        return "Lao Dong"
    return "Unknown"

# ---------------------------------------------------------------------------
# Styling & Aesthetics
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Legal RAG Sandbox & Chunker",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark glassmorphism styling
st.markdown("""
<style>
    /* Main style */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 23, 42) 0%, rgb(9, 15, 29) 90%);
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(17, 24, 39, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Card headers & highlights */
    h1, h2, h3 {
        color: #6366f1 !important;
        font-weight: 700 !important;
    }
    
    /* Info box and alert styling */
    .stAlert {
        background-color: rgba(30, 41, 59, 0.7) !important;
        border: 1px solid rgba(99, 102, 241, 0.3) !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }
    
    /* Custom container glassmorphism */
    .glass-container {
        background: rgba(30, 41, 59, 0.45);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(4px);
        margin-bottom: 20px;
    }
    
    /* Styled labels */
    .highlight-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #818cf8;
        font-weight: 600;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Global Initializations
# ---------------------------------------------------------------------------
DOCS_DIR = os.path.join(BASE_DIR, "data", "law_documents")
JSON_CACHE_PATH = os.path.join(BASE_DIR, "chunk_preview_results.json")
INDEX_NAME = "vin-laws-index"

os.makedirs(DOCS_DIR, exist_ok=True)

# Persistent JSON Chunks Cache loader/saver
def load_preview_cache() -> dict:
    if os.path.exists(JSON_CACHE_PATH):
        try:
            with open(JSON_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_preview_cache(cache: dict):
    with open(JSON_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# Sidebar Settings
# ---------------------------------------------------------------------------
st.sidebar.title("⚖️ RAG Practitioner Sandbox")
st.sidebar.markdown("---")

# Strategy Picker
STRATEGY_MAP = {
    "Fixed Size": "fixed_size",
    "By Sentences": "by_sentences",
    "Recursive": "recursive",
    "Article Based": "article_based",
    "Late Chunker": "late_chunker",
    "Proposition Chunker": "proposition_chunker"
}
strategy_label = st.sidebar.selectbox("Choose Chunking Strategy", list(STRATEGY_MAP.keys()), index=3)
strategy_key = STRATEGY_MAP[strategy_label]

st.sidebar.markdown("### 📥 Upload Legal File")
uploaded_file = st.sidebar.file_uploader("Upload new Law Document (.txt)", type=["txt"])

# Display configuration
try:
    embedder = get_active_embedder()
    emb_provider = os.getenv("EMBEDDING_PROVIDER", "openai").upper()
    st.sidebar.success(f"🤖 Embedder: {emb_provider}")
except Exception as e:
    st.sidebar.error(f"Failed to load embedder: {e}")

st.sidebar.markdown("---")
sync_db_btn = st.sidebar.button("🔄 Sync Namespace Database", use_container_width=True)

# ---------------------------------------------------------------------------
# Main Logic / File Saving & Auto-Indexing (Option B)
# ---------------------------------------------------------------------------
st.title("⚖️ Landing Page & Chunk Preview Dashboard")

if uploaded_file is not None:
    dest_path = os.path.join(DOCS_DIR, uploaded_file.name)
    if not os.path.exists(dest_path):
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"💾 File saved successfully -> `data/law_documents/{uploaded_file.name}`")
        
        # Option B: Auto-index to the currently active namespace in Pinecone
        st.info(f"⚡ Auto-indexing `{uploaded_file.name}` into Pinecone namespace `{strategy_key}`...")
        try:
            # Re-read file
            with open(dest_path, "r", encoding="utf-8") as f:
                text_content = f.read().strip()
                
            # Chunk and embed
            if strategy_key == "late_chunker":
                from advance_chunking.late_chunking import LateChunkingEmbedder
                late_embedder = LateChunkingEmbedder()
                sentence_chunks = late_embedder.chunk_text_by_sentences(text_content)
                raw_chunks = [c["text"] for c in sentence_chunks]
                embeddings = late_embedder.embed_late_chunking(text_content, sentence_chunks)
                active_index = "vin-laws-index-1024"
            else:
                if strategy_key == "fixed_size":
                    chunker = FixedSizeChunker(chunk_size=500, overlap=50)
                elif strategy_key == "by_sentences":
                    chunker = SentenceChunker(max_sentences_per_chunk=3)
                elif strategy_key == "recursive":
                    chunker = RecursiveChunker(chunk_size=500)
                elif strategy_key == "proposition_chunker":
                    chunker = PropositionChunker()
                else:
                    chunker = ArticleChunker()
                
                raw_chunks = chunker.chunk(text_content)
                embeddings = [embedder(c) for c in raw_chunks]
                active_index = INDEX_NAME
            
            # Format chunks with text key for manager and extract law_type and article_number
            law_type = guess_law_type(uploaded_file.name)
            manager_chunks = []
            for c in raw_chunks:
                art_num = extract_article_number(c)
                manager_chunks.append({
                    "text": c,
                    "law_type": law_type,
                    "article_number": art_num
                })
            
            dim = len(embeddings[0]) if embeddings else (1024 if strategy_key == "late_chunker" else 1536)
            
            # Upsert into Pinecone
            pm = PineconeRAGManager()
            pm.create_index_if_not_exists(active_index, dimension=dim)
            pm.upsert_rag_chunks(
                index_name=active_index,
                doc_id=uploaded_file.name,
                chunks=manager_chunks,
                embeddings=embeddings,
                namespace=strategy_key
            )
            st.success(f"✅ Auto-indexed {len(raw_chunks)} chunks into Pinecone namespace: `{strategy_key}`!")
        except Exception as e:
            st.error(f"❌ Failed to index uploaded file: {e}")

# ---------------------------------------------------------------------------
# Sync All Documents functionality
# ---------------------------------------------------------------------------
if sync_db_btn:
    st.info(f"🔄 Re-chunking and syncing all law documents into Pinecone namespace `{strategy_key}`...")
    try:
        files = [f for f in os.listdir(DOCS_DIR) if f.endswith(".txt") and f != "test_file.txt"]
        if not files:
            st.warning("No documents found in `data/law_documents/` to sync.")
        else:
            pm = PineconeRAGManager()
            total_indexed = 0
            
            for fname in files:
                fpath = os.path.join(DOCS_DIR, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    text_content = f.read().strip()
                if not text_content:
                    continue
                
                if strategy_key == "late_chunker":
                    from advance_chunking.late_chunking import LateChunkingEmbedder
                    late_embedder = LateChunkingEmbedder()
                    sentence_chunks = late_embedder.chunk_text_by_sentences(text_content)
                    raw_chunks = [c["text"] for c in sentence_chunks]
                    embeddings = late_embedder.embed_late_chunking(text_content, sentence_chunks)
                    active_index = "vin-laws-index-1024"
                else:
                    if strategy_key == "fixed_size":
                        chunker = FixedSizeChunker(chunk_size=500, overlap=50)
                    elif strategy_key == "by_sentences":
                        chunker = SentenceChunker(max_sentences_per_chunk=3)
                    elif strategy_key == "recursive":
                        chunker = RecursiveChunker(chunk_size=500)
                    elif strategy_key == "proposition_chunker":
                        chunker = PropositionChunker()
                    else:
                        chunker = ArticleChunker()
                    
                    raw_chunks = chunker.chunk(text_content)
                    embeddings = [embedder(c) for c in raw_chunks]
                    active_index = INDEX_NAME
                
                law_type = guess_law_type(fname)
                manager_chunks = []
                for c in raw_chunks:
                    art_num = extract_article_number(c)
                    manager_chunks.append({
                        "text": c,
                        "law_type": law_type,
                        "article_number": art_num
                    })
                
                if embeddings:
                    dim = len(embeddings[0])
                    pm.create_index_if_not_exists(active_index, dimension=dim)
                    # Clear existing document chunks from Pinecone before writing
                    try:
                        pm.delete_document_chunks(active_index, doc_id=fname, namespace=strategy_key)
                    except Exception:
                        pass
                    pm.upsert_rag_chunks(
                        index_name=active_index,
                        doc_id=fname,
                        chunks=manager_chunks,
                        embeddings=embeddings,
                        namespace=strategy_key
                    )
                    total_indexed += len(raw_chunks)
            st.success(f"🎉 Namespace `{strategy_key}` successfully synced! Total chunks indexed: {total_indexed}")
    except Exception as e:
        st.error(f"❌ Sync failed: {e}")

# ---------------------------------------------------------------------------
# Chunk Preview Section (Page 1 Main)
# ---------------------------------------------------------------------------
st.markdown("### 🔍 Document Chunk Preview")

files = sorted([f for f in os.listdir(DOCS_DIR) if f.endswith(".txt") and f != "test_file.txt"])
if not files:
    st.info("No law documents available in `data/law_documents/`. Upload a file in the sidebar to get started.")
else:
    selected_doc = st.selectbox("Select Law Document to Preview", files)
    
    # Cache lookup
    cache = load_preview_cache()
    cache_key = f"{selected_doc}_{strategy_key}"
    
    if cache_key in cache:
        chunks = cache[cache_key]
        st.caption("⚡ Loaded chunks from persistent cache (`chunk_preview_results.json`).")
    else:
        st.caption("🔄 Computing chunks and updating persistent cache...")
        fpath = os.path.join(DOCS_DIR, selected_doc)
        with open(fpath, "r", encoding="utf-8") as f:
            text_content = f.read().strip()
            
        if strategy_key == "fixed_size":
            chunker = FixedSizeChunker(chunk_size=500, overlap=50)
        elif strategy_key == "by_sentences":
            chunker = SentenceChunker(max_sentences_per_chunk=3)
        elif strategy_key == "recursive":
            chunker = RecursiveChunker(chunk_size=500)
        elif strategy_key == "late_chunker":
            chunker = LateChunker()
        elif strategy_key == "proposition_chunker":
            chunker = PropositionChunker()
        else:
            chunker = ArticleChunker()
            
        chunks = chunker.chunk(text_content)
        cache[cache_key] = chunks
        save_preview_cache(cache)
        st.success("💾 Chunks persisted to JSON cache!")

    num_chunks = len(chunks)
    if num_chunks == 0:
        st.warning("Selected document contains no text or generated 0 chunks.")
    else:
        st.markdown(f"**Total Chunks generated under `{strategy_label}` strategy:** `{num_chunks}`")
        
        # Slider/Selector to display exactly 1 chunk
        selected_idx = st.slider("Select Chunk to Inspect", 1, num_chunks, 1) - 1
        
        st.markdown(f"<div class='highlight-label'>Chunk {selected_idx + 1} of {num_chunks} ({len(chunks[selected_idx])} chars)</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="glass-container">
            <pre style="white-space: pre-wrap; font-family: monospace; color: #e2e8f0; margin: 0;">{chunks[selected_idx]}</pre>
        </div>
        """, unsafe_allow_html=True)
