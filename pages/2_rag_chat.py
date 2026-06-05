import os
import sys
import csv
import re
import streamlit as st
from groq import Groq

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.embeddings import get_active_embedder
from advance_chunking.late_chunking import PineconeRAGManager

# ---------------------------------------------------------------------------
# Styling & Aesthetics
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Q&A Chat Monitor",
    page_icon="💬",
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
    
    /* Chat message bubble styling */
    .chat-bubble-user {
        background: rgba(99, 102, 241, 0.25);
        border: 1px solid rgba(99, 102, 241, 0.5);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #f1f5f9;
    }
    
    .chat-bubble-assistant {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #f1f5f9;
    }
    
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
INDEX_NAME = "vin-laws-index"
CSV_PATH = os.path.join(BASE_DIR, "data", "laws_qa_dataset.csv")

# Initialize Pinecone & Embedder
try:
    embedder = get_active_embedder()
    pm = PineconeRAGManager()
except Exception as e:
    st.error(f"Error connecting to backend services: {e}")

# ---------------------------------------------------------------------------
# Load Benchmark QA pairs
# ---------------------------------------------------------------------------
@st.cache_data
def load_qa_pairs(path: str) -> list[dict]:
    queries = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    stt_raw = (row.get("STT") or row.get("\ufeffSTT") or "").replace("*", "").strip()
                    if not stt_raw.isdigit():
                        continue
                    queries.append({
                        "id": int(stt_raw),
                        "query": row.get("Benchmark Query", "").strip(),
                        "gold": row.get("Gold Answer", "").strip()
                    })
        except Exception:
            pass
    return queries

qa_pairs = load_qa_pairs(CSV_PATH)

# ---------------------------------------------------------------------------
# Sidebar Settings
# ---------------------------------------------------------------------------
st.sidebar.title("💬 RAG Chat Settings")
st.sidebar.markdown("---")

# Chunking Strategy selector
STRATEGY_MAP = {
    "Fixed Size": "fixed_size",
    "By Sentences": "by_sentences",
    "Recursive": "recursive",
    "Article Based": "article_based",
    "Late Chunker": "late_chunker",
    "Proposition Chunker": "proposition_chunker"
}
strategy_label = st.sidebar.selectbox("Choose Active Chunking Namespace", list(STRATEGY_MAP.keys()), index=3)
strategy_key = STRATEGY_MAP[strategy_label]

# Metadata pre-filtering selector
law_filter = st.sidebar.selectbox("Apply Law Filter (Metadata)", ["No Filter", "BHXH", "Hon Nhan", "Lao Dong"])

st.sidebar.markdown("---")
st.sidebar.caption("This chatbot uses the custom Pinecone vector database. Changing the active strategy will instantly swap namespaces in the database.")

# ---------------------------------------------------------------------------
# Main Panel
# ---------------------------------------------------------------------------
st.title("💬 RAG Q&A Pipeline Monitor")
st.markdown("Ask arbitrary questions or pick one from the `laws_qa_dataset` benchmark to see exactly how retrieval works under the hood.")

# Benchmark Queries dropdown selector
selected_q_idx = st.selectbox(
    "💡 Quick-select a benchmark question:",
    ["-- Select Question --"] + [f"#{q['id']}: {q['query'][:70]}..." for q in qa_pairs]
)

# ---------------------------------------------------------------------------
# Chat Engine & Pipeline Execution
# ---------------------------------------------------------------------------
query = ""
gold_ref = ""

if selected_q_idx != "-- Select Question --":
    # Get index
    match = re.match(r"#(\d+):", selected_q_idx)
    if match:
        q_id = int(match.group(1))
        for q in qa_pairs:
            if q["id"] == q_id:
                query = q["query"]
                gold_ref = q["gold"]
                break

# Streamlit Chat Input
chat_input = st.chat_input("Ask about social insurance, marriage, or labor law...")
if chat_input:
    query = chat_input
    gold_ref = ""  # Custom query has no gold answer reference

if query:
    st.markdown(f"<div class='chat-bubble-user'>🧑 <b>You:</b> {query}</div>", unsafe_allow_html=True)
    
    with st.spinner("🔍 Running Retrieval and LLM pipeline..."):
        try:
            # 1. Embed query
            if strategy_key == "late_chunker":
                from advance_chunking.late_chunking import LateChunkingEmbedder
                late_embedder = LateChunkingEmbedder()
                query_chunks = [{"start_char": 0, "end_char": len(query), "text": query}]
                query_vector = late_embedder.embed_late_chunking(query, query_chunks, task="retrieval.query")[0]
                active_index = "vin-laws-index-1024"
            else:
                query_vector = embedder(query)
                active_index = INDEX_NAME
            
            # 2. Build metadata filter dictionary
            filter_dict = None
            if law_filter != "No Filter":
                filter_dict = {"law_type": {"$eq": law_filter}}
            
            # 3. Retrieve chunks from Pinecone
            retrieved = pm.query_rag(
                index_name=active_index,
                query_vector=query_vector,
                top_k=3,
                namespace=strategy_key,
                filter_dict=filter_dict
            )
            
            # 4. Form context and prompt
            context_texts = [r["text"] for r in retrieved]
            context_block = "\n\n".join(context_texts) if context_texts else "Không tìm thấy ngữ cảnh phù hợp."
            
            prompt = (
                "Answer the question based on the context below.\n\n"
                f"Context:\n{context_block}\n\n"
                f"Question: {query}\n\n"
                "Answer:"
            )
            
            # --- DISPLAY INTERMEDIATE RAG MONITORING ---
            
            # Expander 1: Retrieved Chunks
            with st.expander("🔍 Pipeline Step 1: Retrieved Chunks", expanded=True):
                if not retrieved:
                    st.warning("No matching chunks retrieved from vector store namespace.")
                else:
                    for i, hit in enumerate(retrieved):
                        score = hit["score"]
                        meta = hit["metadata"]
                        st.markdown(f"**Chunk {i+1}** (Doc: `{meta.get('doc_id')}`, Index: `{meta.get('chunk_index')}`, Cosine Score: `{score:.3f}`):")
                        st.code(hit["text"], language="markdown")
            
            # Expander 2: Input Prompt
            with st.expander("📝 Pipeline Step 2: Formatted Prompt Sent to LLM", expanded=True):
                st.code(prompt, language="text")
                
            # 5. Call LLM (Groq API)
            groq_key = os.getenv("GROQ_API_KEY", "")
            if not groq_key:
                st.error("GROQ_API_KEY not found in .env. Cannot call LLM.")
            else:
                client = Groq(api_key=groq_key)
                resp = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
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
                answer = resp.choices[0].message.content.strip()
                
                # Render response
                st.markdown(f"""
                <div class="chat-bubble-assistant">
                    🤖 <b>RAG Agent Response:</b><br><br>
                    {answer}
                </div>
                """, unsafe_allow_html=True)
                
                # If benchmark question, display gold answer for comparison
                if gold_ref:
                    st.markdown("### 🎯 Ground Truth Comparison")
                    st.info(f"**Gold Answer Reference:**\n{gold_ref}")
                    
        except Exception as e:
            st.error(f"Error running pipeline: {e}")
