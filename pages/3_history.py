import os
import json
import streamlit as st
import pandas as pd

# Ensure project root in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Styling & Aesthetics
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG History & Benchmarks",
    page_icon="📊",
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
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #818cf8;
        line-height: 1.2;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Historical Benchmarks & Analysis")
st.markdown("Compare chunking strategies and check retrieval accuracy from previous benchmark runs.")

# ---------------------------------------------------------------------------
# Section 1: Chunking Strategy Statistics (log.json)
# ---------------------------------------------------------------------------
st.header("🧱 Chunking Strategies Performance")
log_path = os.path.join(BASE_DIR, "log.json")

if not os.path.exists(log_path):
    st.info("No chunking strategy benchmark results found in `log.json`. Run the comparison script `tests/run_law_comparison.py` to generate stats.")
else:
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            log_data = json.load(f)
            
        # Format into a clean table
        rows = []
        for strat, metrics in log_data.items():
            rows.append({
                "Strategy": strat.replace("_", " ").title(),
                "Total Chunks": metrics["total_chunks"],
                "Avg Length (chars)": metrics["avg_length"],
                "Min Length (chars)": metrics["min_length"],
                "Max Length (chars)": metrics["max_length"]
            })
            
        df_log = pd.DataFrame(rows)
        
        # Display as a premium table
        st.markdown("<div class='glass-container'>", unsafe_allow_html=True)
        st.dataframe(df_log, hide_index=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Error loading log.json: {e}")

# ---------------------------------------------------------------------------
# Section 2: RAG Q&A Accuracy Metrics (eval_results.json)
# ---------------------------------------------------------------------------
st.header("🎯 RAG Pipeline Retrieval & Quality Benchmarks")
eval_path = os.path.join(BASE_DIR, "eval_results.json")

if not os.path.exists(eval_path):
    st.info("No evaluation benchmark results found in `eval_results.json`. Run the evaluation script `tests/run_rag_eval.py` to generate metrics.")
else:
    try:
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        # Display top-level overview metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="glass-container" style="text-align: center;">
                <div class="metric-value">{eval_data.get('queries_run', 0)}</div>
                <div class="metric-label">Queries Run</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="glass-container" style="text-align: center;">
                <div class="metric-value">{eval_data.get('avg_retrieval_cosine', 0.0):.3f}</div>
                <div class="metric-label">Avg Retrieval Cosine</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="glass-container" style="text-align: center;">
                <div class="metric-value">{eval_data.get('avg_keyword_overlap', 0.0):.3f}</div>
                <div class="metric-label">Avg Keyword Overlap</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="glass-container" style="text-align: center;">
                <div class="metric-value">{eval_data.get('avg_semantic_similarity', 0.0):.3f}</div>
                <div class="metric-label">Avg Semantic Sim</div>
            </div>
            """, unsafe_allow_html=True)

        # Parse query details
        results = eval_data.get("results", [])
        q_rows = []
        for r in results:
            q_rows.append({
                "ID": r["id"],
                "Law Domain": r["law_type"],
                "Query": r["query"],
                "Cos Score": r.get("retrieval_score", 0.0),
                "Overlap": r.get("keyword_overlap", 0.0),
                "Semantic": r.get("semantic_similarity", 0.0)
            })
            
        df_q = pd.DataFrame(q_rows)
        
        st.subheader("Query-by-Query Detailed Benchmarks")
        st.dataframe(
            df_q,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Cos Score": st.column_config.NumberColumn(format="%.3f"),
                "Overlap": st.column_config.NumberColumn(format="%.3f"),
                "Semantic": st.column_config.NumberColumn(format="%.3f"),
            }
        )

        # Inspect responses one by one
        st.subheader("🔍 Compare Generated Responses vs. Gold Standards")
        selected_q_id = st.selectbox(
            "Select Query to Compare Responses:",
            [f"Query #{r['id']}: {r['query'][:60]}..." for r in results]
        )
        
        # Get query ID
        q_id = int(selected_q_id.split(":")[0].replace("Query #", ""))
        for r in results:
            if r["id"] == q_id:
                st.markdown(f"**Query:** {r['query']}")
                col_left, col_right = st.columns(2)
                with col_left:
                    st.markdown("""<div class="highlight-label">🤖 RAG Generated Answer</div>""", unsafe_allow_html=True)
                    st.markdown(f"""<div class="glass-container"><p style="font-size:0.95rem; line-height:1.6;">{r.get('rag_answer', 'N/A')}</p></div>""", unsafe_allow_html=True)
                with col_right:
                    st.markdown("""<div class="highlight-label">🎯 Gold Standard Reference</div>""", unsafe_allow_html=True)
                    st.markdown(f"""<div class="glass-container"><p style="font-size:0.95rem; line-height:1.6;">{r.get('gold_answer', 'N/A')}</p></div>""", unsafe_allow_html=True)
                break
                
    except Exception as e:
        st.error(f"Error loading eval_results.json: {e}")
