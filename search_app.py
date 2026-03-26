import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import os
import asyncio
import sqlite3
from datetime import datetime

# --- DATABASE SETUP ---
DB_PATH = "search_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Keeping 'ans_qwen' as the column name to maintain DB compatibility, but using it for Step-3.5
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  query TEXT,
                  period TEXT,
                  ans_nemotron TEXT,
                  ans_qwen TEXT,
                  timestamp DATETIME)''')
    conn.commit()
    conn.close()

def save_to_db(query, period, ans1, ans2):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO history (query, period, ans_nemotron, ans_qwen, timestamp) VALUES (?, ?, ?, ?, ?)",
              (query, period, ans1, ans2, datetime.now()))
    conn.commit()
    conn.close()

def get_history_from_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT query, period, ans_nemotron, ans_qwen, timestamp FROM history ORDER BY timestamp DESC LIMIT 20")
    rows = c.fetchall()
    conn.close()
    return rows

# --- ACCESSIBILITY HELPER ---
def set_accessibility_styling():
    st.markdown("""
        <style>
            *:focus-visible {
                outline: 3px solid #005ea5 !important;
                outline-offset: 2px !important;
            }
        </style>
    """, unsafe_allow_html=True)

# --- INITIALIZATION ---
st.set_page_config(page_title="MHRA Model Comparison", layout="wide")
set_accessibility_styling()
init_db()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_collection(name="mhra_guidance", embedding_function=embedding_func)

async def call_model(model_id, query, context):
    if not OPENROUTER_API_KEY:
        return f"Error: No API Key for {model_id}"

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "MHRA Search App"
        }
    )

    system_prompt = (
        "You are an expert on UK clinical trials regulations. "
        "Use the provided context to answer the user's question. "
        "Always cite the source titles and URLs. If unsure, say so."
    )
    full_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, lambda: client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_prompt},
            ],
        ))
        return response.choices[0].message.content
    except Exception as e:
        return f"Error with {model_id}: {e}"

async def get_comparisons(query, context):
    models = [
        "nvidia/nemotron-3-super-120b-a12b:free",
        "stepfun/step-3.5-flash:free" 
    ]
    tasks = [call_model(m, query, context) for m in models]
    return await asyncio.gather(*tasks)

# --- UI COMPONENTS ---
st.markdown("<header><h1>MHRA Guidance: Model Comparison</h1></header>", unsafe_allow_html=True)

# Sidebar with persistent database history
with st.sidebar:
    st.header("Search History")
    db_history = get_history_from_db()
    if not db_history:
        st.write("No previous searches yet.")
    else:
        for idx, row in enumerate(db_history):
            h_query, h_period, h_ans1, h_ans2, h_ts = row
            if st.button(f"{idx+1}. {h_query[:30]}...", key=f"hist_{idx}"):
                st.session_state.selected_history = row

if "selected_history" in st.session_state:
    h_query, h_period, h_ans1, h_ans2, h_ts = st.session_state.selected_history
    st.info(f"Viewing history from {h_ts}")
    st.markdown(f"### Query: {h_query}")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("NVIDIA Nemotron (History)")
        st.markdown(f"<div style='background:#f0f2f6; padding:15px; border-radius:10px;'>{h_ans1}</div>", unsafe_allow_html=True)
    with col2:
        st.subheader("Step-3.5 Flash (History)")
        st.markdown(f"<div style='background:#e1f5fe; padding:15px; border-radius:10px;'>{h_ans2}</div>", unsafe_allow_html=True)
    if st.button("Clear selection"):
        del st.session_state.selected_history
        st.rerun()

st.markdown("<main>", unsafe_allow_html=True)

query = st.text_input("Ask a regulatory question", placeholder="e.g. labelling requirements for 2026", key="main_search")

period_filter = st.radio(
    "Regulation Period",
    options=["Both", "Before 28 April 2026", "From 28 April 2026"],
    index=0, horizontal=True
)

if query:
    collection = get_chroma_collection()
    where_clause = None
    if period_filter == "Before 28 April 2026":
        where_clause = {"period": "before-april-2026"}
    elif period_filter == "From 28 April 2026":
        where_clause = {"period": "after-april-2026"}

    results = collection.query(query_texts=[query], n_results=5, where=where_clause)
    
    context_chunks = [f"Source: {m['title']} ({m['source_url']})\n{d}" 
                      for d, m in zip(results['documents'][0], results['metadatas'][0])]
    context_str = "\n\n---\n\n".join(context_chunks)

    st.markdown("## Live Model Comparison")
    col1, col2 = st.columns(2)

    with st.spinner("Fetching answers from both models..."):
        ans_nemotron, ans_step = asyncio.run(get_comparisons(query, context_str))
    
    # Save to SQLite
    save_to_db(query, period_filter, ans_nemotron, ans_step)

    with col1:
        st.subheader("NVIDIA Nemotron 120B")
        st.markdown(f"<div aria-live='polite' style='background:#f0f2f6; padding:15px; border-radius:10px;'>{ans_nemotron}</div>", unsafe_allow_html=True)

    with col2:
        st.subheader("Step-3.5 Flash")
        st.markdown(f"<div aria-live='polite' style='background:#e1f5fe; padding:15px; border-radius:10px;'>{ans_step}</div>", unsafe_allow_html=True)

    st.markdown("## References used")
    for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        with st.expander(f"Ref {i+1}: {meta['title']}"):
            st.write(doc)
            st.markdown(f"[Source]({meta['source_url']})")

st.markdown("</main>", unsafe_allow_html=True)
