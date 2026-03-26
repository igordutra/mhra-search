import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import os
import asyncio
import sqlite3
import json
from datetime import datetime

# --- DATABASE SETUP ---
DB_PATH = "search_history.db"
CHROMA_PATH = "./chroma_db"
DATA_PATH = "processed_data.json"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  query TEXT,
                  period TEXT,
                  ans_nemotron TEXT,
                  ans_qwen TEXT,
                  timestamp DATETIME)''')
    conn.commit()
    conn.close()

def ensure_data_ingested(embedding_func):
    if not os.path.exists(CHROMA_PATH) and os.path.exists(DATA_PATH):
        with st.spinner("Initializing search index for the first time..."):
            client = chromadb.PersistentClient(path=CHROMA_PATH)
            collection = client.get_or_create_collection(
                name="mhra_guidance",
                embedding_function=embedding_func
            )
            with open(DATA_PATH, "r") as f:
                chunks = json.load(f)
            
            ids = [f"id_{i}" for i in range(len(chunks))]
            documents = [c["text"] for c in chunks]
            metadatas = [c["metadata"] for c in chunks]
            
            for i in range(0, len(ids), 100):
                end = min(i + 100, len(ids))
                collection.add(ids=ids[i:end], documents=documents[i:end], metadatas=metadatas[i:end])

def save_to_db(query, period, ans1, ans2):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO history (query, period, ans_nemotron, ans_qwen, timestamp) VALUES (?, ?, ?, ?, ?)",
              (query, period, ans1, ans2, datetime.now()))
    conn.commit()
    conn.close()

def get_history_from_db():
    if not os.path.exists(DB_PATH): return []
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT query, period, ans_nemotron, ans_qwen, timestamp FROM history ORDER BY timestamp DESC LIMIT 20")
    rows = c.fetchall()
    conn.close()
    return rows

# --- INITIALIZATION ---
st.set_page_config(page_title="MHRA Model Comparison", layout="wide")
init_db()

try:
    OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", os.getenv("OPENROUTER_API_KEY", ""))
except (FileNotFoundError, KeyError, Exception):
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
ensure_data_ingested(embedding_func)

@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name="mhra_guidance", embedding_function=embedding_func)

async def call_model(model_id, query, context):
    if not OPENROUTER_API_KEY:
        return "Error: OPENROUTER_API_KEY not set in Secrets."
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={"HTTP-Referer": "http://localhost:8501", "X-Title": "MHRA Search App"}
    )
    # Stronger prompt for including clickable links
    system_prompt = (
        "You are an expert on UK clinical trials regulations. "
        "Use the provided context to answer the user's question. "
        "CRITICAL: For every piece of information you provide, you must cite your source using its Title and provide a clickable Markdown link (e.g., [Title](URL)) directly in your answer. "
        "If the context doesn't contain the answer, say so clearly."
    )
    full_prompt = f"Context:\n{context}\n\nQuestion: {query}"
    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, lambda: client.chat.completions.create(
            model=model_id, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": full_prompt}]
        ))
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

async def get_comparisons(query, context):
    models = ["nvidia/nemotron-3-super-120b-a12b:free", "stepfun/step-3.5-flash:free"]
    tasks = [call_model(m, query, context) for m in models]
    return await asyncio.gather(*tasks)

# --- UI ---
st.title("MHRA Guidance: Model Comparison")

with st.sidebar:
    st.header("Search History")
    db_history = get_history_from_db()
    for idx, row in enumerate(db_history):
        if st.button(f"{idx+1}. {row[0][:30]}...", key=f"hist_{idx}"):
            st.session_state.selected_history = row

if "selected_history" in st.session_state:
    h_query, h_period, h_ans1, h_ans2, h_ts = st.session_state.selected_history
    st.info(f"Viewing history from {h_ts}")
    tab_h1, tab_h2 = st.tabs(["NVIDIA Nemotron", "Step-3.5 Flash"])
    with tab_h1: st.markdown(h_ans1)
    with tab_h2: st.markdown(h_ans2)
    if st.button("Clear selection"):
        del st.session_state.selected_history
        st.rerun()

query = st.text_input("Ask a regulatory question", key="main_search")
period_filter = st.radio("Regulation Period", options=["Both", "Before 28 April 2026", "From 28 April 2026"], index=0, horizontal=True)

if query:
    collection = get_chroma_collection()
    where = None
    if period_filter == "Before 28 April 2026": where = {"period": "before-april-2026"}
    elif period_filter == "From 28 April 2026": where = {"period": "after-april-2026"}

    results = collection.query(query_texts=[query], n_results=5, where=where)
    # Include both title and source_url in context for the model to use
    context = "\n\n".join([f"Source Title: {m['title']}\nSource URL: {m['source_url']}\nContent: {d}" for d, m in zip(results['documents'][0], results['metadatas'][0])])

    with st.spinner("Generating and comparing answers..."):
        ans1, ans2 = asyncio.run(get_comparisons(query, context))
    save_to_db(query, period_filter, ans1, ans2)
    
    tab1, tab2 = st.tabs(["NVIDIA Nemotron 120B", "Step-3.5 Flash"])
    with tab1: st.markdown(ans1)
    with tab2: st.markdown(ans2)

    st.markdown("---")
    st.subheader("Reference Details")
    for d, m in zip(results['documents'][0], results['metadatas'][0]):
        with st.expander(m['title']):
            st.write(d)
            st.link_button("View on GOV.UK", m['source_url'])
