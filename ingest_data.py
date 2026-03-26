import chromadb
import json
import os
from chromadb.utils import embedding_functions

# Use a lightweight, local model (runs fast on any CPU)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

def ingest():
    if not os.path.exists("processed_data.json"):
        print("Error: processed_data.json not found. Run extract_guidance.py first.")
        return

    print("Initializing ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Create or get collection
    collection = client.get_or_create_collection(
        name="mhra_guidance",
        embedding_function=embedding_func
    )

    with open("processed_data.json", "r") as f:
        chunks = json.load(f)

    print(f"Ingesting {len(chunks)} chunks...")
    
    ids = [f"id_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # Batching to avoid memory issues on smaller machines
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        print(f"  Processing {i} to {end}...")
        collection.add(
            ids=ids[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end]
        )

    print("Successfully ingested into ChromaDB.")

if __name__ == "__main__":
    ingest()
