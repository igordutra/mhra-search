import httpx
import asyncio
import json
import html2text
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import List, Optional
import os

COLLECTION_API_URL = "https://www.gov.uk/api/content/government/collections/medicines-clinical-trials"
BASE_URL = "https://www.gov.uk"

h2t = html2text.HTML2Text()
h2t.ignore_links = False
h2t.ignore_images = True
h2t.body_width = 0 # No wrapping

class Chunk(BaseModel):
    text: str
    metadata: dict

async def fetch_json(url: str, client: httpx.AsyncClient):
    print(f"Fetching: {url}")
    response = await client.get(url, follow_redirects=True)
    response.raise_for_status()
    return response.json()

def extract_body_text(doc_json: dict) -> str:
    details = doc_json.get("details", {})
    body_html = ""
    
    # Check for standard body
    if "body" in details:
        body_html = details["body"]
    # Check for multipart guides
    elif "parts" in details:
        parts = details["parts"]
        body_html = "\n\n".join([f"## {p['title']}\n{p['body']}" for p in parts])
    
    if not body_html:
        # Fallback for publications which might have documents but no body
        body_html = doc_json.get("description", "")
        
    return h2t.handle(body_html)

async def process_document(doc_meta: dict, period: str, client: httpx.AsyncClient, splitter: RecursiveCharacterTextSplitter) -> List[Chunk]:
    api_path = doc_meta.get("api_path")
    if not api_path:
        return []
    
    full_url = f"{BASE_URL}{api_path}"
    try:
        doc_json = await fetch_json(full_url, client)
        content_md = extract_body_text(doc_json)
        
        chunks = splitter.split_text(content_md)
        
        processed_chunks = []
        for chunk_text in chunks:
            metadata = {
                "title": doc_json.get("title"),
                "source_url": f"{BASE_URL}{doc_json.get('base_path')}",
                "period": period,
                "last_updated": doc_json.get("public_updated_at"),
                "document_type": doc_json.get("document_type")
            }
            processed_chunks.append(Chunk(text=chunk_text, metadata=metadata))
            
        return processed_chunks
    except Exception as e:
        print(f"Error processing {api_path}: {e}")
        return []

async def main():
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. Fetch collection
        collection_json = await fetch_json(COLLECTION_API_URL, client)
        
        groups = collection_json.get("details", {}).get("collection_groups", [])
        documents_map = {doc["content_id"]: doc for doc in collection_json.get("links", {}).get("documents", [])}
        
        all_processed_chunks = []
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        
        for group in groups:
            title = group.get("title", "").lower()
            period = "unknown"
            if "before" in title:
                period = "before-april-2026"
            elif "from" in title or "after" in title:
                period = "after-april-2026"
            else:
                # Skip groups like "News" or "Payments" for primary search, or label as generic
                period = "general"
            
            print(f"Processing group: {group.get('title')} as period: {period}")
            
            doc_ids = group.get("documents", [])
            tasks = []
            for doc_id in doc_ids:
                doc_meta = documents_map.get(doc_id)
                if doc_meta:
                    tasks.append(process_document(doc_meta, period, client, splitter))
            
            results = await asyncio.gather(*tasks)
            for chunk_list in results:
                all_processed_chunks.extend(chunk_list)
        
        # Save output
        output_file = "processed_data.json"
        with open(output_file, "w") as f:
            json.dump([c.model_dump() for c in all_processed_chunks], f, indent=2)
            
        print(f"Successfully processed {len(all_processed_chunks)} chunks.")
        print(f"Saved to {output_file}")

if __name__ == "__main__":
    asyncio.run(main())
