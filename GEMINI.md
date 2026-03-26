# MHRA Clinical Trials Guidance Search (RAG)

A specialized Retrieval-Augmented Generation (RAG) tool for searching and comparing UK Medicines and Healthcare products Regulatory Agency (MHRA) clinical trials guidance, specifically focusing on the regulatory transition on 28 April 2026.

## Project Overview
This project automates the extraction of guidance from the GOV.UK Content API, processes the text into semantic chunks, and provides a natural language search interface. It allows users to compare answers from multiple LLMs (via OpenRouter) and specifically filters between guidance applicable before and after the April 2026 regulatory changes.

### Core Stack
- **Language:** Python 3.11
- **UI:** Streamlit
- **Vector Database:** ChromaDB (Local)
- **Embeddings:** `all-MiniLM-L6-v2` (Sentence-Transformers)
- **LLM Orchestration:** OpenRouter (OpenAI-compatible API)
- **Data Persistence:** SQLite (Search History)
- **Containerization:** Docker & Docker Compose

## Architecture & Workflow
1.  **Extraction (`extract_guidance.py`):** Fetches the [Medicines: clinical trials hub](https://www.gov.uk/government/collections/medicines-clinical-trials) collection. Maps documents to "before" or "after" April 2026 periods and saves them as `processed_data.json`.
2.  **Ingestion (`ingest_data.py`):** Reads the JSON, generates embeddings locally, and populates the `chroma_db` directory.
3.  **Search App (`search_app.py`):**
    *   Performs semantic search against ChromaDB.
    *   Calls multiple LLMs in parallel (e.g., NVIDIA Nemotron, Step-3.5 Flash) via OpenRouter.
    *   Displays side-by-side comparisons and source references.
    *   Logs all queries and results to `search_history.db`.

## Building and Running

### Prerequisites
- Docker and Docker Compose installed.
- An OpenRouter API Key.

### Key Commands
- **Run Full Pipeline (Extract, Ingest, App):**
  ```bash
  docker compose up --build
  ```
- **Update Guidance Data only:**
  ```bash
  docker compose run --rm extractor
  docker compose run --rm ingest
  ```
- **Run UI only (if data is already ingested):**
  ```bash
  docker compose up app
  ```

### Environment Variables
- `OPENROUTER_API_KEY`: Required in `docker-compose.yml` for the `app` service to function.

## Development Conventions
- **Data Period Tagging:** All chunks MUST be tagged with `period: "before-april-2026"` or `period: "after-april-2026"` in the metadata.
- **Accessibility:** UI components in `search_app.py` follow WCAG 2.2 AA standards (semantic landmarks, aria-live regions, high-contrast focus styles).
- **Asynchronous Calls:** Use `asyncio` for parallel LLM requests to minimize latency.
- **Local Embeddings:** Always use the `all-MiniLM-L6-v2` model for consistent local vector generation without requiring a GPU.
