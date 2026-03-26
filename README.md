# MHRA Clinical Trials Guidance Search (RAG)

An AI-powered search tool for UK Medicines and Healthcare products Regulatory Agency (MHRA) clinical trials guidance.

## Features
- **Natural Language Search:** Find answers across all MHRA guidance documents.
- **Regulatory Comparison:** Specifically distinguishes between guidance before and after the 28 April 2026 regulatory changes.
- **Model Comparison:** Compare side-by-side answers from multiple free LLMs via OpenRouter (NVIDIA Nemotron 120B and Step-3.5 Flash).
- **History Tracking:** All searches and results are saved locally to a SQLite database.
- **Fully Accessible:** Built with WCAG 2.2 AA accessibility standards in mind.

## Core Stack
- **Python 3.11**
- **Streamlit** (UI)
- **ChromaDB** (Local Vector Store)
- **Sentence-Transformers** (Local Embeddings)
- **OpenRouter** (LLM API)

## Getting Started

### 1. Prerequisites
- Docker and Docker Compose installed.
- An OpenRouter API Key.

### 2. Setup
Clone the repository and set your OpenRouter API key in a `.env` file (or directly in `docker-compose.yml` for local testing):

```bash
OPENROUTER_API_KEY=your_key_here
```

### 3. Run
Launch the full pipeline (Extraction -> Ingestion -> Web App):

```bash
docker compose up --build
```

The app will be available at [http://localhost:8501](http://localhost:8501).

## Data Source
Content is fetched directly from the [GOV.UK Medicines: clinical trials hub](https://www.gov.uk/government/collections/medicines-clinical-trials) via the Content API.
