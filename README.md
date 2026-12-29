# Regulation GraphRAG

Question answering over Korean regulations, combining a Neo4j knowledge graph with FAISS vector search. Answers are generated locally with EXAONE 4.0 32B on vLLM.

## How it works

1. The regulation text is split into articles.
2. Articles are embedded with BGE-M3 and indexed in FAISS.
3. Articles and their relations are stored as a graph in Neo4j.
4. A LangGraph workflow retrieves from both and passes the results to EXAONE, which writes a structured answer.

## Requirements

- Two NVIDIA GPUs, about 7 GB for embeddings and 20 GB for the LLM
- CUDA 12.1 or later, Python 3.10 or later, Docker Compose v2

## Run

```sh
git clone https://github.com/offbyfox/regulation-graphrag.git
cd regulation-graphrag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
docker compose -f docker/docker-compose.yml up -d neo4j
python scripts/initialize_system.py
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8001
```

Open <http://localhost:8001>.

## Use your own document

`data/raw/sample_regulations.txt` is a short, made-up example. Replace its contents, clear `data/processed/`, `data/embeddings/` and `data/indexes/`, reset Neo4j, and run `scripts/initialize_system.py` again. The parser expects the Korean article format (`제1조`, `제2조의2`). `data/test_queries_100.json` was written for a longer document, so many of its questions have no answer in the sample.

## Layout

| Path | Contents |
|---|---|
| `src/data_processing/` | Article parsing and metadata |
| `src/knowledge_graph/` | Neo4j graph building and queries |
| `src/retrieval/` | FAISS, Neo4j and hybrid retrieval |
| `src/generation/` | Prompts and EXAONE generation |
| `src/workflow/` | LangGraph workflow |
| `src/api/` | FastAPI server and web page |
