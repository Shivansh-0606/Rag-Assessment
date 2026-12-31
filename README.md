# Mini RAG

Paste text, ask questions, get answers with inline citations.

Live URL: https://rag-assessment-yot1.onrender.com

Resume: https://drive.google.com/file/d/1u8puG41j6Wt56hvgPrhcFGE8ZoILmYW-/view?usp=drive_link

## Architecture
```mermaid
flowchart LR
  UI --> API[FastAPI]
  API -->|chunk + embed| J[Jina embeddings] --> Q[(Qdrant Cloud)]
  API -->|top 20| Q --> M[MMR: 10] --> R[Jina rerank: 4] --> L[Groq LLM] --> UI
```

## Quick start
    pip install -r requirements.txt
    cp .env.example .env   # fill in keys
    uvicorn app:app --reload
    python eval/run.py

Deploy (Render web service): build `pip install -r requirements.txt`, start `uvicorn app:app --host 0.0.0.0 --port $PORT`, add the four env vars.

## Configuration
- Chunking: 1000 tokens (cl100k), 120 overlap (12%); each chunk is labelled with its nearest heading.
- Metadata: source, title, section, position.
- Index: collection `mini_rag`, 1024 dimensions, cosine, keyword index on `source`.
- Upsert: one source per browser tab; re-saving deletes that source's points, then upserts with deterministic IDs.
- Retrieval: top 20, MMR (lambda 0.7) to 10, rerank to 4, minimum score 0.05.
- Providers: jina-embeddings-v3, jina-reranker-v2-base-multilingual, openai/gpt-oss-120b on Groq, Qdrant Cloud.

## Evaluation
5 gold Q/A pairs in `eval/run.py` (4 answerable, 1 unanswerable).
Result: 5/5 passed (4 correct answers with citations, 1 correct refusal). Small single-document set with substring matching, so it is a smoke test, not a precision/recall measure.

## Remarks
- Token counts use cl100k, which only approximates the providers' tokenizers. Costs are rough list prices.
- No auth or rate limiting; stored data is not expired.
- Free hosting may cold-start.
- Free Render instance sleeps when idle; the first load can take about a minute.
- Next: PDF upload, hybrid search, larger eval set, data expiry.
- Initial code generated with Claude (AI assistant), README edits with Antigravity; I set it up, debugged and tested it.
