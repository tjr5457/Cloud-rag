# Industry-Style Agentic RAG (Full-Stack)

Production-ready full-stack application converted from [Agentic_RAG.ipynb](Agentic_RAG.ipynb), featuring a modular **FastAPI + LangGraph** backend and a **React + TypeScript + Vite** frontend with real-time node execution tracing and knowledge base ingestion.

## Project Structure

```text
rag/
├── .env                          # Local API keys (GROQ, TAVILY, PINECONE)
├── .env.example                  # Environment variable template
├── .gitignore
├── docker-compose.yml            # Multi-container orchestration
├── Agentic_RAG.ipynb             # Original reference notebook
│
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py               # FastAPI app factory, lifespan, CORS, error handlers
│   │   ├── core/
│   │   │   ├── config.py         # Pydantic settings loaded from root .env
│   │   │   ├── logging.py        # Structured logging configuration
│   │   │   └── exceptions.py     # Domain exceptions & HTTP error mappers
│   │   ├── schemas/
│   │   │   ├── chat.py           # Request/response/trace/citation/SSE schemas
│   │   │   ├── ingest.py         # URL/text ingestion & KB stats schemas
│   │   │   └── health.py         # Health & graph topology schemas
│   │   ├── services/
│   │   │   ├── llm.py            # Groq LLM factory
│   │   │   ├── embeddings.py     # HuggingFace sentence-transformers embeddings
│   │   │   ├── vectorstore.py    # Pinecone index management & retrieval
│   │   │   ├── web_search.py     # Tavily search client & result formatting
│   │   │   └── ingestion.py      # Document loading, chunking & Pinecone upsert
│   │   ├── agent/
│   │   │   ├── state.py          # AgentState & structured Pydantic grader outputs
│   │   │   ├── prompts.py        # Centralized prompt templates
│   │   │   ├── nodes.py          # LangGraph nodes & conditional edge routers
│   │   │   └── graph.py          # Compiled StateGraph + sync/stream runners
│   │   └── api/
│   │       ├── deps.py           # FastAPI dependency injection
│   │       └── v1/
│   │           ├── router.py     # API v1 router
│   │           ├── health.py     # GET /api/v1/health, GET /api/v1/graph
│   │           ├── chat.py       # POST /api/v1/chat, POST /api/v1/chat/stream
│   │           └── ingest.py     # POST /api/v1/ingest/url, /ingest/text, GET /kb/stats
│   └── tests/
│       ├── conftest.py
│       ├── test_graph.py         # Unit tests for all LangGraph routes & retries
│       └── test_api.py           # FastAPI endpoint & SSE streaming tests
│
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        ├── types/rag.ts          # TypeScript interfaces aligned with backend schemas
        ├── api/client.ts         # Typed HTTP + SSE streaming API client
        ├── hooks/useAgentChat.ts # Chat & live graph trace state hook
        └── components/
            ├── Header.tsx
            ├── ChatPanel.tsx
            ├── ExecutionTrace.tsx
            ├── KnowledgeBasePanel.tsx
            └── SamplePrompts.tsx
```

## LangGraph Agentic Workflow

1. **Route Question (`route_question`)**: Classifies whether the query needs the private KB (`kb`) or can be answered directly (`direct`).
2. **Retrieve Private KB (`retrieve_kb`)**: Queries Pinecone (`all-MiniLM-L6-v2`, 384 dims) for top-k chunks.
3. **Grade KB Evidence (`grade_kb_evidence`)**: Grades retrieved context as `good` or `weak`.
4. **Web Search Fallback (`search_web`)**: Invokes Tavily only when private KB evidence is `weak`.
5. **Grade Web Evidence (`grade_web_evidence`)**: Grades web evidence; if `weak` and `retry_count < MAX_RETRIES`, routes to `rewrite_query` and retries from `retrieve_kb`; otherwise returns `answer_insufficient`.
6. **Grounded Generation**: Generates from `private_kb`, `web_search`, `direct`, or `insufficient_evidence` with source tracking and citations.

## Running Locally

### 1. Backend

```powershell
cd backend
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Running Tests

```powershell
cd backend
pytest -v
```
