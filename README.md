# ResearchMind AI — consolidated Agentic RAG

A clean integrated replacement for the original RagProject1. The original `data/attention.pdf` and both website URLs are included; no old credentials, virtual environment, cache or bytecode are bundled.

## Windows quick start

1. Extract the ZIP to a **new folder** (do not overwrite your old project).
2. Open `ResearchMind_AI` in VS Code. Double-click `run.bat`, or run these PowerShell commands from that folder:

```powershell
Copy-Item .env.example .env
notepad .env
```

Paste your Groq API key after `GROQ_API_KEY=`, save and close Notepad. Do not share `.env`. Use a fresh key if your old key was shared in an archive.

```powershell
uv run streamlit run streamlit_app.py
```

Open http://localhost:8501. `uv` resolves dependencies and creates a new environment on the first run. Internet access is required for dependency installation, initial Hugging Face model downloads, configured websites and Groq. Python 3.13 is selected; Python 3.11/3.12 also supported by the project constraints. If a dependency is unavailable on 3.13, use `uv run --python 3.12 streamlit run streamlit_app.py`.

The default Groq model is `openai/gpt-oss-120b`. No OpenAI API key or paid embedding API is required. Groq quotas/model access may vary. If a configured website is unavailable, the bundled PDF is still loaded. `RAG_LOAD_WEB=false` in `.env` disables base website fetching. `RAG_ENABLE_RERANK=false` disables the optional cross-encoder if needed. Initial model downloads can be substantial. The app binds to loopback by default.

## Test in the chat

1. `How many attention heads are used in the Transformer base model according to the research paper?` (expected: 8, cited)
2. `Explain multi-head attention from the research paper.`
3. `What are its advantages?` (standalone query should identify multi-head attention)
4. `According to the paper, what is the population of Mars in 2050?` (expected: insufficient evidence)
5. Add a small TXT file with a unique fact, index it, and ask about it. Remove it and confirm it is absent from the corpus.
6. Enable external reference search explicitly and try a Wikipedia or arXiv question. Optional: enable visual processing before adding a scanned PDF or image; the configured vision model must be accessible to your account.
7. Start a new conversation; old history must not enter its model context.

Run again after stopping the app: unchanged base corpus should reload the persistent FAISS index without recomputing document embeddings. Web changes can trigger a rebuild that reuses cached embeddings. A query embedding, BM25 reconstruction and model loading may still be necessary.

## Tests and evaluation

```powershell
uv run python -m unittest discover -s tests -v
uv run python evaluation.py
```

Unit tests use deterministic fake LLM responses and test the actual bundled PDF, SQLite cache, citation normalization, bounded correction and memory isolation. Real LangGraph and FAISS/BM25 integration tests run when their packages are installed. The separate three-question evaluation calls Groq and prints pass/fail, source/keyword checks, citations, latency and logical calls; it is a smoke test, not a scientifically validated hallucination metric. It consumes API quota. See `TEST_RESULTS.md` for the checks actually run during packaging.

## Architecture and checkpoints

| # | Flaw | Consolidated implementation |
|---|---|---|
| 1 | Duplicate retrieval | One retrieval per attempt; intentional second retrieval only on insufficient evidence. |
| 2 | Limited agentic workflow | LangGraph adaptive router, external tool selection, evidence grader, query rewrite, generation, verifier and bounded retry. |
| 3 | Ingestion | Bundled PDF page extraction, configured HTTPS sources, TXT/Markdown, validation, warnings, deduplication. |
| 4 | Basic retrieval | Local MiniLM embeddings, FAISS cosine similarity, BM25, reciprocal rank fusion, cross-encoder reranking (RRF fallback). |
| 5 | Persistence | SQLite stores document embeddings and checksummed serialized FAISS index for base corpus; incremental embedding reuse. |
| 6 | Hallucination prevention | Structured claim IDs, deterministic citation validation, LLM verification, one correction then safe fallback. |
| 7 | Misleading sources | Exact passage IDs, page numbers, links, chunk metadata and scores. External factual answers follow same verification path. |
| 8 | Memory | Session/thread isolation, bounded six-message history, standalone question and routing combined in one call. |
| 9 | Uploads | Session-private uploads and removal, incremental embedding reuse in RAM, atomic replacement of index. |
| 10 | Chunking | Paragraph/sentence-aware boundaries, overlap and stable IDs; 1000/150 characters. |
| 11 | Multimodal | Opt-in Groq image captions and selected rendered PDF pages; visual-derived text is labeled. |
| 12 | External tools | Opt-in Wikipedia and arXiv search with fixed endpoints, bounded response sizes and citations. |
| 13 | Errors | Timeouts, limited retries, safe errors, malformed response rejection, partial web ingestion and rerank fallback. |
| 14 | Secrets | Environment-only key, ignored .env/cache, local-only UI, bearer-authenticated local API. |
| 15 | Evaluation | Offline regression suite and explicit live smoke evaluation. |
| 16 | UI | Streamlit chat, sources, diagnostics, uploads and conversation management. |
| 17 | Backend | Shared service for CLI, Streamlit and optional FastAPI. |
| 18 | Code/deployment | Modular implementation, tests, dependency constraints, Windows launcher, Docker example. |

The previous nested ReAct agent is replaced with bounded LangGraph tool routing so factual external answers receive the same verifier. The old unbounded `MemorySaver` checkpoint storage is replaced with bounded per-thread RAM history; this retains the conversational feature without accumulating hidden checkpoint snapshots. The actual graph is stateless per invocation and receives the current history explicitly. State and citations are reset each turn. Compatibility import adapters exist for the most-used old module paths; this is a consolidated replacement, not a drop-in patch for every old private method.

Generator returns structured claims and integer passage IDs. Python creates citation markers, normalizes `【1】`, `［1］`, `[ 1 ]`, and grouped `[1, 2]`, validates IDs and maps them using the same unchanged passage order. The verifier can still be wrong; it is not independent proof of truth. Rejected drafts are not shown. A document question normally uses 4 logical LLM calls; at most 8 on the fully retried path, excluding SDK-level retries. Direct conversational answers are not factual-verification results.

## Privacy and limitations

Local embedding and reranking do not send documents to embedding APIs, but Groq receives relevant text passages, questions and recent conversation history. Optional vision sends rendered page images. External search sends search queries to public services only when enabled. Do not use sensitive documents without approval. Uploads are kept in RAM, not persisted to the shared disk cache; clearing or changing the corpus clears conversation state. Base cache is local, not encrypted; treat it as trusted and delete `.rag_cache` if needed. On startup configured local files and websites are read again; the cached vectors/index avoid redundant embedding work. No persistent chat storage, no general web search, no complete OCR guarantee, no embedding of raw image vectors, no PDF viewer, no production-grade multi-tenant auth, no automated load testing. Visual processing is capped at 8 PDF pages, not all illustrations. Uploads are limited to 20 MB/file and 12 files/workspace. Model context is bounded by characters, not exact token counts.

## CLI and optional backend

```powershell
uv run python main.py
```

For the FastAPI server only, generate a random token (at least 24 characters), put it in `RAG_API_TOKEN` in `.env`, and run:

```powershell
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs. Use **Authorize** with the bearer token. `/ask` accepts `question`, `thread_id`, `allow_external`; `/upload` accepts `filename`, `content_base64`, `visual`; `/upload/{upload_id}` and `/conversation/{thread_id}` support deletion. The API is intended for one trusted local user; it is not a multi-tenant service. Do not expose it directly to the Internet. CLI, Streamlit and API are separate processes/workspaces, not shared conversation storage.

Docker example (optional; not built during packaging): `docker build -t researchmind .` then `docker run --rm --env-file .env -p 127.0.0.1:8501:8501 researchmind`. Model downloads and cache will be inside the container unless volumes are mounted. No secrets are baked into the image.

References: https://console.groq.com/docs/vision ; https://console.groq.com/docs/models ; https://docs.langchain.com/oss/python/langgraph/overview . Vision model ID is configurable because provider availability changes.
