# Packaging test report

Executed with Python 3.13.5 in the build environment, without a Groq API key.

- `python -m unittest discover -s tests -v`: 22 tests discovered, 20 passed, 2 skipped (real LangGraph and FAISS/BM25 integration dependencies absent).
- Verified extraction and page metadata of the original bundled attention.pdf, chunk bounds, text upload validation, citation normalization (including CJK and grouped IDs), citation mapping, rejection of invalid IDs, SQLite incremental vector reuse and restart, simulated graph node correction loops, external tool opt-in, follow-up state and memory isolation.
- Model calls in those tests are deterministic fakes; semantic faithfulness and real model outputs were not evaluated.
- `python -m compileall -q src streamlit_app.py main.py api.py evaluation.py tests`: completed successfully.
- FastAPI TestClient: `/health` returned 200; unauthorized and incorrect-token `/ask` returned 401.
- `uv lock --offline`: could not resolve packages because the build environment has no registry cache for langchain-groq and no registry network access. No lockfile is bundled. `uv run` resolves the declared dependency constraints on your machine.
- Streamlit browser rendering, real Groq requests, real embedding model downloads, FAISS integration, external reference calls, multimodal live calls, and Docker build were not run here. Run the included tests and live smoke evaluation locally to verify those integrations.

The project implements all 18 checkpoint areas, but the results above do not establish production readiness or eliminate hallucinations. See README for deployment and privacy limits.
