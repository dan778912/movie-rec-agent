# Service A <-> Service B integration status (local demo)

Branch: `member5-member3-service-b-integration` (merges `origin/main` with
`origin/member-3-service-b-retrieval`). Built for a live, end-to-end acceptance
walkthrough: Service A now calls a real, separately-running Service B process
over HTTP instead of its own in-process `MockServiceBClient`.

## What is real

- **Two live, networked services.** Service A (`:8000`) and Service B (`:8001`)
  are separate processes talking HTTP, not Service A's baked-in mock. Service B
  is Member 3's actual FastAPI app (`src/app/service_b/main.py`), including
  Member 4's real agent controller (`src/agent/controller.py`/`decide.py`) and
  Member 1/3's real catalog.
- **Real catalog.** The full ~21,333-movie MovieLens catalog
  (`data/processed/ml25m-global-v1/movie_documents.jsonl`), the same one seeded
  into Postgres's `movies` table.
- **Real embedding retrieval.** `RealRetriever`
  (`src/app/service_b/local_real.py`) does cosine search over a cached
  Qwen3-Embedding-0.6B matrix for the whole catalog
  (`data/indexes/local-real-v1/index.npz`, produced by Member 5's Phase 1
  pipeline) — the same B3-style retrieval approach as the rest of the project,
  just without a live Chroma server in front of it. Verified: a "Toy Story"
  profile correctly retrieves Toy Story 2/3 and other animated family films
  ahead of unrelated genres.

## What is still a placeholder, and why

- **The ranking/explanation model is not the trained checkpoint.**
  `RealCatalogModel` (same file) is a deterministic, rule-based stand-in: it
  ranks the real candidates by genre/tag overlap with the user's real liked
  movies (parsed out of the real profile text) and writes every explanation
  with `grounding.repair_text` — the team's own always-grounded template, so
  nothing is invented. Member 6's real Qwen2.5-1.5B+LoRA checkpoint needs a
  GPU (previously run on an RTX 3060) and the selected adapter files; neither
  is available on this machine (Apple M2, no CUDA), so real-model inference
  was out of scope here. Swapping in the real checkpoint means replacing
  `RealCatalogModel`/`RealRetriever` with `ProcessModel`/`OnlineRetriever` in
  `configs/service_b_real_v1.example.json`'s `"real"` mode — the controller,
  Service A, and the frontend do not change.
- **The frontend's "Demo mode" banner is left on.** `VITE_SERVICE_B_MODE`
  stays `mock` (not `http`) on purpose: that flag only controls the banner
  text, and since the ranking step is still a placeholder, the honest thing is
  to keep showing "Recommendations are sample output, not personalized model
  results" even though the network call and retrieval behind it are real.
- `evaluate_candidates` always reports the pool sufficient, so the
  `retrieve_candidates` expansion path is wired (see `src/agent/controller.py`)
  but not exercised by this placeholder model.

## Verified end to end

- Full flow via `curl` against Service A: create session with real ratings ->
  `ask` turn -> answer clarification -> `recommend` turn with 10 real titles,
  real genres, real average ratings (joined from Postgres), and grounded
  explanations. Watched movies correctly excluded.
- Full flow via a headless-browser walkthrough of the real frontend at
  `:5173` against the real `:8000`/`:8001` services: search -> rate two movies
  -> submit -> clarification prompt -> answer -> ten real recommendations
  rendered -> open a recommendation's detail -> History page shows the
  completed session. Zero page errors.
- `tests/test_local_real.py` (new, 8 tests): `RealRetriever` ordering/exclusion
  with a stub encoder, catalog/index mismatch detection, and every
  `RealCatalogModel.generate()` task branch, including that explanations stay
  grounded in the shown candidate's own fields.
- Regression check: Service A's existing suite
  (`tests/test_app_db.py`, `tests/test_service_a.py`,
  `tests/test_service_a_compatibility.py`, 16 tests) and the merged
  Service B/agent suite (`tests/test_agent_*.py`, `tests/test_service_b.py`,
  `tests/test_online_retrieval.py`, 181 tests/544 subtests) all pass
  unmodified. Frontend unit tests (`npm run test`, 14 tests) pass unmodified.

## How to run the live demo

Local assets this depends on (not tracked in Git, copy them into place first):

```
data/processed/ml25m-global-v1/movie_documents.jsonl   # the real catalog
data/indexes/local-real-v1/index.npz                   # cached Qwen3-Embedding-0.6B vectors (movie_ids, vectors)
```

1. **Postgres** (already seeded with the real catalog in this repo's usual dev setup):
   ```
   cd src/app && docker compose up -d
   ```
2. **Service B** (real catalog + real retrieval + placeholder ranking), needs
   `requirements-service-b-model.txt` installed (pulls in torch/transformers/
   sentence-transformers; the first run downloads Qwen3-Embedding-0.6B, ~a few
   minutes, then it's cached):
   ```
   SERVICE_B_CONFIG=configs/service_b_local_real_v1.json \
     uvicorn src.app.service_b.main:app --port 8001
   ```
   Check readiness: `curl http://localhost:8001/health/ready`
3. **Service A**, pointed at the real Service B over HTTP:
   ```
   DATABASE_URL=postgresql+psycopg://movierec:movierec@localhost:5432/movierec \
   SERVICE_B_MODE=http SERVICE_B_BASE_URL=http://localhost:8001 \
     uvicorn src.app.service_a.main:app --port 8000
   ```
   (Or copy `src/app/.env.example` to `src/app/.env` and change
   `SERVICE_B_MODE` to `http` — note `src/app/db/database.py` calls
   `load_dotenv()`, which auto-discovers that file by walking up from its own
   directory, so it applies even to test runs started from the repo root. Set
   `SERVICE_B_MODE=mock` explicitly when running Service A's test suite if
   that file is present, or the suite's two tests that assume the in-process
   mock's sufficiency rule will fail against the placeholder model's "always
   ask once" rule instead.)
4. **Frontend**:
   ```
   cd src/app/frontend && npm install && npm run dev
   ```
   Open `http://localhost:5173`.
