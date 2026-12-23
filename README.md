# Adalat AI document orchestrator

A FastAPI service for uploading PDFs, tracking OCR, indexing and summarization, and asking questions in independent chat sessions. The API and worker are separate processes sharing one Python package. The mock ML service returns deterministic placeholders so the whole workflow can run locally without credentials or models.

## Start

Use Docker with a running Linux engine and a recent Docker Compose supporting `!override` and optional env files. Tested with Compose 5.7.0. Run from this directory.

```sh
./compose up --build -d --wait
```

Open [Swagger UI](http://localhost:8010/docs) or check [health](http://localhost:8010/health) for `{"slots":10}`. Compose starts PostgreSQL 17, runs Alembic, starts the mock and waits for its health check, then starts the API and worker. A successfully exited migration container is expected. Only the API is published, on loopback.

The `./compose` wrapper supports both `docker compose` and `docker-compose`. It detects the default Colima socket when no Docker socket is configured. On a Mac using Colima, run `colima start` first if the VM is stopped. No host Python installation or .env file is needed. Copy [.env.example](.env.example) to `.env` to change defaults, including `API_PORT` if 8010 is in use.

```sh
./compose ps
./compose logs -f api worker mock
./compose up -d --scale worker=2
./compose down
```

PostgreSQL and PDFs survive `down` in named volumes. Only use `./compose down -v` to intentionally erase the local data. The in-memory mock loses its data on restart.

## Run all tests

```sh
./test
```

This builds a separate Compose project with its own database, network and PDF volume. It uses [fast timings](tests/timing.env), real PostgreSQL, Alembic, the API and a separate mock over HTTP. Pytest launches the actual worker entry point as independent subprocesses inside the test container. This lets a test stop a single worker, pause background processing or add another API process without mounting the Docker socket. The script removes the test project's containers, images and volumes on exit. There are no host port dependencies.

The tests generate PDFs locally. Key cases in [test_pipeline.py](tests/test_pipeline.py) include the following.

| Test | Observable guarantee |
| --- | --- |
| `test_synchronous_handoff` | Two OCR processes, one delayed call, open upload, 201, persisted text and exactly one pending index job |
| `test_full_recovery` | One index 500 and one summary 429 in the same pipeline, measured Retry-After, counts of 1 and 0 respectively, SSE and persisted history |
| `test_multiple_replicas_and_background_progress` | 15 distinct PDFs, two worker replicas, peak at most 10 and zero mock capacity rejections |
| `test_sustained_demand_and_chat_bypass` | 30 more uploads arrive in waves, another document completes while OCR remains queued, chat still works |
| `test_killed_worker_reclaim_and_quarantine` | Kill a real process, reclaim its job, independently observe the original slot entering cooldown |
| `test_job_heartbeat_keeps_index_lease_fixed` | Job heartbeats advance during a slow index request while the permit keeps its original expiry |
| `test_exact_pdf_limits_and_duplicate_across_api_processes` | Two API processes submit identical 20 MiB, 100-page files with different names, one pipeline runs |

The suite also checks malformed and encrypted PDFs, missed ownership, stale generations, deadline and retry exhaustion, orphan removal, storage failure, cursor handling, deleted data, disconnects and incomplete streams. [Queue tests](tests/test_queue.py) exercise the database locks and permit bands directly.

The [mock tests](tests/test_mock.py) hold ten requests open, check that excess work receives 429 while chat succeeds, and verify that failures and cancellations release capacity. The pipeline test `test_new_upload_after_permit_cooldown` verifies that a second document can run while a timed-out call is still active.

The [recovery tests](tests/test_recovery.py) check conflicts, deletion retries and the shipped OCR timing budget. The [registration tests](tests/test_registration.py) simulate connection loss before and after commit, missed notifications, replacement writes and page boundaries. The [ML tests](tests/test_ml.py) inspect request bodies, malformed results and retry exhaustion. The [chat tests](tests/test_chat.py) cover overlapping sessions, incomplete events, persistence failures and expired turns.

## Try the API

Use any valid PDF up to **20 MiB and 100 pages**. For a standalone demo, generate a blank one-page PDF in the running container. The mock accepts blank pages.

```sh
./compose exec -T api python -c '
from io import BytesIO
from sys import stdout
from pypdf import PdfWriter
writer = PdfWriter()
writer.add_blank_page(width=612, height=792)
output = BytesIO()
writer.write(output)
stdout.buffer.write(output.getvalue())
' > /tmp/adalat-demo.pdf
```

These shell examples use curl and jq. The upload waits for OCR. A fast worker can move the document beyond `OCR_COMPLETED` before the response is read.

```sh
api=http://localhost:8010/api/v1
# Check that the host port reaches the intended service before uploading.
curl -fsS http://localhost:8010/openapi.json | jq -e '.info.title == "Adalat AI"'
doc=$(curl -fsS -F file=@/tmp/adalat-demo.pdf "$api/documents/ocr" | jq -r .id)
curl -fsS "$api/documents/$doc?include_ocr=true" | jq
curl -fsS "$api/documents?limit=10" | jq

# Wait for chat readiness. Stop polling if a processing stage failed.
while true; do
  stage=$(curl -fsS "$api/documents/$doc" | jq -er .status) || break
  echo "$stage"
  case "$stage" in
    COMPLETED|*_FAILED) break ;;
  esac
  sleep 1
done

session=$(curl -fsS -H 'Content-Type: application/json' \
  -d "{\"document_id\":\"$doc\"}" "$api/sessions" | jq -r .id)
curl -sSN -H 'Content-Type: application/json' \
  -d '{"question":"What was the dispute?"}' "$api/sessions/$session/messages"
curl -fsS "$api/sessions/$session/messages?limit=50" | jq
```

To remove that demo document and its conversations, run `curl -i -X DELETE "$api/documents/$doc"`.

### HTTP contract

All routes below are under `/api/v1`. IDs are UUIDs. Times are timezone-aware. Responses are JSON except the successful message stream.

| Method and path | Request and response |
| --- | --- |
| POST `/documents/ocr` | Multipart with one field named `file`. Returns a document with 201 for a new upload or restarted OCR, 200 for a duplicate. |
| GET `/documents/{id}` | Returns the current document, including failed stages. Add `?include_ocr=true` for the extracted text. |
| GET `/documents` | Newest first by `(created_at, id)`. Default 20, maximum 100. |
| DELETE `/documents/{id}` | Returns 202 with `id` and `is_deleting: true`. Repeating during cleanup returns 202 and can restart failed cleanup. Missing or fully deleted returns 404. |
| POST `/sessions` | JSON `{"document_id":"<uuid>"}`. Returns 201 with `id`, `document_id`, `created_at`. A document can have many sessions. |
| POST `/sessions/{id}/messages` | JSON `{"question":"..."}`. Returns a 200 SSE stream. Empty, blank or over 4,000 characters returns 400. Another active turn on this session returns 409. |
| GET `/sessions/{id}/messages` | Oldest first by sequence number. Default 50, maximum 200. Includes unanswered questions. |

Both list endpoints return `{"items":[...],"next_cursor":null}`. Pass a non-null cursor unchanged as `?cursor=...&limit=...`. The cursor is URL-safe base64 of the last sort key. Invalid cursors and limits return 400. Pages use a strict comparison and fetch one extra row to determine whether another page exists.

Document responses include `id`, `filename`, `size_bytes`, `page_count`, `status`, `has_ocr_text`, `index_metadata`, `summary`, `error`, `created_at` and `updated_at`. Results and errors can be null. Each message includes `id`, `session_id`, `role` (user or assistant), `content`, `sequence_number` and `created_at`.

Missing or deleting resources return 404. Session creation and sending require `COMPLETED` or return 422. Missing, non-PDF, corrupt and encrypted inputs return 400. The file byte limit returns 413 and excess pages return 422 before registration or ML. Storage failure returns 500, terminal OCR service failure 502, and OCR timeout or deadline expiry 504. After registration these errors include `{"detail":{"document_id":"<uuid>","message":"..."}}` so the client can retrieve the outcome.

### Streaming and ordering

The API forwards incremental SSE events with caching and proxy buffering disabled. A successful stream ends with the committed assistant message identity.

```text
event: chunk
data: {"delta":"Mock answer "}

event: chunk
data: {"delta":"(0 prior messages) "}

event: chunk
data: {"delta":"What was the dispute?"}

event: done
data: {"message_id":"49658549-2277-4abb-8834-af28e74d4adb","sequence_number":2}

```

A failed stream can instead end with `event: error` and JSON such as `{"code":"ML_STREAM_FAILED","message":"Answer interrupted"}`. Other error codes include `DOCUMENT_DELETED`, `TURN_EXPIRED` and `SAVE_FAILED`. After headers are sent, clients must check the final event. On an interrupted connection, reload history to resolve a possible commit just before disconnect.

The session row lock serializes sequence allocation. A token reserves the turn for 120 seconds, with an upstream time budget of 95% of that TTL. The API commits the question and releases the connection before contacting ML. It sends at most 20 prior messages from that session. A matching, live token is required to save the whole response. The API requires a complete upstream `done` event with a JSON object and an assembled answer containing non-whitespace text. Saving the assistant and clearing the token commit before `done`. Cancellation stops the upstream stream, drops partial text and releases the token. If the API dies the token can expire. Different sessions stream independently.

## How the pipeline works

```text
Client ── HTTP ──> API ─── LISTEN / queries ───> PostgreSQL
                   │                                ▲
                   │                                │ claim, heartbeat, commit
                   ├── shared PDF volume ─────── workers ── leased HTTP ──┐
                   └── chat HTTP and SSE ─────────────────────────────────┤
                                                                         ▼
                                                                      Mock ML
```

Python 3.12 and FastAPI keep asynchronous HTTP, multipart and streaming code in the same language as the workers. Pydantic validates configuration and wire models. SQLAlchemy 2's async engine and asyncpg provide pooling and explicit transaction scopes. Parameterized SQL keeps lock order, partial indexes and conditional writes visible. PDF parsing, hashing and shared-volume file operations run off the event loop. Threads avoid blocking the loop on file operations. Heavy CPU-bound parsing would benefit from a separate sandboxed process with resource limits.

| Stage | Before work | In progress | Success and durable result | Failure |
| --- | --- | --- | --- | --- |
| Registration | Validated PDF | `UPLOADING` | Storage key and OCR job, still `UPLOADING` | `UPLOAD_FAILED` |
| OCR | `UPLOADING` | `OCR_IN_PROGRESS` | `OCR_COMPLETED`, text and index job | `OCR_FAILED` |
| Index | `OCR_COMPLETED` | `INDEXING_IN_PROGRESS` | `INDEXING_COMPLETED`, metadata and summary job | `INDEXING_FAILED` |
| Summary | `INDEXING_COMPLETED` | `SUMMARIZING` | `COMPLETED` and summary | `SUMMARY_FAILED` |

### Registration and synchronous OCR

[Uploads](adalat/uploads.py) count file bytes as multipart chunks arrive. The parser spools large requests to temporary storage. After the limit check, each accepted PDF can occupy up to 20 MiB in memory plus parser overhead. Magic bytes, decryption requirements and page count are checked before any document insert. SHA-256 covers the supplied bytes independently of filename.

[Registration](adalat/documents.py) inserts a visible row, writes a UUID-named PDF outside the transaction, then commits the key and OCR job together. On ambiguous commit failure it rechecks the key under lock before removing a file. Storage failures remain queryable. A sweep marks interrupted registrations with no file or job failed after five minutes. Unreferenced UUID PDFs are removed after a 30-minute grace period.

A partial unique index on the hash excludes deleting and upload-failed documents. A duplicate during OCR joins the same attempt. After OCR, a duplicate reads the existing result even if indexing or summary failed. An OCR failure clears the file reference and triggers file cleanup. Identical bytes can restart that document with a fresh key, incremented generation, fresh deadline and a new job. Concurrent restarts write separate candidate files **outside** the row lock, then recheck the failed generation under lock. Only one is attached. Losing requests discard their candidate and join the winner. A failed replacement write leaves the prior OCR failure intact.

One [listener](adalat/notifications.py) per API process wakes local waiters by document ID. Each waiter subscribes before reading PostgreSQL and checks again every 250 ms. A missed notification, a fast transition to indexing, or a disconnected caller cannot undo a committed job. The normal wait budget is 60 seconds and the OCR deadline is 50 seconds.

### Who can commit a result?

The [migration](migrations/versions/001_pipeline.py) creates five application tables. Documents own jobs and sessions. Sessions own messages. The independent permit rows survive document deletion. PostgreSQL also maintains Alembic's version table.

1. The [queue](adalat/queue.py) selects a due or abandoned candidate and locks **the document first**, skipping locked parents. It then selects the job `FOR UPDATE SKIP LOCKED` and rechecks eligibility. Only one active job per document and stage is allowed by a partial unique index.
2. Each claim gets a new UUID. The transaction ends before file or HTTP operations. A [worker](adalat/worker.py) heartbeats every 5 seconds. A heartbeat gap of 20 seconds makes the job reclaimable. Reclaim spends a retry. Picking up a previously scheduled retry does not charge twice.
3. After obtaining a permit, the worker checks ownership, generation, deletion and deadline under lock before transitioning to the active state. At completion it repeats the checks. Saving the result, acknowledging the job and creating the next job all commit together. OCR notification is transactional. An old claim cannot overwrite a replacement's result.
4. Expired pending jobs and exhausted reclaims fail without calling ML. A lost heartbeat cancels outstanding work. Aborted PostgreSQL transactions with SQLSTATE 40001 or 40P01 receive up to three jittered retries. User and assistant writes take the session lock before touching message rows.

This gives at-least-once execution. A crash after ML success can require the same operation again. The mock accepts idempotent PUTs by document and generation. Concurrent indexing requests share the first completed computation. Passing saved text to subsequent stages lets the mock recompute after losing its cache.

### Capacity, fairness and retry policy

Each worker runs separate OCR and background polling loops. OCR is FIFO among ready jobs. Background claims rotate through deletion, summary and indexing with weights 3:2:1. Jobs older than 30 seconds move ahead in creation order. A backlog in one class cannot monopolize both pools.

| PostgreSQL slots | Eligible calls |
| --- | --- |
| 0–1 | OCR |
| 2–4 | Index, summary, delete |
| 5–9 | Any non-chat operation, after its dedicated slots |

[Permit acquisition](adalat/permits.py) locks one available row, increments its epoch and assigns a fresh owner token. A job claim authorizes a database transition. A permit authorizes one outbound ML operation. Each permit has a fixed 90-second lease by default. Before sending, the worker verifies ownership and checks that the remaining lease covers the full attempt timeout plus five seconds. Heartbeats update only the job. A clean response releases a valid permit immediately. Timeout, cancellation and lease expiry quarantine the slot for 30 seconds. Workers also sweep expired permits left by dead processes.

The mock counts active OCR, indexing, summarization and deletion requests together. When ten are running, it rejects the next request with HTTP 429 and `Retry-After: 1`. Chat bypasses this limit. Work can continue on the server after a client timeout, so it counts toward the limit until it finishes. The mock can accept a new request whenever capacity is available, even if the worker reused a permit.

| Condition | Action |
| --- | --- |
| No slot | Requeue after 250–1,000 ms of jitter with no retry charge |
| 429 | Full jitter with 1 s exponential base and 30 s local cap. Honor a longer Retry-After in seconds or HTTP-date format. Separate durable `rate_count` preserves backoff across claims. |
| 5xx, network failures, timeouts, malformed or unstorable ML results | Three retries after the initial attempt, including crash reclaims. Jittered backoff of 1–5 s for OCR or 1–15 s for background processing. |
| 409 or 410 | Check the claim, generation and deletion state. Ignore stale results, cancel superseded processing and record failure for a current job. |
| Other permanent 4xx | Fail immediately. ML 404 during deletion counts as success. |
| Delay would reach the stage deadline | Fail the stage immediately and preserve a human-readable error |

The OCR attempt timeout is 15 seconds. With retries enabled, startup requires `RECLAIM + POLL + OCR_TIMEOUT < OCR_DEADLINE < API_WAIT`. The defaults allow 20 seconds to reclaim a job, 2 seconds to poll and 15 seconds for another attempt within a 50-second deadline. A late crash or capacity delays can still exhaust the budget. If you copied older settings into `.env`, update `HEARTBEAT=5` and `RECLAIM=20` together. Indexing and summary each get 60 seconds per attempt and a ten-minute stage deadline. Deletion uses a 30-second attempt timeout, ten counted retries, a five-minute backoff cap and no stage deadline. All timings can be changed via [.env.example](.env.example). The [test configuration](tests/timing.env) reduces them while retaining lease margin and deadline ordering.

### Deletion and recovery

The API sets `is_deleting`, cancels pending work and enqueues cleanup together. Reads and new turns immediately lose access. An upload waiting for OCR returns 404. An in-flight worker can finish its HTTP request but cannot start the next stage. Cleanup releases its claim without spending a retry while other jobs have live heartbeats. It cancels abandoned work, removes the retained file, then calls ML DELETE with a background permit.

The mock atomically removes state and records a tombstone, including when DELETE returns 404. It checks tombstones and generation both at admission and before writing. The worker accepts ML DELETE 200, 204 or 404 as confirmation and retries 202 within the deletion budget. The final PostgreSQL delete cascades through jobs, sessions and messages. A failed cleanup leaves the document hidden and a failed job available for inspection. Repeating DELETE can enqueue a fresh cleanup. A new upload of the same bytes gets a separate ID and file.

## Inspecting and troubleshooting

The mock lives only on the Compose network. Its `PUT /documents/{id}/ocr`, `/index` and `/summary` calls receive `X-Attempt-Generation`. Permit IDs and epochs stay in the orchestrator. DELETE uses the document path and chat uses POST on `/documents/{id}/chat`.

Run this before a new upload to reproduce the combined failure scenario.

```sh
./compose exec -T api python -c '
import httpx
with httpx.Client(base_url="http://mock:8000") as client:
    for stage, code in [("INDEX", 500), ("SUMMARIZE", 429)]:
        client.post("/_test/faults", json={"stage":stage,"status_code":code,"count":1,"retry_after_seconds":1}).raise_for_status()
'
```

Rules can include a `document_id` or apply to the next matching stage. Use `drop_stream: true` with a CHAT fault to interrupt after one chunk. Matching startup rules can be supplied as the `MOCK_FAULTS` JSON array. `PUT /_test/delays` accepts a stage-to-seconds map like `MOCK_DELAYS`. `DELETE /_test/faults` clears queued rules. `DELETE /_test/stats` resets telemetry independently of document state.

```sh
./compose exec -T api python -c 'import httpx; print(httpx.get("http://mock:8000/_test/stats").json())'
./compose exec -T db psql -U adalat -d adalat -c \
  'SELECT document_id, job_type, status, retry_count, rate_count, last_error FROM jobs ORDER BY created_at'
```

Useful signals are the oldest due job, heartbeat age, occupied and quarantined permits, retry counts and failed deletion jobs. The mock reports `active_non_chat`, `peak_concurrent_non_chat` and `capacity_rejections`. The last metric counts actual overload separately from injected 429 responses.

## Development and scaling

For host development, install uv and run `uv sync --frozen --python 3.12`. Set `DATABASE_URL` to a reachable `postgresql+asyncpg://...` database, `ML_URL` to the mock and `STORAGE_DIR` to a writable shared directory. Run `.venv/bin/python -m alembic upgrade head`. The process entry points are `.venv/bin/python -m uvicorn mock_ml.api:app --port 8001`, `.venv/bin/python -m uvicorn adalat.api:app --port 8010` and `.venv/bin/python -m adalat.worker`. For that example set `ML_URL=http://127.0.0.1:8001`. Run Ruff with `.venv/bin/python -m ruff check adalat mock_ml migrations tests`. The isolated Compose test command remains the simplest way to run the suite. Direct pytest runs require a disposable migrated database named `adalat_test` and clear its application data.

- **PostgreSQL coordination** keeps job handoffs atomic without an additional broker. More replicas increase polling and connection demand. Monitor database capacity and pool sizes. At higher throughput consider worker notifications with fallback polling, a transactional outbox feeding a broker, or Redis for high-rate distributed permits. Preserve ownership and fencing across any migration.
- **Storage** uses a single-host volume behind `FileStorage`. For multiple hosts use an object-store adapter, such as S3, and retain generation-specific keys and orphan cleanup. Scale API replicas behind a load balancer with SSE buffering disabled and timeouts above the request budgets.
- **Mock limits** require a single mock process. It keeps its active count, cache, document generations and deletion tombstones in memory. Multiple ML replicas would need shared admission control and durable document state. Real OCR, embeddings and answer generation are outside the assignment.
- **Scope** is a trusted local demonstration with no authentication, tenancy or encryption layer. A deployment for real legal documents would need those controls and protected operational endpoints. Multi-document sessions would replace the single document FK with a join table, check readiness and access for every linked document, and send the authorized document set to retrieval.
