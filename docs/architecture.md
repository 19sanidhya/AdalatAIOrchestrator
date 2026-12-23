# Adalat AI MVP Architecture

The orchestrator lets legal professionals upload a PDF, track asynchronous processing and ask questions in independent chat sessions. The [assignment](../take-home-assignment.md) defines the MVP scope.

**Status.** Implemented and verified against the codebase. All design, recovery, concurrency and testing decisions are finalized and reflected below.

## System overview

```mermaid
flowchart LR
    C[Client] -->|HTTP / SSE| A[API]
    A -->|"LISTEN ocr_status + queries"| P[(PostgreSQL)]
    A -->|"UUID PDFs"| F[Shared PDF volume]
    W[Workers] <-->|"Jobs, results & ml_permits"| P
    W -->|"Read / delete PDFs"| F
    W -->|"Leased PUT / DELETE"| M[Mock ML service]
    A -->|"Chat POST / SSE (no permit)"| M
```

The API and workers are separate processes sharing one Python package (`adalat`), PostgreSQL 17 and a shared Docker volume (`/pdfs`). The upload request waits for synchronous OCR completion. Indexing and summarization run automatically in the background without further client requests.

| Stage | Before work | Active state | Success state and stored output | Terminal failure |
| --- | --- | --- | --- | --- |
| Upload | Validated PDF | `UPLOADING` | Storage key saved and `OCR` job enqueued | `UPLOAD_FAILED` |
| OCR | `UPLOADING` | `OCR_IN_PROGRESS` | `OCR_COMPLETED` with `ocr_text` + `INDEX` job | `OCR_FAILED` |
| Indexing | `OCR_COMPLETED` | `INDEXING_IN_PROGRESS` | `INDEXING_COMPLETED` with `index_metadata` + `SUMMARIZE` job | `INDEXING_FAILED` |
| Summarization | `INDEXING_COMPLETED` | `SUMMARIZING` | `COMPLETED` with `summary` | `SUMMARY_FAILED` |

## Package layout

| Module | Responsibility |
| --- | --- |
| [`adalat/api.py`](../adalat/api.py) | FastAPI app factory, lifespan listener startup, `/health` and `/api/v1` routes |
| [`adalat/config.py`](../adalat/config.py) | `Settings` (Pydantic Settings) and startup timing validation |
| [`adalat/db.py`](../adalat/db.py) | Async SQLAlchemy engine (`pool_size=10`), `Database.transaction` retry wrapper and `notify()` |
| [`adalat/uploads.py`](../adalat/uploads.py) | Streaming multipart size check (`OnePDFParser`) and PDF validation (`validate`) |
| [`adalat/storage.py`](../adalat/storage.py) | `FileStorage` protocol, `LocalFileStorage` (`xb` + `fsync`) and `discard()` |
| [`adalat/documents.py`](../adalat/documents.py) | `Documents` service: registration, dedup, restart, SSE-free OCR wait, lookup, pagination and deletion |
| [`adalat/notifications.py`](../adalat/notifications.py) | `Notifications`: one `LISTEN ocr_status` connection per API process |
| [`adalat/queue.py`](../adalat/queue.py) | `PostgreSQLJobQueue`, `STAGES` transition table, ownership fencing and deletion coordination |
| [`adalat/permits.py`](../adalat/permits.py) | `ConcurrencyLimiter` and `Permit` over the PostgreSQL `ml_permits` table |
| [`adalat/ml.py`](../adalat/ml.py) | `HTTPMLClient`, `LimitedMLClient`, `RetryPolicy`, `retry_after()` and `validate_storage()` |
| [`adalat/worker.py`](../adalat/worker.py) | `Worker` loops (`OCR`, `background`, permit sweep, upload recovery sweep) and CLI entry point |
| [`adalat/recovery.py`](../adalat/recovery.py) | `sweep()` for stuck `UPLOADING` documents and unreferenced UUID PDFs |
| [`adalat/chat.py`](../adalat/chat.py) | `ChatService`, `ChatClient` (direct SSE streaming) and turn-token serialization |
| [`adalat/pagination.py`](../adalat/pagination.py) | Strict URL-safe base64 JSON cursors (`DocumentCursor`, `HistoryCursor`) and `page_size()` |
| [`adalat/schemas.py`](../adalat/schemas.py) | Public Pydantic models (keeping `storage_key`, `claim_token` and `content_hash` private) |
| [`mock_ml/api.py`](../mock_ml/api.py) | Single-process FastAPI mock with 10-slot limit, tombstones, generation fencing and `/_test/*` hooks |

## 1. Upload, registration and OCR

`POST /api/v1/documents/ocr` validates a single multipart field named `file` before touching the database or ML:

- `OnePDFParser` (`max_files=1`, `max_fields=0`) enforces the **20 MiB** (`20 * 1024**2` bytes) limit as chunks arrive, returning `413` on overflow.
- `validate()` runs in a worker thread (`asyncio.to_thread`): checks `%PDF-` magic bytes, rejects NUL bytes in the filename, unreadable files, encrypted PDFs and zero-page PDFs (`400`), and rejects PDFs over **100 pages** (`422`).
- SHA-256 is computed over the uploaded bytes, independent of filename.

**Storage interface.** `LocalFileStorage` implements the `FileStorage` protocol on the shared volume (`/pdfs`). Keys are `<uuid4>.pdf`. Writes use exclusive creation (`open("xb")`), `flush()` and `os.fsync()`. An object-store adapter (e.g., S3) can replace it behind the same protocol for multi-host deployments.

**Registration order (records upload failures durably).** `Documents.register()` ensures storage failures leave a queryable `UPLOAD_FAILED` row:

1. **Reserve row first.** Insert a `documents` row (`status='UPLOADING'`, `storage_key=NULL`, `attempt_generation=1`) with `ON CONFLICT DO NOTHING` against the `live_content` partial unique index. If a live row already matches `content_hash`, lock and return it.
2. **Write PDF outside transactions.** For a new upload or an `OCR_FAILED` restart, save bytes to a fresh `<uuid4>.pdf` key on the shared volume.
3. **Attach key and enqueue OCR together.** Lock the document row (`FOR UPDATE`), confirm it is not deleting and its `(status, attempt_generation)` still matches, update `storage_key`, set `status='UPLOADING'`, clear `error`, increment `attempt_generation` on restart and enqueue one `OCR` job in the same transaction.
4. **Reconcile ambiguous failures.** On `OSError` or `SQLAlchemyError`, recheck `storage_key == key` under the document lock. If the attach actually committed, continue waiting. Otherwise, for a brand-new row, mark `status='UPLOAD_FAILED'`, emit `pg_notify('ocr_status', id)` and discard the candidate file. After registration, errors return `{"detail": {"document_id": "<uuid>", "message": "..."}}`.
5. **Background sweep.** `recovery.sweep()` marks `UPLOADING` rows that still have `storage_key IS NULL` and no `OCR` job after `STUCK_AFTER` (300 s) as `UPLOAD_FAILED`, and removes unreferenced UUID-named PDFs older than `ORPHAN_GRACE` (1,800 s).

**Deduplication and restart after OCR failure.** The partial unique index `live_content` covers `content_hash` where `NOT is_deleting AND status != 'UPLOAD_FAILED'`:

- Duplicate upload while OCR is running joins and waits on the same attempt (`200`).
- Duplicate upload after OCR succeeded (`has_ocr_text` is true) returns the existing document immediately (`200`), even if indexing or summarization later failed.
- Duplicate upload after `OCR_FAILED` writes a separate candidate file **outside** the lock, then atomically rechecks the failed generation under lock. Only one restart wins (`201`, incremented `attempt_generation`, fresh `OCR` job and deadline); losing concurrent requests discard their candidate file and join the winner (`200`).
- A terminal OCR failure clears `storage_key`, commits `OCR_FAILED` with the error, notifies listeners and deletes the failed file after commit (with `sweep()` as fallback).

**Synchronous waiting.** `Documents.wait()` subscribes to `Notifications` (`LISTEN ocr_status`) **before** querying PostgreSQL, then rechecks on wakeup or every `WAIT_POLL` (250 ms) up to `API_WAIT` (60 s). A missed notification or fast transition into indexing cannot lose the result. It returns the document once `has_ocr_text` is true, or raises `404` if deleted, `499` if the client disconnects, `500` on `UPLOAD_FAILED`, `502` on terminal OCR ML failure or `504` on timeout/deadline expiry.

## 2. Background indexing and summarization

Each worker (`python -m adalat.worker --pool all|ocr|background`) runs separate OCR and background polling loops (`OCR_WORKERS=7`, `BACKGROUND_WORKERS=8` by default), dispatching through its `handlers` dictionary (`OCR`, `INDEX`, `SUMMARIZE`, `DELETE_DOCUMENT`).

- **OCR (`Worker.ocr`).** Reads PDF bytes from `LocalFileStorage` and sends `PUT /documents/{id}/ocr` (`application/pdf`). On completion, commits `ocr_text`, `OCR_COMPLETED`, job completion, one pending `INDEX` job and `pg_notify('ocr_status', id)` together.
- **Indexing (`Worker.index`).** Reads `ocr_text` for the matching non-deleting `attempt_generation`, sends JSON `{"ocr_text": ...}` to `PUT /documents/{id}/index`, and commits `index_metadata`, `INDEXING_COMPLETED`, job completion and one pending `SUMMARIZE` job together.
- **Summarization (`Worker.summarize`).** Reads `ocr_text` and `index_metadata`, sends them to `PUT /documents/{id}/summary`, and commits `summary`, `COMPLETED` and job completion together. Only `COMPLETED` documents allow chat.

Sending stored `ocr_text` (and `index_metadata`) lets the mock recompute downstream stages cleanly even after an in-memory mock restart.

## 3. ML concurrency control and permits

The shared 10-slot limit is enforced in PostgreSQL by `ConcurrencyLimiter` using the `ml_permits` table (rows survive document deletion). Chat bypasses `ml_permits`.

| `slot_id` range | Eligible ML calls | Selection order |
| --- | --- | --- |
| `0–1` | `OCR` | Dedicated band checked first |
| `2–4` | `INDEX`, `SUMMARIZE`, `DELETE_DOCUMENT` | Dedicated band checked first |
| `5–9` | Any non-chat call | Shared overflow after the call's dedicated band |

- **Acquisition.** `acquire()` selects one row with `owner_token IS NULL` and expired/null `cooldown_until` using `FOR UPDATE SKIP LOCKED`, increments `slot_epoch`, assigns a fresh `owner_token`, sets `job_type`, `acquired_at` and a fixed `expires_at = now() + LEASE` (90 s), and clears `cooldown_until`.
- **Separation from job heartbeats.** Job heartbeats renew only `jobs.last_heartbeat_at`. Permit leases are fixed-duration.
- **Pre-flight margin check.** `LimitedMLClient.call()` transitions the document to its active state via `queue.start()`, then calls `limiter.ready()` to verify `owner_token` matches and `expires_at >= clock_timestamp() + timeout + MARGIN` (5 s margin) before issuing the HTTP call.
- **Release vs quarantine.** A clean HTTP response releases the permit immediately (`cooldown_until=NULL` if unexpired). Timeout, cancellation, transport error, unexpected exception or lease expiry sets `cooldown_until = clock_timestamp() + COOLDOWN` (30 s). Workers also run `limiter.expire()` every `min(heartbeat, poll)` to quarantine expired permits left by dead processes.
- **Contention.** When no slot is available or lease margin is insufficient, `queue.release_no_retry()` requeues the job after `CONTENTION_MIN`–`CONTENTION_MAX` (0.25–1.0 s) random jitter with no retry charge.

## 4. Document retrieval and deletion

**Retrieval (`Documents.get`, `Documents.list_page`).**
- `GET /api/v1/documents/{id}` returns `id`, `filename`, `size_bytes`, `page_count`, `status`, `has_ocr_text`, `index_metadata`, `summary`, `error`, `created_at` and `updated_at`. Pass `?include_ocr=true` to include `ocr_text`. Failed documents remain readable; deleting or missing documents return `404`.
- `GET /api/v1/documents` lists non-deleting documents newest first by `(created_at DESC, id DESC)`. Default `limit=20`, max `100`. Invalid limits or cursors return `400`. Pages fetch `limit + 1` rows and encode the last row's `(created_at, id)` as a strict URL-safe base64 JSON cursor (`DocumentCursor`).

**Deletion (`Documents.delete`, `Worker.delete`).**
- `DELETE /api/v1/documents/{id}` locks the document row, sets `is_deleting=true`, cancels pending non-delete jobs (`CANCELLED`), ensures one active `DELETE_DOCUMENT` job exists, emits `pg_notify('ocr_status', id)` and returns `202` with `{"id": "<uuid>", "is_deleting": true}`. Repeating `DELETE` during cleanup returns `202` and re-enqueues a fresh cleanup job if the previous one failed. Missing or already hard-deleted documents return `404`.
- Setting `is_deleting=true` immediately hides the document from reads and lists, blocks new sessions/messages and causes an open OCR upload wait to return `404`.
- `queue.cleanup_ready()` cancels remaining pending jobs and any abandoned `IN_PROGRESS` jobs whose heartbeat is older than `RECLAIM` (20 s). If another non-delete job still has a live heartbeat, the delete job releases without spending a retry and waits `DELETE_WAIT` (2 s).
- Once clear, `Worker.delete()` removes the local PDF file (if present), calls `DELETE /documents/{id}` with a background permit, accepts `200`, `204` or `404` as success (`202` retries within budget), and hard-deletes the `documents` row in PostgreSQL (cascading to `jobs`, `sessions` and `messages`).

## 5. Chat sessions, SSE streaming and history

- **Session creation (`POST /api/v1/sessions`).** Locks the document row (`FOR UPDATE`), requires `NOT is_deleting` (`404` otherwise) and `status='COMPLETED'` (`422` otherwise), inserts a session and returns `201`. A document can have multiple independent sessions.
- **Turn reservation (`ChatService.begin`).** Validates `question` is non-blank, at most `QUESTION_LIMIT` (4,000) characters and contains no NUL byte (`400`). Locks parent `documents` row before child `sessions` row (`FOR UPDATE OF d`, then `FOR UPDATE` on `sessions`) to serialize against deletions and concurrent turns. Rejects overlapping live turns with `409` via `active_turn_token` and `active_turn_expires_at` (`TURN_TTL=120` s). Allocates the next `sequence_number`, inserts the `user` message, loads up to `CONTEXT_MESSAGES` (20) prior messages, commits and releases the DB connection before contacting ML.
- **SSE streaming (`ChatService.stream`, `ChatClient.deltas`).** Calls `POST /documents/{id}/chat` directly (bypassing `ml_permits`) with an upstream timeout of `0.95 * TURN_TTL` (114 s). Requires blank-line-terminated SSE events with JSON object payloads, valid `event: chunk` (`{"delta": "<str>"}`), a terminating `event: done`, and non-whitespace assembled text.
- **Commit and error contract.** Saves the `assistant` message (`sequence_number + 1`) and clears `active_turn_token` only if the token is still live and matches, committing before sending `event: done` (`{"message_id", "sequence_number"}`). Failures emit `event: error` with code `DOCUMENT_DELETED`, `TURN_EXPIRED`, `ML_STREAM_FAILED` or `SAVE_FAILED`. On client disconnect or cancellation, `finally` clears the turn token inside `anyio.CancelScope(shield=True)` and drops partial text, leaving only the persisted question in history. Responses set `Cache-Control: no-cache`, `Connection: keep-alive` and `X-Accel-Buffering: no`.
- **History (`GET /api/v1/sessions/{id}/messages`).** Returns persisted messages oldest first by `sequence_number` using `HistoryCursor`. Default `limit=50`, max `200`. Missing or deleting sessions return `404`; empty sessions return `200` with `items: []`.

## 6. Database schema

Defined in [`migrations/versions/001_pipeline.py`](../migrations/versions/001_pipeline.py). There are **5 application tables** (plus Alembic's version table).

| Table | Key columns & constraints | Indexes |
| --- | --- | --- |
| `documents` | `id` (UUID PK), `filename`, `storage_key`, `content_hash`, `size_bytes`, `page_count`, `status` (CHECK constraint over all 11 states), `attempt_generation` (int, default 1), `ocr_text`, `index_metadata` (JSONB), `summary`, `error`, `is_deleting`, `created_at`, `updated_at` | `live_content` UNIQUE `(content_hash) WHERE NOT is_deleting AND status != 'UPLOAD_FAILED'`; `document_pages` `(created_at DESC, id DESC) WHERE NOT is_deleting` |
| `sessions` | `id` (UUID PK), `document_id` (FK → `documents` ON DELETE CASCADE), `active_turn_token`, `active_turn_expires_at`, `created_at` | `document_sessions` `(document_id)` |
| `messages` | `id` (UUID PK), `session_id` (FK → `sessions` ON DELETE CASCADE), `role` (`user`/`assistant`), `content`, `sequence_number`, `created_at`, UNIQUE `(session_id, sequence_number)` | PK + unique index |
| `jobs` | `id` (UUID PK), `document_id` (FK → `documents` ON DELETE CASCADE), `job_type` (`OCR`/`INDEX`/`SUMMARIZE`/`DELETE_DOCUMENT`), `status` (`PENDING`/`IN_PROGRESS`/`COMPLETED`/`FAILED`/`CANCELLED`), `claim_token`, `last_heartbeat_at`, `retry_count`, `max_retries`, `rate_count`, `available_at`, `deadline_at` (CHECK: NULL iff `DELETE_DOCUMENT`), `last_error`, `created_at`, `updated_at` | `active_jobs` UNIQUE `(document_id, job_type) WHERE status IN ('PENDING','IN_PROGRESS')`; `polling` `(status, available_at, created_at)`; `document_jobs` `(document_id)` |
| `ml_permits` | `slot_id` (int PK, CHECK 0..9), `slot_epoch`, `owner_token`, `job_type`, `acquired_at`, `expires_at`, `cooldown_until` | PK (pre-seeded with slots 0–9) |

## 7. Queue, ownership, retry and recovery

**Locking and fairness (`PostgreSQLJobQueue`).**
- `OCR` pool claims ready OCR jobs FIFO.
- `background` pool rotates preferences across `DELETE_DOCUMENT`, `SUMMARIZE` and `INDEX` with **3:2:1 weights** (`DELETE_DOCUMENT`, `SUMMARIZE`, `DELETE_DOCUMENT`, `INDEX`, `SUMMARIZE`, `DELETE_DOCUMENT`).
- Any job older than `AGE_BOOST` (30 s) moves ahead in creation order to prevent starvation.
- `claim()` selects a due `PENDING` or abandoned/expired `IN_PROGRESS` candidate, locks **the parent `documents` row first** (`FOR UPDATE OF d SKIP LOCKED`), then locks and rechecks the child `jobs` row (`FOR UPDATE SKIP LOCKED`).
- Expired pending jobs and exhausted reclaims fail without calling ML; terminal transitions commit and discard any OCR file before looping for more work.
- All fenced mutations (`start`, `complete`, `fail`, `retry`, `release_no_retry`, `cleanup_ready`) run through `_owned()`, which locks `documents` then `jobs` and verifies `attempt_generation`, `claim_token`, `status='IN_PROGRESS'`, `is_deleting` parity and remaining deadline.
- `Database.transaction()` retries PostgreSQL transaction aborts with SQLSTATE `40001` or `40P01` up to 3 times (4 total attempts) with jittered exponential backoff.

**Queue API.** `enqueue(c, doc, stage)`, `claim(pool)`, `heartbeat(job)`, `start(job)`, `complete(job, result)`, `fail(job, error)`, `retry(job, delay, error, *, counted=True, rate=False)`, `release_no_retry(job, delay, reason)` and `cleanup_ready(job)`.

**Timing and retry defaults (`adalat/config.py`).**

| Setting | Env var | Default |
| --- | --- | --- |
| Poll loops per worker | `OCR_WORKERS` / `BACKGROUND_WORKERS` | `7` / `8` |
| Worker poll / API wait fallback poll | `POLL` / `WAIT_POLL` | `2 s` / `0.25 s` |
| Job heartbeat / reclaim threshold | `HEARTBEAT` / `RECLAIM` | `5 s` / `20 s` |
| Permit lease / cooldown / safety margin | `LEASE` / `COOLDOWN` / `MARGIN` | `90 s` / `30 s` / `5 s` |
| Permit contention jitter | `CONTENTION_MIN` / `CONTENTION_MAX` | `0.25 s` / `1 s` |
| Starvation age boost | `AGE_BOOST` | `30 s` |
| Counted retries (processing / delete) | `RETRIES` / `DELETE_RETRIES` | `3` / `10` |
| Delete wait when other jobs are live | `DELETE_WAIT` | `2 s` |
| Rate-limit (429) base / local cap | `RATE_BASE` / `RATE_CAP` | `1 s` / `30 s` |
| Transient retry base / caps (OCR / bg / delete) | `RETRY_BASE` / `OCR_CAP` / `BACKGROUND_CAP` / `DELETE_CAP` | `1 s` / `5 s` / `15 s` / `300 s` |
| HTTP timeouts (OCR / bg / delete) | `OCR_TIMEOUT` / `BACKGROUND_TIMEOUT` / `DELETE_TIMEOUT` | `15 s` / `60 s` / `30 s` |
| Stage deadlines (OCR / bg / delete) | `OCR_DEADLINE` / `BACKGROUND_DEADLINE` | `50 s` / `600 s` / none |
| API wait budget for synchronous OCR | `API_WAIT` | `60 s` |
| Upload recovery (stuck / orphan grace / sweep) | `STUCK_AFTER` / `ORPHAN_GRACE` / `SWEEP_INTERVAL` | `300 s` / `1,800 s` / `60 s` |
| Chat turn TTL / question limit / context window | `TURN_TTL` / `QUESTION_LIMIT` / `CONTEXT_MESSAGES` | `120 s` / `4,000 chars` / `20 messages` |

Startup validation (`Settings.validate_timing`) enforces:
- `max(OCR_TIMEOUT, BACKGROUND_TIMEOUT, DELETE_TIMEOUT) + MARGIN < LEASE`
- `HEARTBEAT < RECLAIM` and `OCR_DEADLINE < API_WAIT`
- When `RETRIES > 0`: `RECLAIM + POLL + OCR_TIMEOUT < OCR_DEADLINE`

**Failure and backoff policy (`RetryPolicy`).**

| Condition | Action |
| --- | --- |
| No permit or insufficient lease margin | Requeue after 0.25–1.0 s jitter (`counted=False`) |
| HTTP `429` | Full jitter `[0, min(RATE_CAP, RATE_BASE * 2^rate_count)]`, honoring any longer `Retry-After` (seconds or HTTP-date); increments durable `rate_count`, does not consume `retry_count` |
| `5xx`, transport errors, timeouts, malformed/empty/unstorable ML results (NUL, non-UTF-8, non-finite float), `DELETE_DOCUMENT` `202` | Counted retry with uniform jitter `[RETRY_BASE, min(cap, RETRY_BASE * 2^(retry_count+1))]`; resets `rate_count` to `0` |
| Abandoned worker reclaim | Increments `retry_count` once on reclaim (picking up a previously scheduled retry does not double-charge) |
| `DELETE_DOCUMENT` `200`, `204`, `404` | Success; hard-delete document in PostgreSQL |
| Other non-2xx (including `409`, `410`) | Call `queue.fail()`, which checks owner, generation and deletion state so stale calls are ignored and current jobs fail immediately |
| Scheduled delay reaches or exceeds `deadline_at` | Fail the stage immediately with `"Stage deadline expired"` without another ML call |

## 8. Mock ML service

[`mock_ml/api.py`](../mock_ml/api.py) runs as a single internal Compose service with in-memory state protected by `State.lock`:

- Endpoints: `PUT /documents/{id}/ocr`, `/index`, `/summary` (require `X-Attempt-Generation`), `DELETE /documents/{id}` and `POST /documents/{id}/chat`.
- Enforces `MAX_NON_CHAT = 10` active non-chat calls concurrently, returning `429` with `Retry-After: 1` when overloaded. Chat bypasses this limit.
- Serializes concurrent `INDEX` computations per `(document_id, generation)` with `asyncio.Lock` and returns the cached result for repeats.
- Tracks document `generations` (rejecting stale writes with `409`) and `tombstones` (rejecting post-delete access with `410`, including after `DELETE` returns `404`).
- Configurable via `MOCK_DELAYS` (defaults: `OCR=0.2`, `INDEX=0.3`, `SUMMARIZE=0.2`, `CHAT=0.15`, `DELETE_DOCUMENT=0`) and `MOCK_FAULTS`, plus test control routes `POST/DELETE /_test/faults`, `PUT /_test/delays` and `GET/DELETE /_test/stats`.

## 9. Testing

Run the full isolated integration suite with `./test` (uses [`compose.test.yaml`](../compose.test.yaml), a disposable `adalat_test` database and fast timings in [`tests/timing.env`](../tests/timing.env), removing all containers, volumes and images on exit):

- [`test_pipeline.py`](../tests/test_pipeline.py): synchronous handoff, combined `INDEX` 500 + `SUMMARIZE` 429 recovery with measured `Retry-After`, multi-replica concurrency capped at 10 with zero mock capacity rejections, sustained demand with chat bypass, killed-worker reclaim and slot quarantine, fixed permit leases during slow heartbeats, exact 20 MiB/100-page boundaries and cross-API deduplication.
- [`test_queue.py`](../tests/test_queue.py): direct PostgreSQL locking, fairness rotation, age boost, orphan sweep and permit bands.
- [`test_recovery.py`](../tests/test_recovery.py): conflicts, deletion retries, stuck upload sweep and shipped OCR timing budget.
- [`test_registration.py`](../tests/test_registration.py): connection loss before/after commit, missed notifications, concurrent `OCR_FAILED` restarts and page boundaries.
- [`test_ml.py`](../tests/test_ml.py): request payloads, malformed/unstorable results, `Retry-After` parsing and retry exhaustion.
- [`test_mock.py`](../tests/test_mock.py): 10-slot enforcement, chat bypass and release on failure/cancellation.
- [`test_chat.py`](../tests/test_chat.py): overlapping sessions, turn tokens, incomplete SSE streams, persistence failures and expired turns.
- [`test_retry.py`](../tests/test_retry.py) and [`test_schema.py`](../tests/test_schema.py): transaction retry and migration/constraint checks.

## MVP boundaries and scaling notes

Out of scope for the MVP (per the [assignment](../take-home-assignment.md)): authentication, authorization, multi-user isolation, encryption, cloud object storage, multi-document sessions and real OCR/embeddings/vector search.

For production scale:
- Move high-rate permit coordination or queueing out of PostgreSQL if polling/connection load dominates, preserving ownership tokens and generation fencing.
- Replace `LocalFileStorage` with an object-store adapter while keeping generation-specific keys and orphan cleanup.
- Scale API replicas behind a load balancer with SSE buffering disabled and proxy timeouts above request budgets.
- Replace the single-process mock with stateless ML workers backed by shared admission control and durable document state.
