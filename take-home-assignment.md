# Adalat AI — Take-Home Assignment

## 1. Product context

Legal professionals upload case documents (contracts, evidence packages, court
rulings) and ask questions about them ("What are the termination clauses?",
"Summarize the key terms"). Each uploaded document goes through a processing
pipeline before it is ready for questions. A document can be shared across
multiple chat sessions, and every session keeps its full question-and-answer
history so the user can pick up where they left off.

The pipeline has three workflows:

1. **Upload + OCR** — synchronous. The upload request blocks until OCR finishes,
   then returns to the client.
2. **Indexing** — starts automatically right after OCR completes, in the
   background. The client is not waiting for it.
3. **Summarization** — starts automatically right after indexing completes,
   also in the background.

Once a document reaches `COMPLETED`, users can chat with it.

Your task is to build the orchestrator layer which interacts with this pipeline.
A user uploads a PDF, the system runs OCR on it, indexes the text, generates a summary, and then lets
the user ask questions about the document and streams back answers.

You DO NOT need to implement the ML services which actually does the OCR, indexing, or summarization.

---

## 2. The ML constraint

The ML service endpoints can process **at most 10 requests at the same time**. If you
send more, it rejects the excess requests with `429 Too Many Requests`. Your service must never cause the ML service to be
overwhelmed, and must still make progress when demand exceeds capacity.

Note: this does not apply for chat sessions.

## 3. What you must build

### 3.1 Endpoints

Base path `/api/v1`. All responses are JSON unless marked as SSE.

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/documents/ocr` | Multipart upload of one PDF. Blocks until OCR completes, then returns. Indexing and summarization continue in the background after the response is sent. |
| `GET` | `/documents/{id}` | Returns the document with its current status, summary, file metadata, and processing error if any. |
| `GET` | `/documents` | Lists documents, newest first, with cursor pagination. |
| `DELETE` | `/documents/{id}` | Deletes the document, its sessions, its messages, and its data on the ML side. |
| `POST` | `/sessions` | Creates a chat session for one document. |
| `POST` | `/sessions/{id}/messages` | Sends the user's question and streams the answer back over SSE. |
| `GET` | `/sessions/{id}/messages` | Returns the stored chat history, oldest first, with cursor pagination. |


The API specification is deliberately kept open. The paths and behaviors above are required; the request and response body shapes are yours to design.

Authentication is out of scope.

### 3.2 The document status machine

Track each document's progress with this status machine.

```
UPLOADING → OCR_IN_PROGRESS → OCR_COMPLETED → INDEXING_IN_PROGRESS → INDEXING_COMPLETED → SUMMARIZING → COMPLETED
     |            |                              |                        |                     |
     v            v                              v                        v                     v
UPLOAD_FAILED  OCR_FAILED                    INDEXING_FAILED          (none)              SUMMARY_FAILED
```

Rules:

- The `POST /documents/ocr` request covers `UPLOADING` through
  `OCR_COMPLETED`, and the caller only gets a response after OCR finishes.
- On `OCR_COMPLETED`, indexing must start without any further client request.
  On `INDEXING_COMPLETED`, summarization must start the same way.
- Each stage records its outcome: the OCR text, the index metadata, and the
  summary are stored when their stage finishes. If a stage fails, store a
  human-readable error and put the document in that stage's failed state.
- A document in a failed state stays queryable. Its status endpoint must show
  the failure and the stored error.

### 3.3 Chat with SSE

`POST /sessions/{id}/messages` requires the session's document to be in state `COMPLETED`; otherwise return `422`. On success, respond with
`Content-Type: text/event-stream` and stream the answer incrementally and signal completion and errors.

You must also store the conversation: the user's question immediately, and the
full assembled answer after the stream completes. The history endpoint must return both,
so a user who reloads the page sees the whole conversation.

### 3.4 Input validation

Reject before calling the ML service, with these status codes:

| Condition | Response |
|-----------|----------|
| File is missing or not a PDF | `400` |
| File larger than 20 MB | `413` |
| More than 100 pages | `422` |
| ML service failure during the synchronous OCR call | `502` (or `504` on timeout) |

## 4. The mock ML service

Feel free to create a mock ML service which implements the OCR, indexing, summarization and the chat messages,
in the API specification you have designed.

The mock is required so everything runs and is testable, but its implementation quality is not graded.

## 5. Design requirements

Think in these areas:
- State tracking and recovery - what if something crashes while indexing? What if the user refreshes the page?
- Concurrency and horizontal scalability.
- Idempotency.

## 6. Testing

One integration test that runs the full pipeline against the
mock. Additionally, the integration test must demonstrate at least one
failure and recovery (an ML error, and a 429), not only the happy path.

## 7. What is out of scope

- Encryption
- Real cloud storage. You may keep the uploaded file on local disk or discard
  it after OCR; either is fine. The mock only needs the bytes once.
- Authentication, authorization, and multi-user behavior.
- Multi-document sessions. One session links to one document, but you can clarify
in your README as to what would you change to support several.
- Real OCR, real embeddings, or a real vector database.

## 8. Deliverables

- A repository we can run with `docker-compose up` (or a single documented
  command). It must start your service, the mock ML service, and any database
  you need.
- A README with: how to run it, your API documentation, the design decisions
  and trade-offs.
- Tests that run with one command.

Use whatever language you are most productive in. Our team writes in Go and Python.
Feel free to choose either or something else you are more comfortable in. But expect
questions around the choice of language and features which might be relevant.

