"""Durable documents, conversation turns, queue and permit slots."""

from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.execute("""
    CREATE TABLE documents (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        filename text NOT NULL, storage_key text, content_hash text NOT NULL,
        size_bytes bigint NOT NULL, page_count integer NOT NULL,
        status text NOT NULL DEFAULT 'UPLOADING' CHECK (status IN (
            'UPLOADING','UPLOAD_FAILED','OCR_IN_PROGRESS','OCR_COMPLETED','OCR_FAILED',
            'INDEXING_IN_PROGRESS','INDEXING_COMPLETED','INDEXING_FAILED','SUMMARIZING',
            'COMPLETED','SUMMARY_FAILED')),
        attempt_generation integer NOT NULL DEFAULT 1,
        ocr_text text, index_metadata jsonb, summary text, error text,
        is_deleting boolean NOT NULL DEFAULT false,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
    )""")
    op.execute(
        "CREATE UNIQUE INDEX live_content ON documents(content_hash) WHERE NOT is_deleting AND status != 'UPLOAD_FAILED'"
    )
    op.execute(
        "CREATE INDEX document_pages ON documents(created_at DESC,id DESC) WHERE NOT is_deleting"
    )
    op.execute("""
    CREATE TABLE sessions (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        document_id uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
        active_turn_token uuid, active_turn_expires_at timestamptz,
        created_at timestamptz NOT NULL DEFAULT now()
    )""")
    op.execute("CREATE INDEX document_sessions ON sessions(document_id)")
    op.execute("""
    CREATE TABLE messages (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        session_id uuid NOT NULL REFERENCES sessions ON DELETE CASCADE,
        role text NOT NULL CHECK (role IN ('user','assistant')),
        content text NOT NULL, sequence_number bigint NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE(session_id,sequence_number)
    )""")
    op.execute("""
    CREATE TABLE jobs (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        document_id uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
        job_type text NOT NULL CHECK(job_type IN ('OCR','INDEX','SUMMARIZE','DELETE_DOCUMENT')),
        status text NOT NULL DEFAULT 'PENDING' CHECK(status IN
            ('PENDING','IN_PROGRESS','COMPLETED','FAILED','CANCELLED')),
        claim_token uuid, last_heartbeat_at timestamptz,
        retry_count integer NOT NULL DEFAULT 0, max_retries integer NOT NULL,
        rate_count integer NOT NULL DEFAULT 0,
        available_at timestamptz NOT NULL DEFAULT now(), deadline_at timestamptz, last_error text,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
        CHECK ((job_type='DELETE_DOCUMENT') = (deadline_at IS NULL))
    )""")
    op.execute(
        "CREATE UNIQUE INDEX active_jobs ON jobs(document_id,job_type) WHERE status IN ('PENDING','IN_PROGRESS')"
    )
    op.execute("CREATE INDEX polling ON jobs(status,available_at,created_at)")
    op.execute("CREATE INDEX document_jobs ON jobs(document_id)")
    op.execute("""
    CREATE TABLE ml_permits (
        slot_id integer PRIMARY KEY CHECK (slot_id BETWEEN 0 AND 9),
        slot_epoch bigint NOT NULL DEFAULT 0, owner_token uuid, job_type text,
        acquired_at timestamptz, expires_at timestamptz, cooldown_until timestamptz
    )""")
    op.execute("INSERT INTO ml_permits(slot_id) SELECT generate_series(0,9)")


def downgrade():
    op.execute("DROP TABLE messages,sessions,jobs,documents,ml_permits")
