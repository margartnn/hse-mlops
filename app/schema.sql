CREATE TABLE IF NOT EXISTS accounts (
    tenant_id text PRIMARY KEY,
    payload jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS statuses (
    service_id text,
    region text,
    payload jsonb NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    payload jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS dialogues (
    id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL
);

CREATE TABLE IF NOT EXISTS requests (
    id uuid PRIMARY KEY,
    dialogue_id uuid NOT NULL REFERENCES dialogues,
    idem text NOT NULL,
    digest text NOT NULL,
    state text NOT NULL,
    config text NOT NULL,
    trace_id text,
    metrics jsonb,
    audit jsonb,
    answer text,
    UNIQUE (dialogue_id, idem)
);

CREATE TABLE IF NOT EXISTS messages (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dialogue_id uuid NOT NULL REFERENCES dialogues,
    request_id uuid NOT NULL REFERENCES requests,
    role text NOT NULL,
    content text NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    id uuid PRIMARY KEY,
    dialogue_id uuid NOT NULL REFERENCES dialogues,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    digest text NOT NULL,
    payload jsonb NOT NULL,
    state text NOT NULL,
    ticket_id text REFERENCES tickets
);

CREATE UNIQUE INDEX IF NOT EXISTS one_pending
ON proposals (dialogue_id)
WHERE state = 'pending';

CREATE TABLE IF NOT EXISTS confirmations (
    tenant_id text,
    user_id text,
    idem text,
    proposal_id uuid REFERENCES proposals,
    digest text NOT NULL,
    PRIMARY KEY (tenant_id, user_id, idem)
);

CREATE TABLE IF NOT EXISTS chunks (
    document_id text,
    version integer,
    chunk_id integer,
    title text NOT NULL,
    text text NOT NULL,
    embedding public.vector(384) NOT NULL,
    status text NOT NULL,
    scope text NOT NULL,
    tenant_id text,
    source_kind text NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id)
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    key text NOT NULL,
    text text NOT NULL,
    embedding public.vector(384),
    version integer NOT NULL,
    deleted boolean NOT NULL,
    UNIQUE (tenant_id, user_id, key)
);
