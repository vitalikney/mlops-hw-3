CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS domain;
CREATE SCHEMA IF NOT EXISTS assistant;

CREATE TABLE IF NOT EXISTS domain.accounts (
    tenant_id text PRIMARY KEY,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib integer NOT NULL,
    storage_limit_gib integer NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.identities (
    user_id text PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES domain.accounts,
    role text NOT NULL CHECK (role IN ('user', 'operator'))
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    service_id text NOT NULL,
    region text NOT NULL,
    status text NOT NULL,
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS domain.tickets (
    ticket_id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES domain.identities,
    tenant_id text NOT NULL REFERENCES domain.accounts,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    status text NOT NULL
);

CREATE TABLE IF NOT EXISTS assistant.documents (
    document_id text NOT NULL,
    version integer NOT NULL,
    title text NOT NULL,
    content text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id text,
    status text NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind text NOT NULL,
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public') = (tenant_id IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS documents_one_current_version
    ON assistant.documents (document_id) WHERE status = 'current';

CREATE TABLE IF NOT EXISTS assistant.document_chunks (
    document_id text NOT NULL,
    version integer NOT NULL,
    index_version text NOT NULL,
    chunk_id integer NOT NULL,
    content text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (document_id, version, index_version, chunk_id),
    FOREIGN KEY (document_id, version) REFERENCES assistant.documents
);

CREATE TABLE IF NOT EXISTS assistant.dialogues (
    dialogue_id uuid PRIMARY KEY,
    user_id text NOT NULL REFERENCES domain.identities,
    tenant_id text NOT NULL REFERENCES domain.accounts,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS assistant.turns (
    request_id uuid PRIMARY KEY,
    dialogue_id uuid NOT NULL REFERENCES assistant.dialogues,
    question text NOT NULL,
    answer text,
    state text NOT NULL CHECK (state IN ('running', 'completed', 'failed', 'cancelled')),
    config_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    finished_at timestamptz
);

CREATE UNIQUE INDEX IF NOT EXISTS dialogue_one_running_turn
    ON assistant.turns (dialogue_id) WHERE state = 'running';

ALTER TABLE assistant.turns ADD COLUMN IF NOT EXISTS used_memory boolean NOT NULL DEFAULT false;
ALTER TABLE assistant.turns ADD COLUMN IF NOT EXISTS idempotency_key text;

CREATE UNIQUE INDEX IF NOT EXISTS dialogue_turn_key
    ON assistant.turns (dialogue_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS assistant.memory_facts (
    fact_id uuid PRIMARY KEY,
    user_id text NOT NULL REFERENCES domain.identities,
    tenant_id text NOT NULL REFERENCES domain.accounts,
    memory_key text NOT NULL,
    value text,
    version integer NOT NULL CHECK (version > 0),
    deleted_at timestamptz,
    UNIQUE (tenant_id, user_id, memory_key),
    CHECK ((deleted_at IS NULL) = (value IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS assistant.memory_vectors (
    fact_id uuid NOT NULL REFERENCES assistant.memory_facts,
    version integer NOT NULL,
    index_version text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (fact_id, version, index_version)
);

CREATE SEQUENCE IF NOT EXISTS domain.ticket_numbers START WITH 1000;

CREATE TABLE IF NOT EXISTS domain.ticket_creations (
    tenant_id text NOT NULL REFERENCES domain.accounts,
    user_id text NOT NULL REFERENCES domain.identities,
    proposal_id uuid NOT NULL,
    draft_hash text NOT NULL,
    ticket_id text NOT NULL REFERENCES domain.tickets,
    PRIMARY KEY (tenant_id, user_id, proposal_id)
);

CREATE TABLE IF NOT EXISTS assistant.ticket_proposals (
    proposal_id uuid PRIMARY KEY,
    dialogue_id uuid NOT NULL REFERENCES assistant.dialogues,
    draft jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('pending', 'superseded', 'approved', 'created')),
    created_at timestamptz NOT NULL DEFAULT now(),
    ticket_id text,
    CHECK ((state = 'created') = (ticket_id IS NOT NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS dialogue_one_pending_proposal
    ON assistant.ticket_proposals (dialogue_id) WHERE state = 'pending';

CREATE TABLE IF NOT EXISTS assistant.ticket_confirmations (
    tenant_id text NOT NULL REFERENCES domain.accounts,
    user_id text NOT NULL REFERENCES domain.identities,
    idempotency_key text NOT NULL,
    proposal_id uuid NOT NULL REFERENCES assistant.ticket_proposals,
    PRIMARY KEY (tenant_id, user_id, idempotency_key)
);
