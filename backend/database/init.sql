
-- Enable vector operations
CREATE EXTENSION IF NOT EXISTS vector;

-- Uploaded documents
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    filename VARCHAR(255) NOT NULL,
    content_type VARCHAR(100),

    sha256 CHAR(64) UNIQUE,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    visibility TEXT NOT NULL DEFAULT 'public'
        CHECK (visibility IN ('public', 'internal', 'restricted')),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Extracted document chunks
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_id UUID NOT NULL
        REFERENCES documents(id)
        ON DELETE CASCADE,

    chunk_index INTEGER NOT NULL,

    content TEXT NOT NULL,

    search_vector TSVECTOR GENERATED ALWAYS AS (
	 to_tsvector('english', COALESCE(content, ''))
    ) STORED,
    embedding VECTOR(384),

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(document_id, chunk_index)
);

-- Document lookup
CREATE INDEX IF NOT EXISTS idx_documents_sha256
    ON documents(sha256);

-- Chunk lookup by document
CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON document_chunks(document_id);

-- Metadata filtering
CREATE INDEX IF NOT EXISTS idx_chunks_metadata
    ON document_chunks USING GIN(metadata);

-- Full-text keyword search
CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
    ON document_chunks USING GIN(search_vector);

-- Approximate nearest-neighbour search (cosine distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Document visibility lookup
CREATE INDEX IF NOT EXISTS idx_documents_visibility ON documents(visibility);
