-- Add automatically maintained full-text search vector
ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
GENERATED ALWAYS AS (
    to_tsvector('english', COALESCE(content, ''))
) STORED;

-- Index for efficient keyword retrieval
CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
ON document_chunks USING GIN(search_vector);
