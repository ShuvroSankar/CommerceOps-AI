-- Run explicitly against the intended database. The patch script does not execute this.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS visibility TEXT NOT NULL DEFAULT 'public';
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'documents_visibility_check'
          AND conrelid = 'documents'::regclass
    ) THEN
        ALTER TABLE documents ADD CONSTRAINT documents_visibility_check
            CHECK (visibility IN ('public', 'internal', 'restricted'));
    END IF;
END
$$;
CREATE INDEX IF NOT EXISTS idx_documents_visibility ON documents(visibility);
