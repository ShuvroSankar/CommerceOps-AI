from app.embeddings.embed import store_document


class FakeResult:
    def __init__(self, row=None):
        self.row = row

    def fetchone(self):
        return self.row


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def executemany(self, query, rows):
        self.connection.chunk_insert = (query, list(rows))


class FakeConnection:
    def __init__(self, existing_visibilities=None):
        self.existing_visibilities = list(existing_visibilities or [])
        self.calls = []
        self.document_insert = None
        self.chunk_insert = None

    def execute(self, query, params=None):
        self.calls.append((query, params))

        if "SELECT visibility" in query:
            priority = {"public": 1, "internal": 2, "restricted": 3}
            selected = sorted(
                self.existing_visibilities,
                key=lambda value: priority[value],
                reverse=True,
            )
            row = (selected[0],) if selected else None
            return FakeResult(row)

        if "INSERT INTO documents" in query:
            self.document_insert = (query, params)
            return FakeResult(("test-document-id",))

        return FakeResult()

    def cursor(self):
        return FakeCursor(self)


def make_document():
    return [{
        "document_sha256": "a" * 64,
        "chunk_index": 0,
        "content": "Example document content",
    }]


def store(connection):
    store_document(
        connection,
        "policies/example.txt",
        make_document(),
        [[0.1, 0.2, 0.3]],
    )


def test_new_document_defaults_to_public():
    connection = FakeConnection()
    store(connection)

    query, params = connection.document_insert

    assert "visibility" in query
    assert params[4] == "public"


def test_reindex_preserves_internal_visibility():
    connection = FakeConnection(["internal"])
    store(connection)

    query, params = connection.document_insert

    assert params[4] == "internal"
    assert "visibility = EXCLUDED.visibility" not in query


def test_reindex_preserves_restricted_visibility():
    connection = FakeConnection(["restricted"])
    store(connection)

    query, params = connection.document_insert

    assert params[4] == "restricted"
    assert "visibility = EXCLUDED.visibility" not in query


def test_reindex_selects_most_restrictive_duplicate_visibility():
    connection = FakeConnection(["public", "internal", "restricted"])
    store(connection)

    query, params = connection.document_insert

    assert params[4] == "restricted"
    select_query = next(
        q for q, _ in connection.calls if "SELECT visibility" in q
    )
    assert "WHEN 'restricted' THEN 3" in select_query
    assert "WHEN 'internal' THEN 2" in select_query


def test_internal_wins_over_public_duplicate():
    connection = FakeConnection(["public", "internal"])
    store(connection)

    assert connection.document_insert[1][4] == "internal"


def test_visibility_is_read_before_old_document_is_deleted():
    connection = FakeConnection(["restricted"])
    store(connection)

    select_index = next(
        i for i, (query, _) in enumerate(connection.calls)
        if "SELECT visibility" in query
    )
    delete_index = next(
        i for i, (query, _) in enumerate(connection.calls)
        if "DELETE FROM documents" in query
    )

    assert select_index < delete_index
