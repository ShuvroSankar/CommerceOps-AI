"use client";

import { useEffect, useMemo, useState } from "react";
import { Chip } from "@/components/Chip";
import { searchDocuments } from "@/lib/api";
import type { SearchResult } from "@/lib/api";

interface DocumentRecord {
  filename: string;
  content_type: string;
  visibility: "public" | "internal" | "restricted";
  chunk_count: number;
  created_at: string | null;
  embedding_model: string | null;
  status: "indexed";
}

interface Inventory {
  total_documents: number;
  total_chunks: number;
  documents: DocumentRecord[];
}

export default function Knowledge() {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [query, setQuery] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();

    async function loadInventory() {
      try {
        setLoading(true);
        setError("");

        const response = await fetch("/api/backend/documents", {
          cache: "no-store",
          signal: controller.signal,
        });

        const data: unknown = await response.json();

        if (!response.ok) {
          const message =
            typeof data === "object" &&
            data !== null &&
            "error" in data &&
            typeof data.error === "string"
              ? data.error
              : "Unable to load the document inventory.";
          throw new Error(message);
        }

        if (
          typeof data !== "object" ||
          data === null ||
          !("documents" in data) ||
          !Array.isArray(data.documents) ||
          !("total_documents" in data) ||
          typeof data.total_documents !== "number" ||
          !("total_chunks" in data) ||
          typeof data.total_chunks !== "number"
        ) {
          throw new Error("The document inventory response is invalid.");
        }

        setInventory(data as Inventory);
      } catch (err) {
        if (err instanceof Error && err.name === "AbortError") return;
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load the document inventory.",
        );
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }

    loadInventory();
    return () => controller.abort();
  }, []);

  const rows = useMemo(() => {
    const documents = inventory?.documents ?? [];
    const term = query.trim().toLowerCase();

    if (!term) return documents;

    return documents.filter((document) =>
      `${document.filename} ${document.content_type} ${document.embedding_model ?? ""}`
        .toLowerCase()
        .includes(term),
    );
  }, [inventory, query]);

  async function runSearch(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const q = searchQuery.trim();
    if (!q || searching) return;

    setSearching(true);
    setSearchError("");
    setResults([]);

    try {
      const response = await searchDocuments(q, 5);
      setResults(response.results);
    } catch (err) {
      setSearchError(
        err instanceof Error ? err.message : "Unable to search the documents.",
      );
    } finally {
      setSearching(false);
    }
  }

  function formatDate(value: string | null) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "—";

    return new Intl.DateTimeFormat("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
    }).format(date);
  }

  return (
    <>
      <h1>Knowledge base</h1>
      <p className="sub">
        Search indexed documents using semantic retrieval and inspect the
        passages returned by the vector database.
      </p>

      <div className="card pad">
        <h3>Semantic document search</h3>
        <p className="mute">
          Search by meaning rather than exact filename or keyword. Results are
          retrieved passages, not AI-generated answers.
        </p>

        <form className="tools" onSubmit={runSearch}>
          <input
            aria-label="Semantic search query"
            placeholder="e.g. How long does shipping take outside Dhaka?"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            maxLength={500}
          />
          <button className="pri" type="submit" disabled={searching || !searchQuery.trim()}>
            {searching ? "Searching…" : "Search documents"}
          </button>
        </form>

        {searchError && (
          <div role="alert">
            <Chip tone="bad">Search unavailable</Chip>
            <p>{searchError}</p>
          </div>
        )}

        {searching && (
          <p className="mute" role="status">Retrieving relevant passages…</p>
        )}

        {!searching && results.length > 0 && (
          <div>
            <p className="mute">
              Retrieved {results.length} matching passages for:{" "}
              <b>{searchQuery.trim()}</b>
            </p>

            {results.map((result, index) => (
              <div className="card pad" key={`${result.source}-${result.chunk_index}`}>
                <div className="row">
                  <b>{result.source}</b>
                  <Chip tone="ok">
                    Similarity: {(result.score * 100).toFixed(1)}%
                  </Chip>
                </div>
                <p className="mute">
                  {result.section || "Unlabelled section"} · Chunk{" "}
                  {result.chunk_index} · Rank {index + 1}
                </p>
                <p style={{ whiteSpace: "pre-wrap" }}>{result.content}</p>
              </div>
            ))}
          </div>
        )}

        {!searching && !searchError && searchQuery.trim() && results.length === 0 && (
          <p className="mute">
            No passages were returned. Try a different query.
          </p>
        )}
      </div>

      <div className="strip">
        <div>
          <div className="mute">Indexed documents</div>
          <h2>{loading ? "—" : inventory?.total_documents ?? "—"}</h2>
        </div>
        <div>
          <div className="mute">Total chunks</div>
          <h2>{loading ? "—" : inventory?.total_chunks ?? "—"}</h2>
        </div>
      </div>

      <div className="tools">
        <input
          aria-label="Filter documents"
          placeholder="Filter filename, type, or embedding model"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>

      {loading && (
        <div className="card pad mute" role="status">
          Loading document inventory…
        </div>
      )}

      {!loading && error && (
        <div className="card pad" role="alert">
          <Chip tone="bad">Inventory unavailable</Chip>
          <p>{error}</p>
          <button type="button" onClick={() => window.location.reload()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && inventory && (
        <>
          <div className="card pad scroll">
            <table>
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Type</th>
                  <th>Visibility</th>
                  <th>Status</th>
                  <th className="num">Chunks</th>
                  <th>Indexed</th>
                </tr>
              </thead>
              <tbody>
                {rows.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="mute">
                      {inventory.documents.length === 0
                        ? "No documents have been indexed yet."
                        : "No documents match your search."}
                    </td>
                  </tr>
                ) : (
                  rows.map((document) => (
                    <tr key={document.filename}>
                      <td><b>{document.filename}</b></td>
                      <td>{document.content_type}</td>
                      <td>
                        <Chip
                          tone={
                            document.visibility === "restricted"
                              ? "bad"
                              : document.visibility === "internal"
                                ? "warn"
                                : "mute"
                          }
                        >
                          {document.visibility}
                        </Chip>
                      </td>
                      <td><Chip tone="ok">Indexed</Chip></td>
                      <td className="num">{document.chunk_count}</td>
                      <td>{formatDate(document.created_at)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div className="card pad">
            <h3>Embedding configuration</h3>
            <p className="mute">
              {inventory.documents.find((document) => document.embedding_model)
                ?.embedding_model ?? "Not reported by the backend"}
            </p>
            <p className="mute">
              Inventory is read from the document database. Document uploads
              and deletion are not available in this interface yet.
            </p>
          </div>
        </>
      )}
    </>
  );
}
