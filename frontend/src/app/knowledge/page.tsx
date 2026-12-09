"use client";

import { useEffect, useMemo, useState } from "react";
import { Chip } from "@/components/Chip";

interface DocumentRecord {
  filename: string;
  content_type: string;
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
        Indexed documents and the chunks available to the retrieval system.
      </p>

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
          aria-label="Search documents"
          placeholder="Search filename, type, or embedding model"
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
          <button
            type="button"
            onClick={() => window.location.reload()}
          >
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
                  <th>Status</th>
                  <th className="num">Chunks</th>
                  <th>Indexed</th>
                </tr>
              </thead>
              <tbody>
                {rows.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="mute">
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
