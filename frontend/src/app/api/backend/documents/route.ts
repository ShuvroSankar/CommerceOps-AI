import { NextResponse } from "next/server";
import { BackendRequestError, getBackendHeaders, getBackendUrl } from "@/lib/backend";

export async function GET() {
  try {
    const backendUrl = getBackendUrl();
    const upstream = await fetch(
      `${backendUrl}/documents`,
      {
        method: "GET",
        headers: await getBackendHeaders(),
        cache: "no-store",
        signal: AbortSignal.timeout(15000),
      },
    );

    if (!upstream.ok) {
      return NextResponse.json(
        { error: "The document inventory service is temporarily unavailable." },
        { status: upstream.status >= 500 ? 503 : upstream.status },
      );
    }

    const data: unknown = await upstream.json();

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
      return NextResponse.json(
        { error: "The document service returned an invalid response." },
        { status: 502 },
      );
    }

    const documents = data.documents.map((item: unknown) => {
      if (
        typeof item !== "object" ||
        item === null ||
        !("filename" in item) ||
        typeof item.filename !== "string" ||
        !("content_type" in item) ||
        typeof item.content_type !== "string" ||
        !("visibility" in item) ||
        (item.visibility !== "public" &&
          item.visibility !== "internal" &&
          item.visibility !== "restricted") ||
        !("chunk_count" in item) ||
        typeof item.chunk_count !== "number" ||
        !("status" in item) ||
        item.status !== "indexed"
      ) {
        return null;
      }

      return {
        filename: item.filename,
        content_type: item.content_type,
        visibility: item.visibility,
        chunk_count: item.chunk_count,
        created_at:
          "created_at" in item &&
          (typeof item.created_at === "string" || item.created_at === null)
            ? item.created_at
            : null,
        embedding_model:
          "embedding_model" in item &&
          (typeof item.embedding_model === "string" ||
            item.embedding_model === null)
            ? item.embedding_model
            : null,
        status: "indexed" as const,
      };
    });

    if (documents.some((item) => item === null)) {
      return NextResponse.json(
        { error: "The document service returned an invalid document record." },
        { status: 502 },
      );
    }

    return NextResponse.json({
      total_documents: data.total_documents,
      total_chunks: data.total_chunks,
      documents,
    });
  } catch (error) {
    if (error instanceof BackendRequestError) {
      return NextResponse.json(
        { error: error.message },
        { status: error.status },
      );
    }

    return NextResponse.json(
      { error: "Unable to reach the document service. Check that the backend is running." },
      { status: 503 },
    );
  }
}
