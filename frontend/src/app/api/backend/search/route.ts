import { NextResponse } from "next/server";
import { BackendRequestError, getBackendHeaders, getBackendUrl } from "@/lib/backend";

export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const q = params.get("q")?.trim() ?? "";
  const rawK = params.get("k") ?? "5";
  const k = Number(rawK);

  if (q.length < 1 || q.length > 500) {
    return NextResponse.json(
      { error: "Search query must contain between 1 and 500 characters." },
      { status: 400 },
    );
  }

  if (!Number.isInteger(k) || k < 1 || k > 20) {
    return NextResponse.json(
      { error: "Invalid retrieval limit." },
      { status: 400 },
    );
  }

  try {
    const backendUrl = getBackendUrl();
    const upstream = await fetch(
      `${backendUrl}/search?q=${encodeURIComponent(q)}&k=${k}`,
      {
        method: "GET",
        headers: await getBackendHeaders(),
        cache: "no-store",
        signal: AbortSignal.timeout(30000),
      },
    );

    if (!upstream.ok) {
      return NextResponse.json(
        { error: "The retrieval service is temporarily unavailable." },
        { status: upstream.status >= 500 ? 503 : upstream.status },
      );
    }

    const data: unknown = await upstream.json();

    if (
      typeof data !== "object" ||
      data === null ||
      !("results" in data) ||
      !Array.isArray(data.results)
    ) {
      return NextResponse.json(
        { error: "The retrieval service returned an invalid response." },
        { status: 502 },
      );
    }

    const results = data.results.map((item: unknown) => {
      if (
        typeof item !== "object" ||
        item === null ||
        !("source" in item) ||
        typeof item.source !== "string" ||
        !("content" in item) ||
        typeof item.content !== "string" ||
        !("chunk_index" in item) ||
        typeof item.chunk_index !== "number" ||
        !Number.isInteger(item.chunk_index) ||
        !("score" in item) ||
        typeof item.score !== "number" ||
        !Number.isFinite(item.score)
      ) {
        return null;
      }

      return {
        source: item.source,
        chunk_index: item.chunk_index,
        section:
          "section" in item &&
          (typeof item.section === "string" || item.section === null)
            ? item.section
            : null,
        content: item.content,
        score: item.score,
      };
    });

    if (results.some((item) => item === null)) {
      return NextResponse.json(
        { error: "The retrieval service returned an invalid result record." },
        { status: 502 },
      );
    }

    return NextResponse.json({ query: q, k, results });
  } catch (error) {
    if (error instanceof BackendRequestError) {
      return NextResponse.json(
        { error: error.message },
        { status: error.status },
      );
    }

    return NextResponse.json(
      { error: "Unable to reach the retrieval service." },
      { status: 503 },
    );
  }
}
