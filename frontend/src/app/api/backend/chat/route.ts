import { NextResponse } from "next/server";
import { BackendRequestError, getBackendHeaders, getBackendUrl } from "@/lib/backend";

export async function POST(request: Request) {
  let body: unknown;

  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON request." }, { status: 400 });
  }

  if (
    typeof body !== "object" ||
    body === null ||
    !("question" in body) ||
    typeof body.question !== "string"
  ) {
    return NextResponse.json({ error: "A question is required." }, { status: 400 });
  }

  const question = body.question.trim();

  if (question.length < 1 || question.length > 1000) {
    return NextResponse.json(
      { error: "Question must contain between 1 and 1000 characters." },
      { status: 400 },
    );
  }

  const requestedK =
    "k" in body && typeof body.k === "number" ? body.k : 5;

  if (!Number.isInteger(requestedK) || requestedK < 1 || requestedK > 20) {
    return NextResponse.json({ error: "Invalid retrieval limit." }, { status: 400 });
  }

  try {
    const backendUrl = getBackendUrl();
    const upstream = await fetch(`${backendUrl}/chat`, {
      method: "POST",
      headers: { ...await getBackendHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ question, k: requestedK }),
      cache: "no-store",
      signal: AbortSignal.timeout(60000),
    });

    if (!upstream.ok) {
      return NextResponse.json(
        { error: upstream.status >= 500
            ? "The chat service is temporarily unavailable."
            : "The chat request could not be processed." },
        { status: upstream.status >= 500 ? 503 : upstream.status },
      );
    }

    const data: unknown = await upstream.json();

    if (
      typeof data !== "object" ||
      data === null ||
      !("answer" in data) ||
      typeof data.answer !== "string" ||
      !("sources" in data) ||
      !Array.isArray(data.sources)
    ) {
      return NextResponse.json(
        { error: "The chat service returned an invalid response." },
        { status: 502 },
      );
    }

    const sources = data.sources.map((source: unknown) => {
      if (typeof source !== "object" || source === null || !("source" in source)) {
        return null;
      }

      return {
        source: typeof source.source === "string" ? source.source : "Unknown source",
        section:
          "section" in source &&
          (typeof source.section === "string" || source.section === null)
            ? source.section
            : null,
        score:
          "score" in source && typeof source.score === "number"
            ? source.score
            : undefined,
      };
    }).filter(Boolean);

    return NextResponse.json({
      question,
      answer: data.answer,
      sources,
    });
  } catch (error) {
    if (error instanceof BackendRequestError) {
      return NextResponse.json(
        { error: error.message },
        { status: error.status },
      );
    }

    return NextResponse.json(
      { error: "Unable to reach the chat service. Check that the backend is running." },
      { status: 503 },
    );
  }
}
