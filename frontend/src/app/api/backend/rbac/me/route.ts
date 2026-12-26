import { NextResponse } from "next/server";
import {
  BackendRequestError,
  getBackendHeaders,
  getBackendUrl,
} from "@/lib/backend";

export async function GET() {
  try {
    const upstream = await fetch(`${getBackendUrl()}/rbac/me`, {
      method: "GET",
      headers: await getBackendHeaders(),
      cache: "no-store",
      signal: AbortSignal.timeout(15000),
    });

    const data: unknown = await upstream.json().catch(() => null);

    if (!upstream.ok) {
      const detail =
        typeof data === "object" &&
        data !== null &&
        "detail" in data &&
        typeof data.detail === "string"
          ? data.detail
          : "The backend RBAC diagnostic request failed.";

      return NextResponse.json(
        { error: detail },
        { status: upstream.status >= 500 ? 503 : upstream.status },
      );
    }

    if (typeof data !== "object" || data === null || Array.isArray(data)) {
      return NextResponse.json(
        { error: "The backend returned an invalid RBAC diagnostic response." },
        { status: 502 },
      );
    }

    return NextResponse.json(data, {
      headers: { "Cache-Control": "no-store" },
    });
  } catch (error) {
    if (error instanceof BackendRequestError) {
      return NextResponse.json(
        { error: error.message },
        { status: error.status },
      );
    }

    return NextResponse.json(
      { error: "Unable to reach the backend RBAC diagnostic endpoint." },
      { status: 503 },
    );
  }
}
