export class BackendRequestError extends Error {
  constructor(message: string, public readonly status: 401 | 503) {
    super(message);
    this.name = "BackendRequestError";
  }
}

export function getBackendUrl(): string {
  const configuredUrl = process.env.BACKEND_URL?.trim();

  if (!configuredUrl) {
    if (process.env.NODE_ENV === "production") {
      throw new Error("BACKEND_URL must be configured in production.");
    }

    return ["http:", "", "127.0.0.1:8000"].join("/");
  }

  let normalizedUrl = configuredUrl;

  while (normalizedUrl.endsWith("/")) {
    normalizedUrl = normalizedUrl.slice(0, -1);
  }

  return normalizedUrl;
}


export async function getBackendHeaders(): Promise<Record<string, string>> {
  const apiKey = process.env.API_KEY?.trim();

  if (!apiKey) {
    throw new BackendRequestError("Backend authentication is not configured.", 503);
  }

  const headers: Record<string, string> = { "X-API-Key": apiKey };

  const { cookies } = await import("next/headers");
  const { DEMO_COOKIE_NAME, verifyDemoToken } = await import("@/lib/demo-auth");

  const jar = await cookies();
  const token = jar.get(DEMO_COOKIE_NAME)?.value;

  // A missing token means Viewer. A supplied invalid token fails closed.
  if (token !== undefined) {
    try {
      verifyDemoToken(token);
    } catch {
      const secret = process.env.DEMO_TOKEN_SECRET;

      if (!secret || Buffer.byteLength(secret, "utf8") < 32) {
        throw new BackendRequestError(
          "Demo role authentication is not configured.",
          503,
        );
      }

      throw new BackendRequestError(
        "The demo role session is invalid or has expired. Select a role again.",
        401,
      );
    }

    headers["X-Demo-Token"] = token;
  }

  return headers;
}
