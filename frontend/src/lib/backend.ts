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


export function getBackendHeaders(): Record<string, string> {
  const apiKey = process.env.API_KEY?.trim();

  if (!apiKey) {
    throw new Error("API_KEY must be configured for backend requests.");
  }

  return { "X-API-Key": apiKey };
}
