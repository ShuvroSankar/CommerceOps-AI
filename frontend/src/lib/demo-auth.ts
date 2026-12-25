import "server-only";

import { createHmac, timingSafeEqual } from "node:crypto";

export const DEMO_COOKIE_NAME = "commerceops_demo_role";
export const DEMO_TOKEN_TTL_SECONDS = 900;

export const DEMO_ROLES = [
  "viewer",
  "support_agent",
  "analyst",
  "admin",
] as const;

export type DemoRole = (typeof DEMO_ROLES)[number];

export const ROLE_PERMISSIONS: Record<DemoRole, string[]> = {
  viewer: ["documents:search"],
  support_agent: ["documents:search", "chat:ask"],
  analyst: ["documents:search", "chat:ask", "analytics:view"],
  admin: [
    "documents:search",
    "chat:ask",
    "analytics:view",
    "documents:restricted",
    "documents:manage",
  ],
};

const ISSUER = "commerceops-demo";
const TOKEN_VERSION = 1;

function getSecret(): Buffer {
  const value = process.env.DEMO_TOKEN_SECRET ?? "";
  const secret = Buffer.from(value, "utf8");

  if (secret.length < 32) {
    throw new Error(
      "DEMO_TOKEN_SECRET must contain at least 32 UTF-8 bytes.",
    );
  }

  return secret;
}

function encode(value: Buffer): string {
  return value.toString("base64url");
}

function decode(value: string): Buffer {
  if (!value || !/^[A-Za-z0-9_-]+$/.test(value)) {
    throw new Error("Invalid base64url segment.");
  }

  const decoded = Buffer.from(value, "base64url");

  if (encode(decoded) !== value) {
    throw new Error("Non-canonical base64url segment.");
  }

  return decoded;
}

export function isDemoRole(value: unknown): value is DemoRole {
  return (
    typeof value === "string" &&
    DEMO_ROLES.includes(value as DemoRole)
  );
}

export function signDemoToken(
  role: DemoRole,
  now = Math.floor(Date.now() / 1000),
): string {
  if (!isDemoRole(role) || !Number.isSafeInteger(now)) {
    throw new Error("Invalid demo token input.");
  }

  const payload = {
    iss: ISSUER,
    ver: TOKEN_VERSION,
    role,
    iat: now,
    exp: now + DEMO_TOKEN_TTL_SECONDS,
  };

  const segment = encode(
    Buffer.from(JSON.stringify(payload), "utf8"),
  );

  const signature = createHmac("sha256", getSecret())
    .update(segment, "ascii")
    .digest();

  return `${segment}.${encode(signature)}`;
}

export function verifyDemoToken(
  token: string,
  now = Math.floor(Date.now() / 1000),
): { role: DemoRole; exp: number } {
  if (
    typeof token !== "string" ||
    token.length > 4096 ||
    token.split(".").length !== 2
  ) {
    throw new Error("Invalid demo role token.");
  }

  const [payloadSegment, signatureSegment] = token.split(".");
  const suppliedSignature = decode(signatureSegment);

  const expectedSignature = createHmac("sha256", getSecret())
    .update(payloadSegment, "ascii")
    .digest();

  if (
    suppliedSignature.length !== expectedSignature.length ||
    !timingSafeEqual(suppliedSignature, expectedSignature)
  ) {
    throw new Error("Invalid demo role signature.");
  }

  const payload: unknown = JSON.parse(
    decode(payloadSegment).toString("utf8"),
  );

  if (
    typeof payload !== "object" ||
    payload === null ||
    Array.isArray(payload)
  ) {
    throw new Error("Invalid demo token payload.");
  }

  const p = payload as Record<string, unknown>;
  const keys = Object.keys(p).sort().join(",");

  if (
    keys !== "exp,iat,iss,role,ver" ||
    p.iss !== ISSUER ||
    p.ver !== TOKEN_VERSION ||
    !isDemoRole(p.role) ||
    typeof p.iat !== "number" ||
    !Number.isSafeInteger(p.iat) ||
    typeof p.exp !== "number" ||
    !Number.isSafeInteger(p.exp) ||
    p.iat > now + 30 ||
    p.exp <= now ||
    p.exp <= p.iat ||
    p.exp - p.iat > DEMO_TOKEN_TTL_SECONDS
  ) {
    throw new Error("Expired or invalid demo role token.");
  }

  return { role: p.role, exp: p.exp };
}
