import { NextResponse } from "next/server";
import { cookies } from "next/headers";

import {
  DEMO_COOKIE_NAME,
  DEMO_TOKEN_TTL_SECONDS,
  ROLE_PERMISSIONS,
  isDemoRole,
  signDemoToken,
  verifyDemoToken,
} from "@/lib/demo-auth";

export const dynamic = "force-dynamic";

function roleResponse(role: "viewer" | "support_agent" | "analyst" | "admin") {
  return {
    role,
    permissions: ROLE_PERMISSIONS[role],
    is_demo: true,
    notice: "Demo role selection is not authentication.",
  };
}

export async function GET() {
  try {
    const jar = await cookies();
    const token = jar.get(DEMO_COOKIE_NAME)?.value;

    if (token === undefined) {
      return NextResponse.json(roleResponse("viewer"));
    }

    const verified = verifyDemoToken(token);

    return NextResponse.json({
      ...roleResponse(verified.role),
      expires_at: verified.exp,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "";
    const configurationError = message.includes("DEMO_TOKEN_SECRET");

    return NextResponse.json(
      {
        error: configurationError
          ? "Demo role verification is not configured correctly."
          : "Demo role token is invalid or expired. Select a role again.",
      },
      { status: configurationError ? 503 : 401 },
    );
  }
}

export async function POST(request: Request) {
  // Prevent cross-origin role changes.
  const origin = request.headers.get("origin");
  let validOrigin = false;

  try {
    validOrigin = origin !== null && origin.length > 0 && new URL(origin).origin === new URL(request.url).origin;
  } catch {
    validOrigin = false;
  }

  if (!validOrigin) {
    return NextResponse.json(
      { error: "Cross-origin role changes are not allowed." },
      { status: 403 },
    );
  }

  let body: unknown;

  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Invalid JSON request." },
      { status: 400 },
    );
  }

  if (
    typeof body !== "object" ||
    body === null ||
    !("role" in body) ||
    !isDemoRole(body.role)
  ) {
    return NextResponse.json(
      { error: "Choose a valid demo role." },
      { status: 400 },
    );
  }

  try {
    const token = signDemoToken(body.role);
    const jar = await cookies();

    jar.set(DEMO_COOKIE_NAME, token, {
      httpOnly: true,
      secure: process.env.NODE_ENV === "production",
      sameSite: "strict",
      path: "/",
      maxAge: DEMO_TOKEN_TTL_SECONDS,
    });

    return NextResponse.json(roleResponse(body.role));
  } catch {
    return NextResponse.json(
      { error: "Demo role signing is not configured correctly." },
      { status: 503 },
    );
  }
}
