import { cookies } from "next/headers";
import { NextRequest, NextResponse } from "next/server";

import {
  SESSION_COOKIE,
  downstreamHeaders,
  endsSession,
  errorBody,
  expectedOrigin,
  isAllowed,
  isResearchPath,
  issuesSession,
  sameOrigin,
  sessionCookie,
  stripToken,
  upstreamHeaders,
} from "@/lib/bff";

export const dynamic = "force-dynamic";

const API_BASE_URL = (process.env.API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const TIMEOUT_MS = Number(process.env.API_TIMEOUT_MS ?? 15000);

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path: segments } = await context.params;
  const path = segments.join("/");
  const method = request.method;
  const correlationId = request.headers.get("x-correlation-id");

  if (!isAllowed(method, path)) {
    return NextResponse.json(errorBody("not_found", "Requested resource was not found", correlationId), {
      status: 404,
    });
  }

  const origin = expectedOrigin(process.env.WEB_ORIGIN, request.url, {
    host: request.headers.get("x-forwarded-host"),
    proto: request.headers.get("x-forwarded-proto"),
  });
  const headers = { origin: request.headers.get("origin"), referer: request.headers.get("referer") };
  if (!sameOrigin(method, headers, origin)) {
    return NextResponse.json(errorBody("forbidden", "Cross-origin request was rejected", correlationId), {
      status: 403,
    });
  }

  const jar = await cookies();
  const token = jar.get(SESSION_COOKIE)?.value;
  const body = method === "GET" ? undefined : await request.arrayBuffer();

  let upstream: Response;
  try {
    if (isResearchPath(path)) {
      const session = token
        ? await fetch(`${API_BASE_URL}/me`, {
            headers: upstreamHeaders(request.headers, token),
            cache: "no-store",
            signal: AbortSignal.timeout(5000),
          })
        : null;
      if (!session || session.status === 401) {
        return NextResponse.json(errorBody("unauthorized", "Sign in to use research", correlationId), {
          status: 401,
          headers: { "cache-control": "no-store" },
        });
      }
      if (!session.ok) throw new Error("Research session could not be verified");
    }

    upstream = await fetch(`${API_BASE_URL}/${path}${request.nextUrl.search}`, {
      method,
      headers: upstreamHeaders(request.headers, token),
      body: body && body.byteLength > 0 ? body : undefined,
      cache: "no-store",
      redirect: "manual",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch {
    return NextResponse.json(errorBody("service_unavailable", "Service is unavailable", correlationId), {
      status: 503,
      headers: { "cache-control": "no-store" },
    });
  }

  const outHeaders = downstreamHeaders(upstream.headers, path);
  const secure = origin.startsWith("https://") || process.env.NODE_ENV === "production";

  if (issuesSession(path) && upstream.ok) {
    const data = await upstream.json();
    const response = NextResponse.json(stripToken(data), { status: upstream.status, headers: outHeaders });
    response.cookies.set(sessionCookie(data.token, data.expires_at, secure));
    return response;
  }

  const response =
    upstream.status === 204 || upstream.status === 304
      ? new NextResponse(null, { status: upstream.status, headers: outHeaders })
      : new NextResponse(upstream.body, { status: upstream.status, headers: outHeaders });

  // 로그아웃은 API 결과와 상관없이 브라우저 세션을 지운다. 만료(401)·탈퇴도 쿠키를 지운다.
  if ((method === "POST" && path === "auth/logout") || upstream.status === 401 || (endsSession(method, path) && upstream.ok)) {
    response.cookies.delete(SESSION_COOKIE);
  }
  return response;
}

export { proxy as GET, proxy as POST, proxy as PUT, proxy as PATCH, proxy as DELETE };
