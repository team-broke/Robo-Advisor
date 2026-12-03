/**
 * 같은 출처 BFF 규칙. 브라우저는 /api/* 만 부르고, 이 규칙을 통과한 요청만 FastAPI로 넘긴다.
 * 토큰은 httpOnly 쿠키에만 두고 JS에 노출하지 않는다(계획 v3 B1).
 */

export const SESSION_COOKIE = "ra_session";

type Method = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
type Rule = { method: Method; path: RegExp };

const SEGMENT = "[A-Za-z0-9_-]{1,64}";
const PLOT_ID = "[A-Za-z0-9][A-Za-z0-9_-]{0,127}"; // schemas.DashboardPlot.id와 같은 규칙

/** 브라우저에서 사용하는 FastAPI 경로만 허용한다. */
export const ROUTES: readonly Rule[] = [
  { method: "GET", path: /^health$/ },
  { method: "POST", path: /^optimize$/ },
  { method: "POST", path: /^explain$/ },
  { method: "GET", path: /^backtest$/ },
  { method: "GET", path: new RegExp(`^dashboard/${SEGMENT}$`) },
  { method: "GET", path: new RegExp(`^dashboard/${SEGMENT}/plots/${PLOT_ID}$`) },
  { method: "POST", path: /^auth\/signup$/ },
  { method: "POST", path: /^auth\/login$/ },
  { method: "POST", path: /^auth\/logout$/ },
  { method: "GET", path: /^me$/ },
  { method: "PATCH", path: /^me$/ },
  { method: "PUT", path: /^me\/password$/ },
  { method: "DELETE", path: /^me$/ },
  { method: "GET", path: /^profile\/questions$/ },
  { method: "PUT", path: /^me\/profile$/ },
  { method: "GET", path: /^me\/portfolio$/ },
  { method: "PUT", path: /^me\/portfolio$/ },
  { method: "DELETE", path: /^me\/portfolio$/ },
  { method: "POST", path: /^chat$/ },
  { method: "GET", path: /^research\/documents$/ },
  { method: "POST", path: /^research$/ },
  { method: "GET", path: new RegExp(`^research/jobs/${SEGMENT}$`) },
];

export function isAllowed(method: string, path: string): boolean {
  return ROUTES.some((rule) => rule.method === method && rule.path.test(path));
}

export function isResearchPath(path: string): boolean {
  return path === "research" || path.startsWith("research/");
}

/** 세션 토큰을 새로 받는 경로. 응답 본문의 토큰은 쿠키로 옮기고 지운다. */
export function issuesSession(path: string): boolean {
  return path === "auth/signup" || path === "auth/login";
}

/** 성공하면 세션이 끝나는 경로. */
export function endsSession(method: string, path: string): boolean {
  return (method === "POST" && path === "auth/logout") || (method === "DELETE" && path === "me");
}

const SAFE = new Set(["GET", "HEAD", "OPTIONS"]);

/**
 * 상태를 바꾸는 요청은 같은 출처에서 온 것만 받는다.
 * Origin이 없으면 Referer로 확인하고, 둘 다 없으면 거부한다.
 */
export function sameOrigin(
  method: string,
  headers: { origin: string | null; referer: string | null },
  expected: string,
): boolean {
  if (SAFE.has(method)) return true;
  const source = headers.origin ?? (headers.referer ? safeOrigin(headers.referer) : null);
  return source !== null && source === expected;
}

function safeOrigin(url: string): string | null {
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}

/** 프록시 뒤(Railway)에서도 브라우저가 본 출처를 쓴다. WEB_ORIGIN이 있으면 그것이 우선. */
export function expectedOrigin(
  configured: string | undefined,
  url: string,
  forwarded: { host: string | null; proto: string | null },
): string {
  if (configured) return configured.replace(/\/$/, "");
  const fallback = new URL(url);
  const host = forwarded.host?.split(",")[0].trim() || fallback.host;
  const proto = forwarded.proto?.split(",")[0].trim() || fallback.protocol.replace(":", "");
  return `${proto}://${host}`;
}

/** API로 넘길 요청 헤더. 쿠키·Origin 등 브라우저 헤더는 넘기지 않는다. */
export function upstreamHeaders(incoming: Headers, token: string | undefined): Headers {
  const headers = new Headers();
  for (const name of ["content-type", "accept", "x-correlation-id", "if-none-match"]) {
    const value = incoming.get(name);
    if (value) headers.set(name, value);
  }
  if (token) headers.set("authorization", `Bearer ${token}`);
  return headers;
}

/** 브라우저로 돌려줄 응답 헤더. */
export function downstreamHeaders(upstream: Headers, path: string): Headers {
  const headers = new Headers();
  for (const name of ["content-type", "etag", "x-correlation-id", "cache-control"]) {
    const value = upstream.get(name);
    if (value) headers.set(name, value);
  }
  if (path.startsWith("auth/") || path.startsWith("me") || path === "chat" || isResearchPath(path)) {
    headers.set("cache-control", "no-store");
  }
  return headers;
}

export type CookieSpec = {
  name: string;
  value: string;
  httpOnly: true;
  secure: boolean;
  sameSite: "lax";
  path: "/";
  expires: Date;
};

export function sessionCookie(token: string, expiresAt: string, secure: boolean): CookieSpec {
  return {
    name: SESSION_COOKIE,
    value: token,
    httpOnly: true,
    secure,
    sameSite: "lax",
    path: "/",
    expires: new Date(expiresAt),
  };
}

/** 로그인·가입 응답에서 토큰을 빼고 화면에 필요한 값만 남긴다. */
export function stripToken(body: { token?: string; expires_at: string; user: unknown }) {
  return { expires_at: body.expires_at, user: body.user };
}

export function errorBody(code: string, message: string, correlationId: string | null) {
  return { code, message, correlation_id: correlationId ?? "" };
}
