import { describe, expect, it } from "vitest";

import {
  downstreamHeaders,
  endsSession,
  expectedOrigin,
  isAllowed,
  issuesSession,
  sameOrigin,
  sessionCookie,
  stripToken,
  upstreamHeaders,
} from "./bff";

describe("허용 목록", () => {
  it.each([
    ["GET", "health"],
    ["POST", "optimize"],
    ["GET", "dashboard/portfolio"],
    ["GET", "dashboard/shap/plots/summary_bar"],
    ["DELETE", "me"],
    ["PUT", "me/profile"],
    ["GET", "me/portfolio"],
    ["PUT", "me/portfolio"],
    ["DELETE", "me/portfolio"],
    ["POST", "chat"],
    ["GET", "research/documents"],
    ["POST", "research"],
    ["GET", "research/jobs/abc-123"],
    ["GET", `dashboard/shap/plots/a${"b".repeat(127)}`],
  ])("%s /%s 허용", (method, path) => expect(isAllowed(method, path)).toBe(true));

  it.each([
    ["DELETE", "health"],
    ["GET", "optimize"],
    ["GET", "dashboard/../me"],
    ["GET", "dashboard/a/plots/b/c"],
    ["GET", "dashboard/shap/plots/_leading-underscore"],
    ["GET", "docs"],
    ["GET", "openapi.json"],
    ["GET", "chat"],
    ["GET", "research"],
    ["POST", "research/documents"],
    ["GET", "research/jobs/abc/other"],
    ["POST", "me/portfolio"],
  ])("%s /%s 거부", (method, path) => expect(isAllowed(method, path)).toBe(false));
});

describe("리서치 응답", () => {
  it.each(["research", "research/documents", "research/jobs/abc"])("%s 결과는 캐시하지 않는다", (path) => {
    const headers = downstreamHeaders(new Headers({ "cache-control": "public" }), path);
    expect(headers.get("cache-control")).toBe("no-store");
  });
});

describe("세션 경로", () => {
  it("가입·로그인만 토큰을 쿠키로 옮긴다", () => {
    expect(issuesSession("auth/login")).toBe(true);
    expect(issuesSession("auth/signup")).toBe(true);
    expect(issuesSession("me")).toBe(false);
  });

  it("로그아웃·탈퇴는 세션을 끝낸다", () => {
    expect(endsSession("POST", "auth/logout")).toBe(true);
    expect(endsSession("DELETE", "me")).toBe(true);
    expect(endsSession("PATCH", "me")).toBe(false);
  });

  it("토큰은 응답 본문에서 빠진다", () => {
    const body = { token: "secret", expires_at: "2026-12-01T00:00:00Z", user: { id: "u" } };
    expect(stripToken(body)).toEqual({ expires_at: body.expires_at, user: { id: "u" } });
    expect(JSON.stringify(stripToken(body))).not.toContain("secret");
  });

  it("쿠키는 httpOnly·SameSite=Lax이고 API 만료 시각을 따른다", () => {
    const cookie = sessionCookie("t", "2026-12-01T00:00:00Z", true);
    expect(cookie).toMatchObject({ httpOnly: true, sameSite: "lax", secure: true, path: "/" });
    expect(cookie.expires.toISOString()).toBe("2026-12-01T00:00:00.000Z");
  });
});

describe("출처 검증", () => {
  const expected = "https://advisor.example";

  it("읽기 요청은 출처를 보지 않는다", () => {
    expect(sameOrigin("GET", { origin: null, referer: null }, expected)).toBe(true);
  });

  it("상태 변경은 같은 출처만 받는다", () => {
    expect(sameOrigin("POST", { origin: expected, referer: null }, expected)).toBe(true);
    expect(sameOrigin("POST", { origin: "https://evil.example", referer: null }, expected)).toBe(false);
    expect(sameOrigin("DELETE", { origin: null, referer: `${expected}/app` }, expected)).toBe(true);
    expect(sameOrigin("PUT", { origin: null, referer: null }, expected)).toBe(false);
    expect(sameOrigin("PATCH", { origin: null, referer: "not a url" }, expected)).toBe(false);
  });

  it("프록시 헤더와 설정값으로 기대 출처를 정한다", () => {
    expect(expectedOrigin(undefined, "http://0.0.0.0:3000/api/me", { host: "advisor.example", proto: "https" })).toBe(
      "https://advisor.example",
    );
    expect(expectedOrigin("https://x.example/", "http://localhost:3000/api/me", { host: null, proto: null })).toBe(
      "https://x.example",
    );
    expect(expectedOrigin(undefined, "http://localhost:3000/api/me", { host: null, proto: null })).toBe(
      "http://localhost:3000",
    );
  });
});

describe("헤더 전달", () => {
  it("쿠키·Origin은 넘기지 않고 Bearer와 추적 ID만 붙인다", () => {
    const incoming = new Headers({
      cookie: "ra_session=t",
      origin: "https://x",
      "content-type": "application/json",
      "x-correlation-id": "abc",
      "if-none-match": '"etag"',
    });
    const out = upstreamHeaders(incoming, "token");
    expect(out.get("authorization")).toBe("Bearer token");
    expect(out.get("cookie")).toBeNull();
    expect(out.get("origin")).toBeNull();
    expect(out.get("x-correlation-id")).toBe("abc");
    expect(out.get("if-none-match")).toBe('"etag"');
  });

  it("PNG·ETag는 그대로, 인증 응답은 no-store", () => {
    const upstream = new Headers({ "content-type": "image/png", etag: '"v1"', "x-correlation-id": "c" });
    const plot = downstreamHeaders(upstream, "dashboard/shap/plots/a");
    expect(plot.get("content-type")).toBe("image/png");
    expect(plot.get("etag")).toBe('"v1"');
    expect(downstreamHeaders(new Headers(), "auth/login").get("cache-control")).toBe("no-store");
    expect(downstreamHeaders(new Headers(), "me/profile").get("cache-control")).toBe("no-store");
  });
});
