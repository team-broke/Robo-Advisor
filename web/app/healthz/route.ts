/** 플랫폼 헬스체크. API 상태와 무관하게 웹 서버가 떠 있는지만 본다. */
export const dynamic = "force-dynamic";

export function GET() {
  return Response.json({ status: "ok" }, { headers: { "cache-control": "no-store" } });
}
