export type JobProgress = {
  status: "queued" | "running" | "completed" | "failed";
  stage?: "searching" | "refining" | null;
};

/** 실행 단계별 대기 문구. 빠른 답변이 부족하면 서버가 정밀 경로로 다시 돌린다(refining). */
export function waitingMessage(job: JobProgress): string {
  if (job.status === "queued") return "리서치가 대기 중이에요.";
  if (job.stage === "refining") return "더 나은 답변을 생각하고 있어요. 근거를 다시 찾고 검증하는 중이에요.";
  return "관련 뉴스와 공시에서 근거를 찾고 있어요.";
}
