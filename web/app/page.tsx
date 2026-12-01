import { Landing } from "@/components/landing/Landing";
import { engineSnapshot } from "@/lib/server-api";

// 랜딩 카드는 매 요청마다 공개 엔진 결과(파생 산출물)를 읽어 실제 값으로 그린다.
export const dynamic = "force-dynamic";

export default async function Page() {
  return <Landing snapshot={await engineSnapshot()} />;
}
