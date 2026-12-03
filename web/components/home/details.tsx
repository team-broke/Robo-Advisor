"use client";

import { Pending } from "@/components/dashboard/cards";
import { AnovaExplorer, ChangeExplorer, SignalExplorer, StrategyExplorer, TrendExplorer, WeightsExplorer } from "@/components/home/interactive";
import { type Answers, type Row, displayName, percent } from "@/lib/advisor";
import { readableWon } from "@/lib/amount";
import type { DashboardData } from "@/lib/dashboard";

export type DetailId =
  | "portfolio"
  | "allocation"
  | "trend"
  | "compare"
  | "digest"
  | "strategy"
  | "signals"
  | "risk"
  | "anova";

export const DETAIL_TITLES: Record<DetailId, string> = {
  portfolio: "포트폴리오 구성",
  allocation: "엔진 제안 비중",
  trend: "PPO 백테스트 누적 수익",
  compare: "현재 → 제안",
  digest: "이번 점검 요약",
  strategy: "전략 비교",
  signals: "왜 이렇게 제안했나요",
  risk: "위험 지표",
  anova: "통계적으로 의미 있는 차이인가요",
};

type Props = { data: DashboardData; rows: Row[] | null; answers: Answers; onClose: () => void };

function Note({ children }: { children: React.ReactNode }) {
  return <p className="mt-6 text-[12px] leading-relaxed text-ink-3">{children}</p>;
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-line p-4">
      <p className="text-[11px] text-ink-3">{label}</p>
      <p className="tabular mt-1.5 text-[22px] font-light">{value}</p>
      {sub && <p className="mt-0.5 text-[11px] text-ink-4">{sub}</p>}
    </div>
  );
}

export function DetailBody({ id, data, rows, answers, onClose }: { id: DetailId } & Props) {
  switch (id) {
    case "portfolio":
      return data.current ? (
        <div>
          <WeightsExplorer
            weights={data.current}
            compareTo={data.proposal}
            centerLabel={data.holdingsTotal !== null ? readableWon(data.holdingsTotal).replace(" 원", "원") : "구성"}
            centerSub={data.holdingsTotal !== null ? "평가금액" : "자산군을 눌러 보세요"}
          />
          <Note>
            {data.currentSource === "mine"
              ? `직접 입력한 보유 자산이에요(${data.currentAsOf?.slice(0, 10)}). 오른쪽 %p는 엔진 제안과의 차이예요.`
              : "엔진 산출물의 기준 포트폴리오예요. 로그인 후 내 자산을 입력하면 내 포트폴리오로 바뀌어요."}
          </Note>
        </div>
      ) : (
        <Pending text="보유 자산을 입력하면 구성을 보여드려요." />
      );

    case "allocation":
      return data.proposal ? (
        <div>
          <WeightsExplorer weights={data.proposal} centerLabel="제안" centerSub={data.proposalAsOf?.slice(0, 10)} />
          <Note>
            {data.proposalKind === "historical_research"
              ? `동결된 연구 평가의 ${data.proposalAsOf?.slice(0, 10)} 기준 목표 비중이에요.`
              : `PPO 자산배분 엔진이 기준일(${data.proposalAsOf?.slice(0, 10)})까지의 시장 데이터만으로 계산한 목표 비중이에요.`}
            {" "}투자 성향이나 가이드 답변은 반영되지 않아요.
            {data.modelId ? ` 모델 ${data.modelId.slice(0, 12)}.` : ""}
          </Note>
        </div>
      ) : (
        <Pending />
      );

    case "trend":
      return data.cumulative ? <TrendExplorer points={data.cumulative} /> : <Pending text="백테스트 결과가 연결되면 보여드려요." />;

    case "compare":
    case "digest":
      return rows ? (
        <ChangeExplorer rows={rows} answers={answers} onKeep={onClose} onClose={onClose} />
      ) : (
        <Pending text="엔진 제안이 나오면 자산별로 비교해 드려요." />
      );

    case "strategy":
      return data.strategies?.length ? (
        <div>
          <StrategyExplorer strategies={data.strategies} />
          <Note>
            학습에 쓰지 않은 같은 기간·비용(수수료·슬리피지)·시작 상태에서 PPO와 MVO(최대 샤프), 월간 동일가중을
            비교했어요. 시장 벤치마크 비교는 아직 없어요. 과거 성과는 미래 수익을 보장하지 않아요.
          </Note>
        </div>
      ) : (
        <Pending text="전략 비교 결과가 연결되면 보여드려요." />
      );

    case "signals":
      return data.signals?.length ? (
        <div>
          <SignalExplorer signals={data.signals} output={data.signalOutput} />
          <Note>
            SHAP은 각 입력 지표가 엔진 출력({data.signalOutput ? displayName(data.signalOutput) : "자산"} 비중)을 얼마나
            움직였는지 나눠 보여줘요. 인과관계가 아니라 모델 안에서의 기여예요. 항목에 마우스를 올리면 설명이 보여요.
          </Note>
        </div>
      ) : (
        <Pending text="SHAP 설명이 연결되면 보여드려요." />
      );

    case "risk":
      return data.risk ? (
        <div>
          <div className="grid gap-3 sm:grid-cols-3">
            <Stat
              label="VaR 95%"
              value={data.risk.var95 !== null ? percent(data.risk.var95) : "–"}
              sub={data.risk.varLimit !== null ? `한도 ${percent(data.risk.varLimit)}` : undefined}
            />
            <Stat
              label="CVaR 95%"
              value={data.risk.cvar95 !== null ? percent(data.risk.cvar95) : "–"}
              sub={data.risk.cvarLimit !== null ? `한도 ${percent(data.risk.cvarLimit)}` : undefined}
            />
            <Stat
              label="낙폭 경보"
              value={`${data.risk.events}회`}
              sub={data.risk.mddLimit !== null ? `낙폭 한도 ${percent(data.risk.mddLimit, 0)}` : undefined}
            />
          </div>
          <h4 className="mt-8 text-[14px] font-medium">리스크 태그</h4>
          {data.risk.tags.length ? (
            <ul className="mt-3 divide-y divide-line text-[13px]">
              {data.risk.tags.map((t, i) => (
                <li key={i} className="flex justify-between gap-3 py-2.5">
                  <span>{displayName(t.asset)}</span>
                  <span className="text-ink-2">
                    {t.kind === "sharp_move" ? "급변동" : t.kind}
                    {t.severity !== null ? ` · 강도 ${t.severity.toFixed(2)}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-3 text-[13px] text-ink-2">기준일까지 확인된 리스크 태그가 없어요.</p>
          )}
          <Note>
            VaR·CVaR는 하루에 95% 확률로 넘지 않는 손실과, 그 범위를 넘었을 때의 평균 손실이에요. Safe-Guard는 학습·백테스트에서
            낙폭이 한도를 넘으면 에피소드를 멈추는 기준이라 실제 손실을 막아 주지는 않아요.
          </Note>
        </div>
      ) : (
        <Pending text="위험 지표가 연결되면 보여드려요." />
      );

    case "anova":
      return data.anova ? (
        <div>
          <AnovaExplorer anova={data.anova} />
          {data.anova.note && <Note>{data.anova.note}</Note>}
          <Note>
            주 지표 {data.anova.metric ?? "–"}에 대해 보상 함수·전략·시장 국면이 성과 차이를 만드는지 분산분석으로 검정했어요.
            η²는 차이의 크기예요. 항목에 마우스를 올리거나 키보드로 이동하면 F·p 값이 보여요.
          </Note>
        </div>
      ) : (
        <Pending text="ANOVA 결과가 연결되면 보여드려요." />
      );
  }
}
