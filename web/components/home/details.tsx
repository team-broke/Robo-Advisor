"use client";

import { useMemo, useState } from "react";

import { ClassLegend, Donut, Pending } from "@/components/dashboard/cards";
import { Comparison, Table } from "@/components/home/Comparison";
import { type Answers, type Row, compare, displayName, percent } from "@/lib/advisor";
import { readableWon } from "@/lib/amount";
import { type DashboardData, type Point, featureLabel } from "@/lib/dashboard";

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

type Props = { data: DashboardData; rows: Row[] | null; answers: Answers; demo: boolean; onClose: () => void };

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

function sortedRows(weights: Record<string, number>): Row[] {
  return compare(weights, weights).sort((a, b) => b.current - a.current);
}

export function DetailBody({ id, data, rows, answers, demo, onClose }: { id: DetailId } & Props) {
  switch (id) {
    case "portfolio":
      return data.current ? (
        <div className="grid gap-8 lg:grid-cols-[auto_1fr]">
          <div className="flex flex-col items-center gap-6">
            <Donut
              weights={data.current}
              size={220}
              label={data.holdingsTotal !== null ? readableWon(data.holdingsTotal).replace(" 원", "원") : "구성"}
              sub={data.holdingsTotal !== null ? "평가금액" : undefined}
            />
            <div className="w-56">
              <ClassLegend weights={data.current} compareTo={data.proposal} />
            </div>
          </div>
          <div>
            <Table rows={sortedRows(data.current)} currentOnly />
            <Note>
              {data.currentSource === "mine"
                ? `직접 입력한 보유 자산이에요(${data.currentAsOf?.slice(0, 10)}). 범례의 %p는 엔진 제안과의 차이예요.`
                : "엔진 산출물의 기준 포트폴리오예요. 로그인 후 내 자산을 입력하면 내 포트폴리오로 바뀌어요."}
            </Note>
          </div>
        </div>
      ) : (
        <Pending text="보유 자산을 입력하면 구성을 보여드려요." />
      );

    case "allocation":
      return data.proposal ? (
        <div className="grid gap-8 lg:grid-cols-[auto_1fr]">
          <div className="flex flex-col items-center gap-6">
            <Donut weights={data.proposal} size={220} label="제안" sub={data.proposalAsOf?.slice(0, 10)} />
            <div className="w-56">
              <ClassLegend weights={data.proposal} />
            </div>
          </div>
          <div>
            <Table rows={sortedRows(data.proposal)} currentOnly />
            <Note>
              PPO 자산배분 엔진이 기준일({data.proposalAsOf?.slice(0, 10)})까지의 시장 데이터만으로 계산한 목표 비중이에요.
              투자 성향이나 가이드 답변은 반영되지 않아요.
              {data.modelId && !demo ? ` 모델 ${data.modelId.slice(0, 12)}.` : ""}
            </Note>
          </div>
        </div>
      ) : (
        <Pending />
      );

    case "trend":
      return data.cumulative ? <TrendDetail points={data.cumulative} /> : <Pending text="백테스트 결과가 연결되면 보여드려요." />;

    case "compare":
    case "digest":
      return rows ? (
        <Comparison rows={rows} answers={answers} focus={null} onKeep={onClose} onClose={onClose} bare />
      ) : (
        <Pending text="엔진 제안이 나오면 자산별로 비교해 드려요." />
      );

    case "strategy":
      return data.strategies?.length ? (
        <div>
          <div className="overflow-x-auto">
            <table className="w-full text-[14px]">
              <thead>
                <tr className="text-left text-[11px] text-ink-3">
                  <th className="pb-3 font-normal">전략</th>
                  <th className="pb-3 text-right font-normal">누적 수익</th>
                  <th className="pb-3 text-right font-normal">샤프</th>
                  <th className="pb-3 text-right font-normal">최대 낙폭</th>
                </tr>
              </thead>
              <tbody className="tabular">
                {data.strategies.map((s) => (
                  <tr key={s.name} className="border-t border-line">
                    <td className="py-3">{s.name}</td>
                    <td className="py-3 text-right">{s.cumulative !== null ? percent(s.cumulative) : "–"}</td>
                    <td className="py-3 text-right">{s.sharpe !== null ? s.sharpe.toFixed(2) : "–"}</td>
                    <td className="py-3 text-right">{s.mdd !== null ? percent(s.mdd) : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Note>
            같은 기간·비용·시작 상태에서 PPO와 MVO(최대 샤프), 월간 동일가중, 시장 벤치마크를 비교했어요. 과거 성과는 미래
            수익을 보장하지 않아요.
          </Note>
        </div>
      ) : (
        <Pending text="전략 비교 결과가 연결되면 보여드려요." />
      );

    case "signals":
      return data.signals?.length ? (
        <div>
          <ul className="space-y-4">
            {data.signals.map((s) => {
              const top = Math.max(...data.signals!.map((x) => Math.abs(x.value)));
              return (
                <li key={s.feature}>
                  <div className="flex justify-between gap-3 text-[14px]">
                    <span>{featureLabel(s.feature, displayName)}</span>
                    <span className="tabular text-ink-2">
                      {s.signed ? (s.value > 0 ? "▲ " : "▼ ") : ""}
                      {Math.abs(s.value).toFixed(3)}
                    </span>
                  </div>
                  <div className="mt-1.5 h-2 rounded-sm bg-white/5">
                    <div
                      className={`h-full rounded-sm ${!s.signed || s.value > 0 ? "bg-ink" : "hatch"}`}
                      style={{ width: `${(Math.abs(s.value) / top) * 100}%` }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
          <Note>
            SHAP은 각 입력 지표가 엔진 출력({data.signalOutput ? displayName(data.signalOutput) : "자산"} 비중)을 얼마나
            움직였는지 나눠 보여줘요. ▲는 비중을 늘리는 쪽, ▼는 줄이는 쪽이에요. 인과관계가 아니라 모델 안에서의 기여예요.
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
              label="Safe-Guard 발동"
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
          <table className="w-full text-[14px]">
            <thead>
              <tr className="text-left text-[11px] text-ink-3">
                <th className="pb-3 font-normal">요인</th>
                <th className="pb-3 text-right font-normal">F</th>
                <th className="pb-3 text-right font-normal">p</th>
                <th className="pb-3 text-right font-normal">η²</th>
                <th className="pb-3 text-right font-normal">판정</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {data.anova.rows.map((r) => (
                <tr key={r.effect} className="border-t border-line">
                  <td className="py-3">{r.effect}</td>
                  <td className="py-3 text-right">{r.F !== null ? r.F.toFixed(2) : "–"}</td>
                  <td className="py-3 text-right">{r.p !== null ? r.p.toFixed(3) : "–"}</td>
                  <td className="py-3 text-right">{r.eta !== null ? r.eta.toFixed(2) : "–"}</td>
                  <td className="py-3 text-right">{r.p !== null && r.p < data.anova!.alpha ? "의미 있음" : "불확실"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            주 지표 {data.anova.metric ?? "–"}에 대해 보상 함수·전략·시장 국면이 성과 차이를 만드는지 분산분석으로 검정했어요. p가
            유의수준({data.anova.alpha})보다 작으면 우연으로 보기 어렵고, η²는 차이의 크기예요.
          </Note>
        </div>
      ) : (
        <Pending text="ANOVA 결과가 연결되면 보여드려요." />
      );
  }
}

/** 누적 수익 큰 차트: 마우스를 올리면 날짜별 값을 보여준다. */
function TrendDetail({ points }: { points: Point[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const w = 800;
  const h = 260;
  const values = points.map((p) => p.value);
  const min = Math.min(...values, 0);
  const max = Math.max(...values);
  const x = (i: number) => (i / (points.length - 1)) * w;
  const y = (v: number) => h - 10 - ((v - min) / (max - min || 1)) * (h - 20);
  const d = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");

  const stats = useMemo(() => {
    let peak = -Infinity;
    let mdd = 0;
    for (const v of values) {
      peak = Math.max(peak, 1 + v);
      mdd = Math.max(mdd, 1 - (1 + v) / peak);
    }
    const daily = values.slice(1).map((v, i) => (1 + v) / (1 + values[i]) - 1);
    const mean = daily.reduce((a, b) => a + b, 0) / daily.length;
    const vol = Math.sqrt(daily.reduce((a, b) => a + (b - mean) ** 2, 0) / daily.length) * Math.sqrt(252);
    return { total: values[values.length - 1], mdd, vol };
  }, [values]);

  const active = hover !== null ? points[hover] : points[points.length - 1];
  return (
    <div>
      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="누적 수익" value={`${stats.total >= 0 ? "+" : ""}${percent(stats.total)}`} />
        <Stat label="최대 낙폭" value={percent(stats.mdd)} sub="곡선 고점 대비" />
        <Stat label="연환산 변동성" value={percent(stats.vol)} />
      </div>
      <div className="mt-6 flex items-baseline justify-between text-[13px]">
        <span className="text-ink-2">{active.timestamp.slice(0, 10)}</span>
        <span className="tabular">
          {active.value >= 0 ? "+" : ""}
          {percent(active.value)}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="mt-2 h-64 w-full touch-none"
        role="img"
        aria-label="누적 수익 곡선"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const i = Math.round(((e.clientX - box.left) / box.width) * (points.length - 1));
          setHover(Math.min(Math.max(i, 0), points.length - 1));
        }}
        onPointerLeave={() => setHover(null)}
      >
        <line x1="0" x2={w} y1={y(0)} y2={y(0)} stroke="rgba(255,255,255,0.12)" strokeDasharray="4 4" />
        <path d={`${d} L${w},${h} L0,${h} Z`} fill="rgba(255,255,255,0.06)" />
        <path d={d} fill="none" stroke="#f4f4f2" strokeWidth="1.6" />
        {hover !== null && (
          <>
            <line x1={x(hover)} x2={x(hover)} y1="0" y2={h} stroke="rgba(255,255,255,0.25)" />
            <circle cx={x(hover)} cy={y(points[hover].value)} r="4" fill="#f4f4f2" />
          </>
        )}
      </svg>
      <div className="flex justify-between text-[11px] text-ink-4">
        <span>{points[0].timestamp.slice(0, 10)}</span>
        <span>0% 기준선 점선</span>
        <span>{points[points.length - 1].timestamp.slice(0, 10)}</span>
      </div>
    </div>
  );
}

