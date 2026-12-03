"use client";

/**
 * 랜딩 카드. 홈 대시보드와 같은 컴포넌트(components/dashboard/cards)에 서버에서 읽은 실제 엔진 결과를 넣어 그린다.
 * 랜딩에서 보여 주는 카드가 곧 실제 홈의 카드다. 결과가 없으면 각 카드가 '준비 중'으로 그린다.
 */

import { createContext, useContext } from "react";

import {
  AllocationCard as Allocation,
  CompareCard as Compare,
  DigestCard as Digest,
  SignalsCard,
  StrategyCard as Strategy,
  Tag,
  TrendCard as Trend,
} from "@/components/dashboard/cards";
import type { EngineSnapshot } from "@/lib/server-api";

const EMPTY: EngineSnapshot = {
  current: null,
  proposal: null,
  rows: null,
  asOf: null,
  points: null,
  strategies: null,
  signals: null,
  signalOutput: null,
};

const Snapshot = createContext<EngineSnapshot>(EMPTY);
export const SnapshotProvider = Snapshot.Provider;

function useSnapshot() {
  const data = useContext(Snapshot);
  const tag = data.asOf ? <Tag>기준 {data.asOf.slice(0, 10)}</Tag> : null;
  return { data, tag };
}

export function AllocationCard({ delay = 0 }: { delay?: number }) {
  const { data, tag } = useSnapshot();
  return <Allocation proposal={data.proposal} rows={data.rows} asOf={data.asOf} tag={tag} delay={delay} />;
}

export function TrendCard({ delay = 0 }: { delay?: number }) {
  const { data, tag } = useSnapshot();
  return <Trend compact points={data.points} tag={tag} delay={delay} />;
}

export function CompareCard() {
  const { data, tag } = useSnapshot();
  return <Compare current={data.current} proposal={data.proposal} tag={tag} />;
}

export function DigestCard() {
  const { data, tag } = useSnapshot();
  return <Digest rows={data.rows} tag={tag} />;
}

export function StrategyCard() {
  const { data, tag } = useSnapshot();
  return <Strategy compact strategies={data.strategies} tag={tag} />;
}

export function ContributionCard() {
  const { data, tag } = useSnapshot();
  return <SignalsCard signals={data.signals} output={data.signalOutput} tag={tag} />;
}
