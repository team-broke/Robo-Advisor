"use client";

/**
 * 랜딩 카드. 홈 대시보드와 같은 컴포넌트(components/dashboard/cards)에 데모 데이터를 넣어 그린다.
 * 랜딩에서 보여 주는 카드가 곧 실제 홈의 카드다.
 */

import {
  AllocationCard as Allocation,
  CompareCard as Compare,
  DigestCard as Digest,
  SignalsCard,
  StrategyCard as Strategy,
  Tag,
  TrendCard as Trend,
} from "@/components/dashboard/cards";
import { demoDashboard } from "@/lib/source";

const demo = demoDashboard();
const tag = <Tag>데모</Tag>;

export function AllocationCard({ delay = 0 }: { delay?: number }) {
  return <Allocation proposal={demo.proposal} rows={demo.rows} asOf={demo.asOf} tag={tag} delay={delay} />;
}

export function TrendCard({ delay = 0 }: { delay?: number }) {
  return <Trend points={demo.points} tag={tag} delay={delay} />;
}

export function CompareCard() {
  return <Compare current={demo.current} proposal={demo.proposal} tag={tag} />;
}

export function DigestCard() {
  return <Digest rows={demo.rows} tag={tag} />;
}

export function StrategyCard() {
  return <Strategy strategies={demo.strategies} tag={tag} />;
}

export function ContributionCard() {
  return <SignalsCard signals={demo.signals} output={demo.signalOutput} tag={tag} />;
}
