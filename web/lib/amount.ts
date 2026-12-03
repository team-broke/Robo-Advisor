export const MAX_AMOUNT = 1e13;

/**
 * 금액 입력 해석. "6,000,000", "600만", "1억 2000만", "1.5억", "3천만"처럼 쓰는 그대로 받는다.
 * 해석할 수 없으면 null. 원 단위 정수로 반올림한다.
 */
const UNITS: [string, number][] = [
  ["조", 1e12],
  ["억", 1e8],
  ["천만", 1e7],
  ["백만", 1e6],
  ["만", 1e4],
  ["천", 1e3],
];

export function parseAmount(text: string): number | null {
  const raw = text.replace(/[\s,원]/g, "");
  if (!raw) return 0;
  if (/^\d+(\.\d+)?$/.test(raw)) return Math.round(Number(raw));
  let rest = raw;
  let total = 0;
  for (const [unit, size] of UNITS) {
    const match = rest.match(new RegExp(`^(\\d+(?:\\.\\d+)?)${unit}`));
    if (match) {
      total += Number(match[1]) * size;
      rest = rest.slice(match[0].length);
    }
  }
  if (rest && /^\d+$/.test(rest)) {
    total += Number(rest);
    rest = "";
  }
  if (rest) return null;
  const value = Math.round(total);
  return Number.isSafeInteger(value) ? value : null;
}

const won = new Intl.NumberFormat("ko-KR");

export function formatWon(value: number): string {
  return `${won.format(value)}원`;
}

/** 읽기 쉬운 한국어 금액: 123,450,000 → "1억 2,345만 원" */
export function readableWon(value: number): string {
  if (value <= 0) return "0원";
  if (value < 1e4) return formatWon(value);
  const eok = Math.floor(value / 1e8);
  const man = Math.floor((value % 1e8) / 1e4);
  const rest = value % 1e4;
  const parts: string[] = [];
  if (eok) parts.push(`${won.format(eok)}억`);
  if (man) parts.push(`${won.format(man)}만`);
  if (rest && !eok) parts.push(won.format(rest));
  return `${parts.join(" ")} 원`;
}
