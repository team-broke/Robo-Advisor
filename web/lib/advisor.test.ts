import { describe, expect, it } from "vitest";

import fixture from "./advisor.cases.json";
import {
  CASH,
  type Weights,
  answerLabel,
  compare,
  confirmation,
  displayName,
  drift,
  fixed,
  fromProfile,
  nextQuestion,
  pp,
  reasons,
  tradeoffs,
  verdict,
} from "./advisor";

/** tests/test_advisor_parity.py가 dashboard/advisor.py로 만든 기대값과 같은지 본다. */
describe("Python advisor와 같은 결과", () => {
  for (const c of fixture.cases) {
    describe(c.name, () => {
      const rows = compare(c.current as unknown as Weights, c.proposed as unknown as Weights);

      it("정렬과 비중", () => {
        expect(rows.map(({ asset, current, proposed }) => ({ asset, current, proposed }))).toEqual(c.rows);
      });
      it("판단", () => expect(verdict(rows)).toEqual(c.verdict));
      it("벗어난 자산", () => expect(drift(rows)?.asset ?? null).toBe(c.drift));
      it("왜 바꾸나요", () => expect(reasons(rows)).toEqual(c.reasons));
      it("감수할 점", () => {
        fixture.answer_sets.forEach((answers, i) => {
          expect(tradeoffs(rows, answers as Record<string, string>)).toEqual(c.tradeoffs[i]);
        });
      });
      it("다음 질문", () => {
        const drifted = drift(rows);
        fixture.answer_sets.forEach((answers, i) => {
          expect(nextQuestion(answers as Record<string, string>, { hasProposal: true, drifted })).toEqual(
            c.next_question[i],
          );
        });
      });
    });
  }

  it("제안이 없을 때 다음 질문", () => {
    fixture.answer_sets.forEach((answers, i) => {
      expect(nextQuestion(answers as Record<string, string>, { hasProposal: false, drifted: null })).toEqual(
        fixture.next_question_without_proposal[i],
      );
    });
  });
  it("투자 성향 진단 답 이어받기", () => {
    for (const [profile, expected] of fixture.profiles) {
      expect(fromProfile(profile as never)).toEqual(expected);
    }
  });
  it("%p 표기", () => {
    for (const [value, expected] of fixture.pp) expect(pp(value as number)).toBe(expected);
  });
  it("답변 라벨", () => {
    for (const [key, value, expected] of fixture.labels) expect(answerLabel(key, value)).toBe(expected);
  });
  it("자산 이름", () => {
    for (const [asset, expected] of Object.entries(fixture.names)) expect(displayName(asset)).toBe(expected);
  });
});

describe("화면 문구", () => {
  it("답 확인 문장", () => {
    expect(confirmation("horizon", "1_3y")).toContain("‘1~3년 뒤’");
    expect(confirmation("compare", "keep")).toBe("좋아요, 지금 비중을 유지하는 것으로 정리했어요.");
    expect(confirmation("drift", "look")).toBe("현재 비중과 제안 비중을 나란히 펼쳐 뒀어요.");
    expect(confirmation("loss", "__skip__")).toBe("괜찮아요, 이 질문은 건너뛸게요.");
    expect(confirmation("loss", undefined)).toBeNull();
  });
  it("Python과 같은 반올림(정확히 중간이면 짝수)", () => {
    expect(fixed(0.125, 2)).toBe("0.12");
    expect(fixed(0.375, 2)).toBe("0.38");
    expect(fixed(2.5, 0)).toBe("2");
    expect(fixed(7.25, 1)).toBe("7.2");
    expect(fixed(-0.125, 2)).toBe("-0.12");
  });
  it("현금 키", () => expect(CASH).toBe("현금"));
});
