"""조정안 비교와 가이드 질문 순서. 화면과 분리해 테스트할 수 있게 둔다.

비중 숫자는 자산배분 엔진(API) 결과만 쓴다. 가이드 답변은 비중을 바꾸지 않고,
조정안을 읽을 때 감수할 점을 설명하는 데만 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

KEEP_THRESHOLD = 0.03  # 모든 자산 변화가 3%p 미만이면 현재 비중 유지를 제안한다.
DRIFT_THRESHOLD = 0.05  # 제안보다 5%p 이상 높은 자산이 있으면 먼저 알려 준다.
CASH = "현금"


@dataclass(frozen=True)
class Row:
    asset: str
    current: float
    proposed: float

    @property
    def change(self) -> float:
        return self.proposed - self.current


@dataclass(frozen=True)
class Choice:
    value: str
    label: str


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    hint: str
    choices: tuple[Choice, ...]


def weights_dict(weights) -> dict[str, float]:
    """API PortfolioWeights → {자산: 비중}. 현금은 '현금'으로 둔다."""
    result = {item["asset"]: float(item["weight"]) for item in weights["asset_weights"]}
    result[CASH] = float(weights["cash_weight"])
    return result


# 같은 투자 대상을 가리키는 다른 코드. 상대 추세 모델(#223)은 KODEX 200 가격지수 ETF로 학습했다.
ALIASES = {"KODEX_200": "KODEX_200TR"}


def _merged(weights: dict) -> dict:
    out: dict = {}
    for asset, weight in weights.items():
        key = ALIASES.get(asset, asset)
        out[key] = out.get(key, 0.0) + weight
    return out


def compare(current: dict, proposed: dict) -> list[Row]:
    current, proposed = _merged(current), _merged(proposed)
    assets = list(dict.fromkeys([*current, *proposed]))
    rows = [Row(asset, current.get(asset, 0.0), proposed.get(asset, 0.0)) for asset in assets]
    return sorted(rows, key=lambda row: (-abs(row.change), row.asset))


def verdict(rows: list[Row]) -> tuple[str, float, int]:
    """('keep' | 'adjust', 최대 변화 폭, 3%p 이상 바뀌는 자산 수)."""
    largest = max((abs(row.change) for row in rows), default=0.0)
    moved = sum(abs(row.change) >= KEEP_THRESHOLD for row in rows)
    return ("adjust" if largest >= KEEP_THRESHOLD else "keep"), largest, moved


def drift(rows: list[Row]) -> Row | None:
    """현재 비중이 제안보다 가장 많이 높은 위험자산."""
    over = [row for row in rows if row.asset != CASH and -row.change >= DRIFT_THRESHOLD]
    return max(over, key=lambda row: -row.change, default=None)


def pp(value: float) -> str:
    """비중 차이를 %p로. 색 없이도 방향을 알 수 있게 기호를 붙인다."""
    points = value * 100
    if abs(points) < 0.05:
        return "변화 없음"
    return f"{'▲' if points > 0 else '▼'} {abs(points):.1f}%p"


def reasons(rows: list[Row]) -> list[str]:
    """왜 바꾸는지: 엔진 결과에서 읽을 수 있는 사실만 말한다."""
    up = [row for row in rows if row.change >= KEEP_THRESHOLD]
    down = [row for row in rows if row.change <= -KEEP_THRESHOLD]
    lines = []
    if up:
        names = ", ".join(row.asset for row in up[:3])
        lines.append(f"엔진이 {names} 비중을 늘리는 쪽으로 계산했어요.")
    if down:
        names = ", ".join(row.asset for row in down[:3])
        lines.append(f"{names} 비중은 줄이는 쪽이에요.")
    if not lines:
        lines.append("모든 자산의 변화가 3%p보다 작아서, 지금 비중을 유지해도 큰 차이가 없어요.")
    lines.append(
        "어떤 신호가 이런 판단을 만들었는지는 아래 '왜 이렇게 제안했나요?'에서 볼 수 있어요."
    )
    return lines


HORIZON_NOTE = {
    "within_1y": "1년 안에 쓸 돈이라면, 하락 뒤 회복을 기다리기 전에 돈을 써야 할 수 있어요.",
    "1_3y": "1~3년 안에 쓸 돈이라면, 한 번 크게 하락하면 회복할 시간이 빠듯할 수 있어요.",
    "3_5y": "3~5년이면 중간에 하락이 와도 회복을 기다릴 시간이 어느 정도 있어요.",
    "over_5y": "5년 이상 둘 돈이라면 단기 하락보다 장기 방향을 보는 게 더 중요해요.",
}
LOSS_NOTE = {
    "sell": "15% 하락에 팔고 싶어진다고 하셨어요. 조정 후에도 이 정도 하락은 생길 수 있어요.",
    "hold": "하락해도 지켜보겠다고 하셨어요. 조정안의 하락 폭을 미리 확인해 두면 좋아요.",
    "buy": "하락을 기회로 보신다고 하셨어요. 그래도 한도(15%)를 넘는 하락은 엔진이 줄이려 해요.",
}


def tradeoffs(rows: list[Row], answers: dict) -> list[str]:
    """바꾸면 감수해야 할 점. 답변은 설명에만 쓴다."""
    lines = []
    cash = next((row for row in rows if row.asset == CASH), None)
    if cash and cash.change <= -KEEP_THRESHOLD:
        lines.append(f"현금이 {pp(cash.change)} 줄어 시장이 하락할 때 손실이 더 커질 수 있어요.")
    elif cash and cash.change >= KEEP_THRESHOLD:
        lines.append(f"현금이 {pp(cash.change)} 늘어 시장이 오를 때 덜 오를 수 있어요.")
    risky = [row for row in rows if row.asset != CASH]
    if risky:
        top = max(risky, key=lambda row: row.proposed)
        if top.proposed >= 0.25:
            lines.append(f"{top.asset} 한 자산이 {top.proposed:.0%}를 차지해 쏠림이 커져요.")
    lines.append("조정 후에도 최대 15%까지의 하락은 생길 수 있어요(Safe-Guard 한도).")
    if answers.get("horizon") in HORIZON_NOTE:
        lines.append(HORIZON_NOTE[answers["horizon"]])
    if answers.get("loss") in LOSS_NOTE:
        lines.append(LOSS_NOTE[answers["loss"]])
    return lines


HORIZON = Question(
    "horizon",
    "이 포트폴리오에 넣는 돈은 언제쯤 쓸 계획이에요?",
    "쓰는 시점에 따라 감수할 수 있는 하락이 달라져요.",
    (
        Choice("within_1y", "1년 안에"),
        Choice("1_3y", "1~3년 뒤"),
        Choice("3_5y", "3~5년 뒤"),
        Choice("over_5y", "5년 이상 뒤"),
    ),
)
LOSS = Question(
    "loss",
    "포트폴리오가 잠깐 15% 떨어지면 어떻게 할 것 같아요?",
    "정답은 없어요. 조정안의 하락 폭을 읽을 때 참고할게요.",
    (
        Choice("sell", "팔고 싶을 것 같아요"),
        Choice("hold", "그냥 지켜볼게요"),
        Choice("buy", "더 살 기회로 볼게요"),
    ),
)
COMPARE = Question(
    "compare",
    "지금 비중을 유지하는 안과 엔진이 제안한 안을 비교해볼까요?",
    "자산마다 얼마나 달라지는지 나란히 보여드릴게요.",
    (Choice("compare", "비교해볼게요"), Choice("keep", "지금은 유지할게요")),
)


def drift_question(row: Row) -> Question:
    return Question(
        "drift",
        f"{row.asset} 비중이 제안보다 {abs(row.change) * 100:.1f}%p 높아요. "
        "왜 달라졌는지 같이 볼까요?",
        "가장 크게 벗어난 자산부터 보여드릴게요.",
        (Choice("look", "같이 볼게요"), Choice("later", "나중에 볼게요")),
    )


# 내 정보의 투자 성향 진단 답(0~3)을 가이드 답으로 옮겨 같은 질문을 반복하지 않는다.
PROFILE_HORIZON = {0: "within_1y", 1: "1_3y", 2: "3_5y", 3: "over_5y"}
PROFILE_LOSS = {0: "sell", 1: "sell", 2: "hold", 3: "buy"}


def from_profile(profile) -> dict:
    answers = (profile or {}).get("answers") or {}
    known = {}
    if answers.get("horizon") in PROFILE_HORIZON:
        known["horizon"] = PROFILE_HORIZON[answers["horizon"]]
    if answers.get("loss") in PROFILE_LOSS:
        known["loss"] = PROFILE_LOSS[answers["loss"]]
    return known


def next_question(answers: dict, *, has_proposal: bool, drifted: Row | None) -> Question | None:
    """이미 답했거나 건너뛴 질문은 다시 묻지 않는다."""
    if "horizon" not in answers:
        return HORIZON
    if has_proposal and drifted is not None and "drift" not in answers:
        return drift_question(drifted)
    if has_proposal and "compare" not in answers and "drift" not in answers:
        return COMPARE
    if "loss" not in answers:
        return LOSS
    return None


def answer_label(question_key: str, value: str) -> str:
    for question in (HORIZON, LOSS, COMPARE):
        if question.key == question_key:
            return next((c.label for c in question.choices if c.value == value), value)
    return {"look": "같이 볼게요", "later": "나중에 볼게요"}.get(value, value)


ASSET_NAMES = {
    "SPY": "미국 대형주",
    "IWM": "미국 소형주",
    "EFA": "선진국 주식",
    "EEM": "신흥국 주식",
    "IEF": "미국 중기 국채",
    "TIP": "미국 물가연동채",
    "LQD": "미국 회사채",
    "GLD": "금",
    "DBC": "원자재",
    "VNQ": "미국 리츠",
    "KODEX_200TR": "한국 대형주",
    "KODEX_200": "한국 대형주",
    "KTB10Y": "한국 10년 국채",
    CASH: "현금",
}


def display_name(asset: str) -> str:
    return ASSET_NAMES.get(asset, asset)
