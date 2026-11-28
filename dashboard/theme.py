"""테마 설정으로 표현할 수 없는 레이아웃·카드 스타일.

장식보다 숫자가 먼저 보이도록 여백과 글자 크기로 위계를 만든다.
key가 있는 컨테이너는 st-key-<key> 클래스로 지정한다.
"""

INK = "#1e2420"
MUTED = "#6b6a63"
GREEN = "#2f7a57"
DOWN = "#b5533c"
CURRENT = "#a39e93"
SURFACE = "#fffdf8"

CSS = """
<style>
.block-container { padding-top: 4.25rem; padding-bottom: 4rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: #faf7f0; }
[data-testid="stMetricValue"], .ra-num { font-variant-numeric: tabular-nums; }
h1, h2, h3 { letter-spacing: -0.015em; }

/* 카드 */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  background: #fffdf8;
}
.ra-muted { color: #6b6a63; font-size: 0.88rem; }
.ra-basis { color: #6b6a63; font-size: 0.82rem; margin-top: 0.25rem; }
.ra-tag { display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 0.1rem 0.5rem;
  border-radius: 999px; border: 1px solid #e6e0d3; color: #6b6a63; margin-right: 0.25rem; }
.ra-tag.demo { border-color: #c08a3e; color: #8a5f22; background: #fbf1df; }

/* 펼친 분석 안의 제목은 작게 */
[data-testid="stExpander"] h3 { font-size: 1.02rem; }
[data-testid="stExpander"] h2 { font-size: 1.15rem; }

/* 판단 한 줄 */
.ra-verdict { font-size: 1.65rem; font-weight: 700; line-height: 1.35; margin: 0.35rem 0 0.2rem; }
.ra-verdict small { display: block; font-size: 1rem; font-weight: 500; color: #4a4a44;
  margin-top: 0.35rem; }

/* 가이드: 점 하나와 질문 */
.st-key-guide { position: sticky; top: 4.25rem; }
.ra-guide-dot { display: inline-block; width: 0.6rem; height: 0.6rem; border-radius: 50%;
  background: #2f7a57; margin-right: 0.5rem; vertical-align: middle; }
.ra-guide-label { font-size: 0.8rem; font-weight: 600; color: #2f7a57; }
.ra-question { font-size: 1.2rem; font-weight: 650; line-height: 1.45; margin: 0.5rem 0 0.25rem; }
.ra-answer { font-size: 0.86rem; color: #4a4a44; padding: 0.35rem 0;
  border-top: 1px dashed #e6e0d3; }
.ra-answer b { color: #1e2420; font-weight: 600; }

/* 비중 비교 표 */
.ra-rows { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
  border: none !important; margin: 0; }
.ra-rows th, .ra-rows td { border-left: none !important; border-right: none !important;
  border-top: none !important; background: transparent; }
.ra-rows th { text-align: right; font-size: 0.75rem; font-weight: 600; color: #6b6a63;
  padding: 0.35rem 0.25rem; border-bottom: 1px solid #e6e0d3; }
.ra-rows th:first-child, .ra-rows td:first-child { text-align: left; }
.ra-rows td { text-align: right; padding: 0.5rem 0.25rem; border-bottom: 1px solid #efeadf;
  font-size: 0.92rem; }
.ra-rows td .ra-ticker { color: #8b897f; font-size: 0.75rem; margin-left: 0.3rem; }
.ra-rows tr.focus td { background: #f3efe4; }
.ra-up { color: #2f7a57; font-weight: 600; }
.ra-down { color: #b5533c; font-weight: 600; }
.ra-flat { color: #8b897f; }
.ra-list { margin: 0.25rem 0 0; padding-left: 1.1rem; }
.ra-list li { margin: 0.3rem 0; line-height: 1.5; }

/* 로그인 */
.st-key-auth_intro { padding: 2.5rem 0.5rem 0 0; }
.ra-hero { font-size: 2.2rem; font-weight: 700; line-height: 1.3; letter-spacing: -0.02em; }
.ra-steps { list-style: none; padding: 0; margin: 1.75rem 0 0; counter-reset: step; }
.ra-steps li { counter-increment: step; display: flex; gap: 0.75rem; margin: 0.9rem 0;
  font-size: 0.98rem; }
.ra-steps li::before { content: counter(step); flex: none; width: 1.6rem; height: 1.6rem;
  border-radius: 50%; border: 1px solid #2f7a57; color: #2f7a57; font-size: 0.8rem;
  font-weight: 700; display: grid; place-items: center; }
.ra-legal { font-size: 0.78rem; color: #8b897f; margin-top: 2rem; }

.st-key-danger_zone [data-testid="stVerticalBlockBorderWrapper"] {
  border-color: rgba(181, 83, 60, 0.45); }

@media (max-width: 640px) {
  .block-container { padding-top: 3.75rem; }
  /* 모바일에서는 질문을 먼저, 그 아래에 결과 카드를 둔다. */
  [data-testid="stHorizontalBlock"]:has(.st-key-guide) { flex-direction: column-reverse; }
  .st-key-guide { position: static; }
  .ra-verdict { font-size: 1.35rem; }
  .ra-hero { font-size: 1.6rem; }
  .st-key-auth_intro { padding-top: 0.5rem; }
}
</style>
"""
