"""테마 설정(.streamlit/config.toml)으로 표현할 수 없는 레이아웃·카드 스타일.

색은 테마 변수(--st-*)를 우선 쓰고, 없을 때만 고정값으로 대체해 라이트/다크 모두에서 읽힌다.
key가 있는 컨테이너는 st-key-<key> 클래스로 지정한다.
"""

CSS = """
<style>
.block-container { padding-top: 4.5rem; padding-bottom: 4rem; max-width: 1280px; }
[data-testid="stMetricValue"], .ra-num { font-variant-numeric: tabular-nums; }
[data-testid="stMetric"] label p { font-size: 0.82rem; opacity: 0.78; }

/* 카드: 테두리 컨테이너에 은은한 그림자 */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  box-shadow: 0 1px 2px rgba(11, 11, 11, 0.04);
}

/* 페이지 머리말 */
.ra-eyebrow { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em;
  text-transform: uppercase; color: #2a78d6; margin-bottom: 0.15rem; }
.ra-sub { opacity: 0.72; margin-top: -0.4rem; }

/* 로그인 화면 */
.st-key-auth_hero {
  background: linear-gradient(150deg, #184f95 0%, #2a78d6 55%, #3987e5 100%);
  border-radius: 1.25rem; padding: 2.5rem 2.25rem; color: #ffffff; min-height: 560px;
}
.st-key-auth_hero * { color: #ffffff !important; }
.st-key-auth_hero h1 { font-size: 2.1rem; line-height: 1.3; letter-spacing: -0.01em; }
.ra-feature { display: flex; gap: 0.85rem; align-items: flex-start; margin: 1.1rem 0; }
.ra-feature .ra-ico { flex: none; width: 2.25rem; height: 2.25rem; border-radius: 0.65rem;
  background: rgba(255, 255, 255, 0.16); display: grid; place-items: center; font-size: 1.1rem; }
.ra-feature b { display: block; font-size: 1rem; margin-bottom: 0.1rem; }
.ra-feature span { opacity: 0.86; font-size: 0.9rem; }
.ra-legal { font-size: 0.78rem; opacity: 0.75; margin-top: 2rem; }
.st-key-auth_card { padding: 0.5rem 0.25rem; }

/* 투자 성향 결과 */
.ra-risk { border-radius: 1rem; padding: 1.25rem 1.4rem;
  background: rgba(42, 120, 214, 0.08); border: 1px solid rgba(42, 120, 214, 0.25); }
.ra-risk .ra-risk-type { font-size: 1.6rem; font-weight: 700; color: #2a78d6; }
.ra-scale { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px;
  margin: 0.75rem 0 0.25rem; }
.ra-scale div { height: 8px; border-radius: 4px; background: rgba(137, 135, 129, 0.25); }
.ra-scale div.on { background: #2a78d6; }
.ra-scale-labels { display: grid; grid-template-columns: repeat(5, 1fr);
  font-size: 0.72rem; opacity: 0.7; }

/* 위험 구역 */
.st-key-danger_zone [data-testid="stVerticalBlockBorderWrapper"] {
  border-color: rgba(208, 59, 59, 0.45); }

@media (max-width: 640px) {
  .block-container { padding-top: 3.75rem; }
  .st-key-auth_hero { min-height: auto; padding: 1.75rem 1.5rem; }
  .st-key-auth_hero h1 { font-size: 1.5rem; }
  /* 모바일에서는 소개를 줄여 로그인 폼이 첫 화면에 보이게 한다. */
  .st-key-auth_hero .ra-feature, .st-key-auth_hero .ra-legal { display: none; }
}
</style>
"""
