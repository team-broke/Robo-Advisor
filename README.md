<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Robo-Advisor logo" />
</p>

<h1 align="center">Robo-Advisor</h1>
<p align="center"><strong>Tells you whether to rebalance now, and why.</strong><br/>An explainable portfolio management service that combines a reinforcement-learning asset allocation engine with LLM agentic research.</p>

<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a></p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/Python%203.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/Stable--Baselines3%20PPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="Stable--Baselines3 PPO" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js%2015-111111?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 15" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Claude%20Haiku-D97757?style=flat-square&logo=claude&logoColor=white" alt="Claude Haiku" />
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Railway-0B0D0E?style=flat-square&logo=railway&logoColor=white" alt="Railway" />
</p>

<p align="center">
  <a href="https://robo-advisor-production.up.railway.app/"><strong>Live service</strong></a> ·
  <a href="https://robo-advisor-dashboard.up.railway.app/">Analytics dashboard</a> ·
  <a href="docs/report/final-report-review-20261203.pdf">Report (PDF, Korean)</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#key-results">Key results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#tech-stack">Tech stack</a> ·
  <a href="#team">Team</a>
</p>

> The web UI, the experiment report and most documents under `docs/` are written in Korean. This README is the English entry point.

---

## Overview

Robo-Advisor puts the allocation engine's proposal **side by side with your current weights**, and shows what you would give up by switching and why. The user makes the decision; the service never executes trades.

<a href="docs/assets/web-landing.png"><img src="docs/assets/web-landing.png" width="100%" alt="Landing page describing weight proposals and the service flow" /></a>

| Overview | Rebalancing comparison | Performance & risk |
| :---: | :---: | :---: |
| <a href="docs/assets/web-overview.png"><img src="docs/assets/web-overview.png" width="100%" alt="Demo portfolio, guide answer and engine weight proposal" /></a> | <a href="docs/assets/web-compare.png"><img src="docs/assets/web-compare.png" width="100%" alt="Current vs. proposed weights per asset with change and trade-offs" /></a> | <a href="docs/assets/web-performance.png"><img src="docs/assets/web-performance.png" width="100%" alt="PPO cumulative return, strategy comparison, risk metrics and statistical tests" /></a> |

[See all screenshots](#screenshots)

| Feature | Description |
| :--- | :--- |
| Weight proposals | On the first decision day of each month, a PPO policy picks one of 6 allocation modes and outputs target weights for 11 ETFs and cash. If any asset differs by 3%p or more it shows a rebalancing proposal, and if you hold 5%p or more above the proposal it shows an alert first. |
| Explanations | KernelSHAP shows, per asset, which signals (trend, relative trend, volatility, drawdown) moved the weights. |
| Performance comparison | Compares PPO, monthly MVO, monthly equal weight and a KOSPI / S&P 500 50:50 benchmark on 12 metrics and cumulative return curves, under the same execution rules. |
| Research | A LangGraph agent plans → retrieves → verifies → synthesizes over DART filings, Naver News and Hankyung RSS, and cites a source for every claim. |
| Risk monitor | VaR and CVaR at 95%, drawdown from peak, Safe-Guard (MDD 15%) status and news-based risk tags. |
| Chat | A robo-advisor chat (Claude Haiku) that answers only from your holdings and the engine's proposal. |

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.png" />
    <img src="docs/assets/architecture.png" width="100%" alt="Robo-Advisor architecture: users access the Next.js web app and Streamlit dashboard on Railway, both calling FastAPI. FastAPI uses PostgreSQL, the serving bundle and ChromaDB, and calls Claude Haiku through the COPA gateway. DART, Naver News and Hankyung RSS are indexed into ChromaDB, and PyTorch/SB3 PPO and SHAP outputs from the training PC are deployed as a serving bundle." />
  </picture>
</p>

- **Training and serving are separated.** PPO training and SHAP computation run only on the training PC (WSL2, CUDA). The production API does not load checkpoints; it reads a **serving bundle** containing only decision tables, SHAP contributions and metrics, verified by SHA-256. No training or SHAP recomputation happens on the request path.
- **One API, two front ends.** The Next.js web app calls the API only through a same-origin BFF and keeps the session token in an httpOnly cookie. The Streamlit analytics dashboard (8 pages) uses the same FastAPI.
- **Grounded research.** Collected documents are stored as title, 300-character summary, source link and availability time only. The agent uses only documents that were already public at the time of the question.

<sub>The architecture diagram was made with <a href="https://github.com/wp230/stack-diagram">stack-diagram</a>. The HTML source is in <a href="docs/assets">docs/assets</a>.</sub>

## Key results

The service model is a **relative-trend PPO (100k steps, seed 42)**. The results below are for the 2026 out-of-sample period (January–November 2026), evaluated without retraining or tuning.

| Strategy | Sharpe | Cumulative return | MDD |
| :--- | ---: | ---: | ---: |
| **PPO (service model)** | **1.399** | **+30.6%** | 15.2% |
| Monthly MVO | 0.752 | +15.3% | 27.7% |
| Monthly equal weight | 0.071 | −0.3% | 22.9% |
| KOSPI · S&P 500 (KRW) 50:50 | 0.542 | +11.2% | 34.5% |

- Performance targets (Sharpe +0.2 vs. equal weight, cumulative return +10%p vs. market) were met: **+1.33 / +19.3%p** on 2026 alone, **+1.32 / +43.4%p** over the two test windows (2025 and 2026), and **+0.93 / +30.0%p** on average across 5 seeds.
- The three 2018–2023 walk-forward windows **missed** the targets, and 8 of the 11 decisions in 2026 chose the MVO mode. See [Limitations](#limitations).
- The research corpus contains 344 DART filings, 150 Hankyung RSS articles and 1,106 Naver News articles. New research requests are accepted in 4–28 ms and complete in a median of **3.9 s**. When the fast answer is insufficient, the request is automatically re-run on a thorough path; 11 of 12 test questions completed with sources ([#237](https://github.com/team-broke/Robo-Advisor/pull/237)).

## Getting started

### Docker

```bash
cp .env.example .env   # fill in API keys (optional, see comments in the file)
docker compose up --build
```

- Web: http://localhost:3000 (landing, login, home, my assets, profile, chat; see [docs/web.md](docs/web.md))
- API: http://localhost:8000 (Swagger UI at `/docs`)
- Analytics dashboard: http://localhost:8501

`artifacts/`, `models/` and `data/` are mounted read-only under `/app` in the API container. Paths (inside the container) and trusted hashes of precomputed artifacts are set with the `API_*` variables in `.env`; services without them are reported as not loaded, with a reason, on `/health`. The dashboard container has no `robo_advisor` package and talks to the API only via `API_BASE_URL` (`http://api:8000`).

The dashboard requires email sign-up and login. See [docs/accounts.md](docs/accounts.md) for account setup and [docs/railway-deploy.md](docs/railway-deploy.md) for Railway deployment.

### Local development

`./scripts/dev.sh` starts the API (SQLite) and the web app together without Docker. With both running, `python scripts/integration_smoke.py` exercises the API and web BFF end to end against a real serving bundle (decisions, SHAP, backtests, dashboard, account lifecycle, cookie sessions, source checks). It creates and deletes its own test account. Add `--dashboard http://127.0.0.1:8501` to check Streamlit and `--chat` to include LLM chat calls.

### GPU training PC

On WSL Ubuntu with an NVIDIA GPU, activate a Python 3.10 venv, install `requirements.txt`, then run `bash scripts/install_cuda_torch.sh`. It replaces the pinned torch with `torch==<version>+<cuda>` from the CUDA index (default `cu130`; use `--cuda cu128` or `TORCH_CUDA_VARIANT=cu128` to change it). `--dry-run` prints the commands without installing. A real run prints the torch version, CUDA availability and device name, and fails if CUDA is unavailable or the wheel version does not match.

## How it works

### Reward design

All three rewards are applied to the same portfolio trajectory; only the reward formula changes ([`rewards.py`](src/robo_advisor/rl/rewards.py)). $r_t$ is the daily portfolio log return after transaction costs (0.015% commission + 0.05% slippage on turnover).

| Variant | Formula | Intent | Expected weakness |
|---|---|---|---|
| `return` | $r_t$ | Baseline: check that learning works with the simplest objective | Ignores volatility and drawdown, so it may learn risky concentration |
| `sharpe` | $r_t / \max(\sigma_t, 10^{-8})$ | Reward risk-adjusted return at every step | Rewards blow up when $\sigma_t$ is small, which can destabilize training |
| `mdd_penalty` | $r_t - \lambda \cdot MDD_t$ | Penalize drawdown from peak directly, reducing risk before the Safe-Guard (MDD 15%) triggers | A large λ may converge to a passive cash/bond-heavy policy |

- **Log returns** add up over time, so the episode sum of the `return` reward equals the cumulative log return. All three variants start from the same $r_t$.
- **$\sigma_t$** uses up to the previous 20 observations (population std, not annualized) and excludes the current $r_t$, so only information available before that step is used.
- **$MDD_t$ is the current drawdown from peak**, not the running maximum drawdown. A running maximum would never decrease after a deep fall and would not reward recovery.
- **Safe-Guard is a termination condition, not a reward.** Training episodes end when NAV drawdown exceeds 15%. In comparative backtests every strategy is evaluated to the end and the first date it crossed 15% is reported separately.
- **λ selection** ([evaluation protocol](docs/evaluation-protocol.md), section 6): λ ∈ {0.5, 1.0, 2.0} is trained with seed 42 and chosen by Sharpe on the **validation period** (the last year of the training window), never on test results.

### Evaluation setup

252 trading days per year, zero risk-free rate, KRW base currency. Decisions are made at 15:30 Seoul time and executed at the next regular-session open of each market. PPO, MVO and equal weight include transaction costs; the market benchmark is a price index without costs. The model was frozen before the 2026 evaluation, and the 2025 window's daily returns were reproduced to within 1e-12 beforehand.

## Performance

### 12 metrics, 2026 out-of-sample period (2026-01-05 to 2026-11-30, 216 returns)

| Metric | PPO (service model) | Monthly MVO | Monthly equal weight | KOSPI · S&P 500 50:50 |
| :--- | ---: | ---: | ---: | ---: |
| Cumulative return | **30.55%** | 15.29% | −0.33% | 11.25% |
| CAGR | **36.49%** | 18.06% | −0.38% | 13.24% |
| Annual volatility | 24.36% | 26.88% | 18.42% | 32.89% |
| Daily VaR 95% | 2.78% | 3.14% | 1.94% | 3.78% |
| Daily CVaR 95% | 3.85% | 4.05% | 2.68% | 4.52% |
| MDD | 15.18% | 27.72% | 22.91% | 34.46% |
| Sharpe | **1.399** | 0.752 | 0.071 | 0.542 |
| Sortino | **2.003** | 1.056 | 0.101 | 0.759 |
| Calmar | **2.404** | 0.651 | −0.017 | 0.384 |
| Annualized alpha | +24.77% | +8.11% | −6.34% | 0.00% |
| Beta | 0.523 | 0.679 | 0.429 | 1.000 |
| Information ratio | 0.697 | 0.130 | −0.744 | undefined |

Alpha, beta and IR are relative to the market 50:50 benchmark. Per-seed results are in the [relative-trend PPO report](docs/report/w2-relative-trend-100k.md#5-2026-보류-구간), and seed averages and all baseline metrics are in [w2-relative-trend-metrics.json](docs/report/w2-relative-trend-metrics.json).

### Walk-forward validation (Sharpe / cumulative return)

| Window | PPO | MVO | Equal weight | Market 50:50 | Target |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 2018–2019 | 0.24 / +4.2% | 0.03 / −0.5% | 0.70 / +12.5% | 0.38 / +8.3% | Missed |
| 2020–2021 | 0.46 / +13.5% | 0.22 / +4.2% | 0.75 / +24.3% | 0.95 / +45.4% | Missed |
| 2022–2023 | −0.09 / −5.3% | 0.40 / +10.3% | 0.09 / +0.5% | 0.06 / −0.9% | Missed |
| 2025 | 2.87 / +54.7% | 2.38 / +36.2% | 1.53 / +18.9% | 2.31 / +42.5% | Met |
| **2026 out-of-sample** | **1.40 / +30.6%** | 0.75 / +15.3% | 0.07 / −0.3% | 0.54 / +11.2% | **Met** |

<p align="center"><img src="docs/report/figures/trend-learning-curves.png" width="100%" alt="Validation score learning curves every 10k steps for 3 seeds per window" /></p>

Full reproduction steps (training, frozen 2026 evaluation, serving bundle export) are in [section 10 of the relative-trend PPO report](docs/report/w2-relative-trend-100k.md#10-재현-학습-pc).

### Statistical validation (ANOVA, α = 0.05)

| Test | Sample | F | p | η² | Result |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1. Training schedule (3 levels), one-way | 36 test Sharpes (3 schedules × 3 seeds × 4 windows) | 0.032 | 0.969 | 0.002 | Not significant |
| 2. Strategy (PPO, MVO, equal weight), one-way | 86 blocks of 21 trading days across 5 windows | 0.090 | 0.914 | 0.001 | Not significant |
| 2. (sensitivity) Randomized block model | Same blocks shared across strategies | 0.353 | 0.703 | 0.001 | Not significant |
| 3. Strategy × regime: strategy | Blocks × 3 strategies; regimes: 36 up, 36 sideways, 12 down | 0.073 | 0.930 | 0.001 | Not significant |
| 3. Strategy × regime: **regime** | same | 9.422 | **<0.001** | 0.071 | **Significant** |
| 3. Strategy × regime: interaction | same | 0.715 | 0.583 | 0.011 | Not significant |

- Mean block Sharpe was highest for PPO (1.23 vs. 1.09 MVO and 1.02 equal weight), but variation across blocks was large and the strategy difference was **not significant** (Friedman p = 0.921).
- Only the market regime was significant. Tukey HSD: up vs. sideways (adjusted p < 0.001), up vs. down (adjusted p = 0.028).
- Residual normality (Shapiro p < 0.001) and equal variance (Levene p = 0.007) were violated, so results are interpreted conservatively.

## Limitations

| Issue | Cause | Current handling | Next step |
| :--- | :--- | :--- | :--- |
| The initial PPO (directly outputting 12 asset weights) did not beat equal weight (2025 Sharpe 1.503 vs. 1.520) | The policy stayed near equal weight; ~9% cash and daily rebalancing costs dragged performance | Reported execution rules (5%p threshold) separately from PPO's contribution | Switched to the relative-trend PPO, which picks a monthly allocation mode instead |
| Longer training lowered validation scores (50k steps 1.304 → 100k 1.229) | Overfitting to the training period | Select the best validation checkpoint | The service model only adopts models whose selected checkpoint is also at 100k steps |
| Relative-trend PPO missed targets in all three 2018–2023 windows | Below a fixed rule (Sharpe 1.24) and the market (0.95) in the 2020–2021 bull market; MDD 23.4% in 2022–2023, worse than MVO (14.7%) and equal weight (12.7%) | Published alongside the 2026 results | Diagnose mode selection by regime and re-validate with 5 seeds on the official rolling windows |
| 8 of 11 decisions in 2026 chose the MVO mode | A large part of performance comes from MVO allocation and the Safe-Guard | Monthly modes and probabilities are shown in the dashboard and report | Ablation to isolate the contribution beyond MVO |
| Yahoo USD/KRW (`KRW=X`) has 156 days with inconsistent OHLC and 4 days fully missing (2019-09 to 2025) | Errors can propagate into KRW prices of USD assets and their indicators | The snapshot is marked `failed` and blocks training; benchmark FX uses ALFRED DEXKOUS ([source quality report](docs/source-quality-report.md)) | Replace with an official FX source that passes OHLC checks |
| yfinance is an unofficial API and may return different values for the same request | Differences between experiments become untraceable | Raw data is stored as immutable snapshots with SHA-256 manifests ([data snapshot](docs/data-snapshot.md)) | – |

## Tech stack

| Area | Technologies | Used for |
| :--- | :--- | :--- |
| **Reinforcement learning** | PyTorch, Stable-Baselines3 2.3, Gymnasium | Environment with next-open execution and costs, monthly mode-selection PPO, Safe-Guard (MDD 15%), walk-forward and 2026 out-of-sample evaluation |
| **Explainability & statistics** | SHAP, SciPy, statsmodels | KernelSHAP weight contributions, 12 performance metrics, one-way and two-way ANOVA with Tukey HSD |
| **Research** | LangGraph, ChromaDB, Claude Haiku | Plan/retrieve/verify/synthesize agent, time-filtered vector search, mandatory citations, risk tags |
| **Backend** | FastAPI, Pydantic, SQLAlchemy 2.0, PostgreSQL | Decision, explanation, backtest, dashboard, research, account and chat APIs; SHA-256 serving bundle verification; async research jobs |
| **Web** | Next.js 15, React 19, Tailwind CSS 4, Motion | Same-origin BFF, httpOnly session cookie, overview, research, chat and my-assets pages |
| **Dashboard** | Streamlit | 8 pages: home, portfolio, RL performance, SHAP, research, ANOVA, risk monitor, account |
| **Infra & quality** | Railway, Docker, GitHub Actions, pytest, Vitest | 3 images (api, dashboard, web); lint, test and image build CI; required data-leakage check |

## Team

| Role | Member | Responsibilities |
| :--- | :--- | :--- |
| **Team lead · API · analysis** | [@NamJungHyeon](https://github.com/NamJungHyeon) | FastAPI endpoints, MVO backtest, ANOVA samples, PPO explanation wrapper |
| **ML · backend · integration** | [@b0e2](https://github.com/b0e2) | RL environment, PPO and backtests, SHAP and ANOVA, research agent, web and deployment, service model |
| **Data · reinforcement learning** | [@senakim7](https://github.com/senakim7) | Data collection, preprocessing and audits, 12-asset PPO, integrated backtest |
| **Data quality · docs** | [@hayohiyo666-collab](https://github.com/hayohiyo666-collab) | Domain schema, validation and regression tests, requirements traceability, PDF draft |

## Documentation

Detailed documents are in Korean.

- [Korean README](README.ko.md), including the course requirement checklist
- [Evaluation protocol](docs/evaluation-protocol.md)
- [Relative-trend PPO report](docs/report/w2-relative-trend-100k.md)
- [Requirements traceability](docs/requirements-traceability.md)
- [Web app](docs/web.md) · [Accounts](docs/accounts.md) · [Railway deployment](docs/railway-deploy.md)

## Screenshots

Captured from the deployed web app. Pages after login use the demo account's sample portfolio.

<details>
<summary>Show all 9 screenshots</summary>

#### Landing

<a href="docs/assets/web-landing.png"><img src="docs/assets/web-landing.png" width="100%" alt="Landing page describing weight proposals and the service flow" /></a>

#### Overview

<a href="docs/assets/web-overview.png"><img src="docs/assets/web-overview.png" width="100%" alt="Demo portfolio, guide answer and engine weight proposal" /></a>

#### Rebalancing comparison

<a href="docs/assets/web-compare.png"><img src="docs/assets/web-compare.png" width="100%" alt="Current vs. proposed weights per asset with change and trade-offs" /></a>

#### Performance & risk

<a href="docs/assets/web-performance.png"><img src="docs/assets/web-performance.png" width="100%" alt="PPO cumulative return, strategy comparison, risk metrics and statistical tests" /></a>

#### News & filings

<a href="docs/assets/web-research.png"><img src="docs/assets/web-research.png" width="100%" alt="Collected document list and news detail" /></a>

#### Research answer with sources

<a href="docs/assets/web-research-agent.png"><img src="docs/assets/web-research-agent.png" width="100%" alt="Research result citing sources for recent KOSPI risk factors" /></a>

#### Portfolio chat

<a href="docs/assets/web-chat.png"><img src="docs/assets/web-chat.png" width="100%" alt="Chat answering a question about the demo portfolio's risks" /></a>

#### My assets

<a href="docs/assets/web-portfolio.png"><img src="docs/assets/web-portfolio.png" width="100%" alt="Five assets of the demo account and asset class breakdown" /></a>

#### Mobile overview

<a href="docs/assets/web-mobile-overview.png"><img src="docs/assets/web-mobile-overview.png" width="390" alt="Mobile overview with bottom navigation and guide answer" /></a>

</details>

## License

The source code is released under the [MIT License](LICENSE). Collected market data, news articles and filings are not covered by this license and remain subject to each provider's terms of use.

## Disclaimer

This repository was created for **educational and research purposes**. None of the analyses, portfolio weights or research reports constitute investment advice or a solicitation to invest. All investment decisions and their outcomes are solely the user's responsibility. Past backtest performance does not guarantee future returns. Collected market and news data are used only for non-commercial purposes under each provider's terms and are not redistributed.
