from __future__ import annotations
import os, io, base64, csv, html, re, json, math, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from weasyprint import HTML
import fitz
from PIL import Image, ImageOps, ImageDraw

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'final-report-review-20261203.pdf'
SWEEP=json.loads((ROOT/'2018-sweep-summary.json').read_text(encoding='utf-8'))
WINDOWS=(('w0', 2022), ('w1', 2024), ('w2', 2025))
TREND=json.loads((ROOT/'w2-relative-trend-100k.json').read_text(encoding='utf-8'))
TM=json.loads((ROOT/'w2-relative-trend-metrics.json').read_text(encoding='utf-8'))
def resolve_korean_chart_font():
    """Find a Korean font without bundling/distributing font files."""
    candidates = [
        Path('/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf'),
        Path('/usr/share/fonts/truetype/nanum/NanumGothic.ttf'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        Path('/System/Library/Fonts/AppleSDGothicNeo.ttc'),
        Path.home()/'.fonts'/'NotoSansKR.ttf',
        Path('/mnt/c/Windows/Fonts/malgun.ttf'),
        Path('C:/Windows/Fonts/malgun.ttf'),
        Path('C:/Windows/Fonts/malgunbd.ttf'),
    ]
    for f in candidates:
        if f.exists():
            font_manager.fontManager.addfont(str(f))
            return font_manager.FontProperties(fname=str(f)).get_name()
    raise RuntimeError('Korean system font is required (Nanum/Noto Sans CJK/Malgun Gothic).')
LOCAL_FONT = resolve_korean_chart_font()
plt.rcParams['font.family']=LOCAL_FONT
plt.rcParams['axes.unicode_minus']=False

SRC='https://github.com/team-broke/Robo-Advisor'
PR=lambda i: f'{SRC}/pull/{i}'
issue=lambda i: f'{SRC}/issues/{i}'

def esc(t): return html.escape(str(t))
def p(t): return f'<p>{t}</p>'
def b(t): return f'<b>{esc(t)}</b>'
def source(*prs): return '<div class="source">근거: '+ ' · '.join(f'<a href="{PR(n)}">PR #{n}</a>' for n in prs)+'</div>'
def h2(t): return f'<h2>{t}</h2>'
def h3(t): return f'<h3>{t}</h3>'
def ul(items): return '<ul>'+''.join(f'<li>{x}</li>' for x in items)+'</ul>'
def kpi(items):
    return '<div class="kpis">'+''.join(f'<div class="kpi"><strong>{v}</strong><span>{esc(n)}</span></div>' for n,v in items)+'</div>'
def table(headers,rows,widths=None):
    tb='<table class="data"><thead><tr>'+''.join(f'<th>{esc(v)}</th>' for v in headers)+'</tr></thead><tbody>'
    for i,row in enumerate(rows):tb+='<tr>'+''.join(f'<td>{str(c) if str(c).startswith("<") else esc(c)}</td>' for c in row)+'</tr>'
    return tb+'</tbody></table>'

def report_figure(name, caption):
    return '<figure><img src="figures/'+esc(name)+'" style="width:100%"><figcaption>'+esc(caption)+'</figcaption></figure>'

def expanded_metrics_rows(data):
    percentages = {'cumulative_return', 'cagr', 'volatility', 'var_95', 'cvar_95', 'mdd', 'alpha'}
    metrics = {'cumulative_return':'누적수익률', 'cagr':'CAGR', 'volatility':'연 변동성',
               'var_95':'일간 VaR 95%', 'cvar_95':'일간 CVaR 95%', 'mdd':'MDD',
               'sharpe':'Sharpe', 'sortino':'Sortino', 'calmar':'Calmar',
               'alpha':'연율 Alpha', 'beta':'Beta', 'information_ratio':'Information Ratio'}
    strategies = ('ppo_mean', 'mvo', 'equal_weight', 'benchmark')
    def cell(value, metric):
        if value is None:
            return '정의 불가'
        return format(value, '.2%' if metric in percentages else '.4f')
    return [(label, *(cell(data[name][key], key) for name in strategies)) for key, label in metrics.items()]

def fig_png(labels,series,title=None,ytitle=None,kind='bar',ylim=None,foot=''):
    fig,ax=plt.subplots(figsize=(10,3.8),dpi=155)
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    xs=np.arange(len(labels))
    colors=['#147D85','#6175A5','#BA7B40','#85919C']
    if isinstance(series,dict):
        n=len(series)
        if kind=='line':
            for j,(name,vals) in enumerate(series.items()):
                ax.plot(xs,vals,marker='o',lw=2.3,label=name,color=colors[j%4])
        else:
            w=0.78/n
            for j,(name,vals) in enumerate(series.items()):
                xp=xs+(j-(n-1)/2)*w
                bars=ax.bar(xp,vals,width=w*0.94,label=name,color=colors[j%4])
                for bar,v in zip(bars,vals):
                    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.006 if v>=0 else bar.get_height()-0.035,f'{v:.3f}' if abs(v)<10 else f'{v:.1f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=7.1)
        ax.legend(loc='best',frameon=False,fontsize=8)
    else:
        bars=ax.bar(xs,series,color=[colors[j%4] for j in range(len(labels))],width=.56)
        for bar,v in zip(bars,series): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.009 if v>=0 else bar.get_height()-0.03,f'{v:.3f}',ha='center',fontsize=8)
    ax.set_xticks(xs);ax.set_xticklabels(labels,fontsize=8.2)
    if ylim:ax.set_ylim(*ylim)
    if ytitle:ax.set_ylabel(ytitle,fontsize=8)
    ax.grid(axis='y',alpha=.16);ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,labelsize=8)
    if title:ax.set_title(title,fontsize=12,pad=12,fontweight='bold')
    fig.tight_layout(pad=1.9)
    b=io.BytesIO();fig.savefig(b,format='png',dpi=150,facecolor='white',bbox_inches='tight');plt.close(fig)
    img='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
    return '<figure class="chart"><img src="'+img+'"/>'+(f'<figcaption>{esc(foot)}</figcaption>' if foot else '')+'</figure>'

def blockflow(nodes, foot=None):
    txt='<div class="workflow">'+''.join(f'<div class="node"><b>{esc(a)}</b><small>{esc(z)}</small></div>' + ('<div class="arrow">↓</div>' if i<len(nodes)-1 else '') for i,(a,z) in enumerate(nodes))+'</div>'
    return txt + (f'<p class="note">{foot}</p>' if foot else '')

def call(t,level='note'):
    return f'<aside class="call {level}">{t}</aside>'

pages=[]
def page(section,title,sub,body=None,source_ids=(),nolead=False):
    # 호출은 (섹션, 제목, 부제, 본문) 순서다. 부제를 제목 아래에, 본문을 page-body에 둔다.
    if body is None: body, sub = sub, None
    head=f'<header class="page-head"><div class="numline">{esc(section)} / ROBO-ADVISOR RESEARCH REPORT</div><h1>{title}</h1>'
    if sub:head+=f'<p class="deck">{sub}</p>'
    head+='</header>'
    pages.append(f'<article class="page">{head}<div class="page-body">{body}</div>'+ (source(*source_ids) if source_ids else '')+'</article>')

# 00 COVER
pages.append('''<article class="page cover">
<div class="cover-ribbon">TEAM BROKE · ROBO-ADVISOR / 2026</div>
<div class="cover-top">연구·실험 분석 보고서</div>
<h1>강화학습 기반<br>로보어드바이저<br>실험 결과 및 검증</h1>
<div class="cover-en">PPO · Walk-Forward · Benchmark · SHAP · ANOVA</div>
<div class="cover-rule"></div>
<p class="cover-sub">기존 W2와 확장 W0·W1·W2의 자산배분 실험,<br>상대 추세 PPO 서비스 모델과 통계 검증 결과</p>
<div class="cover-grid"><div><strong>기준일</strong><br>2026.12.03</div><div><strong>확인 범위</strong><br>확장 세 창 · 2026 보류 구간 · ANOVA 3종 · SHAP</div><div><strong>문서 성격</strong><br>비상업 학술 연구 · 제출본</div></div>
<div class="cover-foot">원천 데이터·학습 가중치는 포함하지 않음 · 공인 투자 자문 문서 아님</div>
</article>''')

# 01 EXEC SUMMARY
page('SUMMARY','핵심 요약','검증한 것 · 확인된 성과 · 아직 완성되지 않은 공식 요건',
    kpi([('서비스 모델 2026 Sharpe','1.399'),('동일가중 대비 Sharpe','+1.33'),('시장 대비 누적수익률','+19.3%p')])+
    h2('핵심 결과')+p('2026-12-03부터 서비스 모델은 월별로 6개 배분 모드 중 하나를 고르는 <b>상대 추세 PPO(10만 스텝)</b>다. 재학습 없이 평가한 2026년 1–11월 보류 구간에서 성능 목표 두 가지를 모두 충족했다. 다만 2018–2023 워크포워드 세 창은 목표에 미달했다.')+p('확장 세 창에서 보상 3종과 seed 3개로 27개 모델을 학습했다. 하락장 W0(2022)에서 PPO 누적수익률은 −9.66%, 시장은 −18.91%였다. 세 창의 검정 3에서는 국면 효과만 유의했다(p=0.005).')+
    table(['평가 축','확인 결과'],[
    ('서비스 모델 2026 보류','PPO 1.399 / MVO 0.752 / 동일가중 0.071 / 시장 0.542 · 목표 충족'),
    ('기존 W2 Test 2025','PPO 1.503 / 동일가중 1.520 / MVO 2.377 / 시장 2.312'),
    ('확장 W1 Test 2024','PPO 1.315 / 동일가중 1.322 / MVO 2.015 / 시장 0.953'),
    ('확장 W2 Test 2025','PPO 1.542 / 동일가중 1.520 / MVO 2.377 / 시장 2.312'),
    ('통계적 유의성','확장 보상 One-way p=0.909, 전략 One-way p=0.533 (유의하지 않음)'),
    ('평가 설계','공식 rolling·seed 5개와 구분. W0 학습은 약 3년')])+
    call('<b>보고 원칙</b> 2018년 확장 W0·W1·W2는 공식 고정 길이 rolling 평가가 아닌 <b>시작일 고정 expanding 연구</b>다. 새로운 실험 결과로 기존 평가 규칙을 소급 변경하지 않는다.','warn')+
    p('본 PDF의 숫자는 병합된 GitHub 집계 보고서의 공개 가능한 파생 지표를 요약했다. 원천 가격, 체결 원장, 모델 가중치는 포함하지 않는다.'),source_ids=(168,191,192,224))

# 02 CONTENTS
page('GUIDE','문서 구성 및 판독 안내','8개 필수 섹션과 제출 전 확인 사항',
    table(['섹션','핵심 내용'],[
    ('01. 개요·아키텍처','서비스 구조, 알고리즘 목적, 실험 범위'),
    ('02. 데이터·전처리','자산·환율·관측 시점, W1·W2 입력, 원천 한계'),
    ('03. RL 환경 설계','관측 289차원, 행동 13차원, 비용·Safe-Guard'),
    ('04. 보상함수 실험','3종 보상 비교, N 및 MDD 페널티 λ 민감도'),
    ('05. 백테스트','PPO·MVO·동일가중·시장 50:50, 실행 규칙, 상대 추세 PPO 2026 보류 구간'),
    ('06. SHAP 해석','요인 기여도, SPY logit Force 설명의 범위'),
    ('07. ANOVA','보상·전략·전략×국면 검정과 사후 분석'),
    ('08. 한계·개선','프로토콜 차이, 원천 승인, 차기 보완 순서')])+
    h2('기본 범례')+ul(['<b>기존 W2</b> = 2021년 시작 Train, Validation 2024 / Test 2025; 보상 3종 × seed 3개.','<b>확장 W0·W1·W2</b> = 2018년 시작 고정 Train; Test 2022·2024·2025; 27개 학습.','<b>Val</b> = 모델/보상 선택 구간. <b>Test</b> = 선택 후 평가 구간. 숫자 같아도 역할은 다르다.','<b>SHAP logit</b> = softmax 이전 정책 출력. 실제 보유 비중이나 주문 수량과 구분한다.','<b>상대 추세 PPO</b> = 월별 6개 배분 모드 선택 정책. 10만 스텝 학습, 2026 보류 구간 평가 후 서비스 모델로 채택.'])+
    call('<b>출처 표기</b> 각 페이지 하단 PR 링크는 병합된 실험·분석 문서의 근거다. 새로운 그래프는 공개된 집계값만으로 재작성했으며 원문 그림과 동일한 렌더링은 아니다.'),source_ids=(59,60,191,192))

# CHAPTER1 two pages
page('01 / OVERVIEW','프로젝트 목표와 시스템 범위','Agentic RAG + PPO 자산배분 + 설명가능한 평가',
     p('이 프로젝트는 금융 시계열과 리서치 정보를 결합해 12개 ETF와 현금의 목표 비중을 생성하고, 해당 결정의 근거와 리스크를 조회할 수 있도록 설계했다. <b>정책 결과의 재현성·평가 시점·원천 계보</b>를 중요하게 다룬다.')+
     h2('서비스 처리 단계')+blockflow([
       ('데이터 수집·검증','자산 가격·환율·시장 일정·원천 증빙'),
       ('특성 구성','20일 수익률·RSI·MACD·현재 비중·RiskTag'),
       ('PPO 정책','13차원 목표 비중, 안전 장치, 체결 시차'),
       ('비교·해석','MVO·동일가중·시장 / SHAP·ANOVA'),
       ('API·화면','FastAPI / Next.js·Streamlit 분석 화면')])+
     p('연구용 실험 결과와 운영 가능한 실시간 금융서비스는 구분한다. 모델 로딩, 출처 검증, 승인 여부가 확인되지 않은 경우 해당 서비스나 판정은 미완료로 표시한다.'),source_ids=(152,153,154,192))

page('01 / OVERVIEW','성과 기준과 평가 정책','실험 도중 평가 규칙을 소급 변경하지 않는 원칙',
     table(['구분','사전 평가 규칙'],[
         ('의사결정·체결','서울 15:30 판단 → 시장별 다음 정규장 시가 모의 체결'),
         ('거래 비용','수수료 0.015% + 슬리피지 0.05%, 회전율 기준'),
         ('비교 전략','PPO, 월간 MVO, 월간 동일가중, KOSPI/S&P500(KRW) 50:50'),
         ('공식 Walk-Forward','rolling 4년 Train / 1년 Test, 최소 2개 창'),
         ('공식 반복','보상 3종 × seed 5개 × W1/W2 = 30회'),
         ('성능 목표','PPO – 시장 Sharpe ≥ +0.2 및 누적수익률 ≥ +10%p'),
         ('과제별 별도 목표','PPO – 월간 동일가중 Sharpe ≥ +0.2')])+
     h2('이번 보고서의 실제 연구 경계')+
     p('기존 W2 분석은 2025년 232개 수익률 전이를 사용했다. 확장 W0·W1·W2는 시작일을 2018-02-01에 고정했다. W0는 약 3년을 학습해 과제 예시의 4년과 차이가 있고, 확장 연구는 창마다 seed 3개를 사용했다.')+
     call('공식 성과 목표는 두 기준을 동시에 충족해야 한다. 한 지표가 개선되었다고 최종 달성으로 표시하지 않는다.','warn'),source_ids=(125,171,191,192))

# data 3
page('02 / DATA','자산 유니버스와 데이터 계약','12개 ETF · KRW 기준 · 거래 시점 일관성',
     table(['자산군','대표 심볼·비중 위치','주요 점검'],[
        ('주식','SPY, IWM, EFA, EEM, KODEX 200TR','미국·한국 거래일 정합'),
        ('채권','IEF, TIP, LQD, KTB10Y','시가/종가 이상·금리 특성'),
        ('대체','GLD, DBC, VNQ','배당·분할과 가격 기준'),
        ('현금','CASH (행동 13번째 위치)','현금 수익률 0 / 거래 비용')])+
     h2('수집·가공 조건')+
     ul(['관측 가격은 가용 시각이 확인되거나 보수적으로 추정된 값만 의사결정 전에 사용한다.','미국 자산은 미국 정규장과 한국 15:30의 시차가 있으므로 해당 시점에 이미 이용 가능한 마지막 가격을 선택한다.','원/달러 전환은 KRW/USD 방향의 시점 검증을 수행하며, 평가 이후 공개된 환율을 소급 사용하지 않는다.','기존 및 확장 실험 모두 원천의 사용 범위, 재배포 제한, 가격수익률과 총수익률의 차이를 문서화한다.'])+
     call('연구용 결과는 <b>가격 기준(price-only)</b>이다. 배당·분할을 포함한 ETF 총수익과 시장 가격지수(PR)를 완전히 동등한 기준으로 인증했다고 볼 수 없다.'),source_ids=(140,153,188,192))

page('02 / DATA','W2와 2018년 확장 윈도우','Train / Validation / Test 분리와 입력 행 수',
     table(['연구 구간','Train(PPO 갱신)','Validation','Test','Train 행'],[
       ('기존 W2','2021–2023','2024','2025','714'),
       ('확장 W1','2018-02-01–2022-12','2023','2024','1,172'),
       ('확장 W2','2018-02-01–2023-12','2024','2025','1,409')])+
     fig_png(['기존 W2','확장 W1','확장 W2'],[714,1172,1409],title='학습 데이터 행 수',ytitle='Train rows',ylim=(0,1550),foot='보고된 Train 행 수를 재작성. 확장 창은 시작일 고정(expanding)이다.')+
     h2('변경 범위')+
     p('W1·W2에서 먼저 18개 실행을 완료했다. W0는 2018-02–2020-12 학습, 2021년 Validation, 2022년 Test로 같은 보상·seed 9개를 추가해 총 27개를 비교했다. 공통 학습 설정은 10만 스텝, lookback 20, λ 1.0, 정책·가치망 [256,256]이다.')+
     call('Validation에서 보상과 체크포인트를 선택하고, Test 결과로 보상 선택을 뒤집지 않았다. 다만 Test 2024·2025는 전체 프로젝트에서 반복 관측된 연구 구간이라는 한계가 있다.'),source_ids=(188,189,191))

page('02 / DATA','검증 절차와 남은 원천 한계','원본을 임의로 수정하지 않는 계보 관리',
     kpi([('기존 W2 대조 결정','1,216/1,216'),('KRX 세션','1,260/1,260'),('환율 관측','1,330/1,330')])+
     h2('확장 테이프 생성 결과')+
     ul(['미국 세션 1,290/1,290, KRX 세션 1,260/1,260, 결정 1,216/1,216 및 FX 1,330/1,330 대조 일치.','장기 테이프 전체 의사결정은 1,924개(2017-11-22–2025-12-30).','KTB10Y 결측 또는 비정상 32일을 네이버 금융의 같은 분배 구간 가격 비율로 복원했다. 해당 조치는 연구용 파생값의 근거로 남긴다.','원시 Yahoo의 이상값은 원천 감사에서 계속 표시한다. KRX 원시 OHLC의 독립 재확인과 이용 근거는 여전히 제한적이다.'])+
     h2('학습 입력 탐색 분석')+
     p('확장 W2의 2018–2023 학습 구간은 1,409행·12자산이며 수익률 패널에 빈 셀은 없었다. 자산별 일별 수익률 표준편차는 0.41–1.73%(중앙값 1.28%)로, 자산별 위험 수준이 달랐다.')+
     h2('승인·공개 범위')+
     p('실행은 허용된 연구 설정과 파일 해시를 통해 재현한다. <b>training_approved=false</b>는 기술적 학습 실행과 별개로, 원천의 정식 검증·승인이 완료되지 않았음을 뜻한다.')+
     call('공개 문서에는 집계 지표·시각화 등 파생 결과만 포함한다. 원천 CSV, 주문 원장, 모델 가중치, 외부 이용권한이 명확하지 않은 데이터는 공개하지 않는다.','warn'),source_ids=(188,189,192))

# RL 2
page('03 / RL','PPO 상태·행동·보상','관측 차원 289 / 행동 차원 13',
     table(['구성','설명'],[
       ('관측','20일 × 12자산 수익률 240개 + 현재 비중 13 + RSI 12 + MACD 12 + 리스크 점수 12 = 289차원'),
       ('행동','12개 자산과 현금의 13차원 logit → softmax → 목표 비중'),
       ('체결','한국 15:30 판단 후 시장별 다음 정규장 시가, 수수료·슬리피지 차감'),
       ('기본 보상','비용 반영 일별 포트폴리오 로그수익률'),
       ('Safe-Guard','학습 중 NAV 기준 MDD 15% 초과 시 에피소드 종료')])+
     h2('환경에서 구분해야 할 상태')+
     blockflow([('관측 시점','이미 형성되고 이용 가능한 가격·FX'),('의사결정','정책이 현재 목표 비중을 계산'),('체결 시점','시장별 다음 정규장 시가'),('보상 전이','체결 뒤 NAV 변동 및 비용 측정')])+
     p('관측이 있다고 바로 거래가 이뤄지는 것은 아니다. 미체결 시 기존 수량을 유지하며, 앞으로 발생할 매도 대금을 현재 주문에 당겨 쓰지 않는다.'),source_ids=(153,168))

page('03 / RL','학습 조건과 안정성 검사','하이퍼파라미터 · Safe-Guard · 조기 모델 선택',
     table(['항목','기존 W2 기준'],[
       ('학습 알고리즘','PPO / Stable-Baselines3, CPU'),
       ('학습률','3e-4'),('n_steps × 환경','512 × 8 = 4,096'),('배치 / epoch','1,024 / 10'),
       ('γ / GAE λ / clip','0.99 / 0.95 / 0.2'),('정책·가치망','[256,256]'),
       ('요청 / 실제 스텝','100,000 / 102,400'),('모델 선택','Validation Sharpe 최고점 checkpoint')])+
     h2('관찰된 학습 문제')+
     p('기준 실행의 Validation Sharpe는 5만 스텝 1.304 이후, 10만 1.246, 최종 102,400 스텝 1.229로 떨어졌다. 별도 100만 스텝 시험에서는 2.5만 스텝 시점 1.321 근처에서 마지막 −0.059까지 하락했다.')+
     p('학습 구간 에피소드 보상이 개선되어도 Validation 성과가 감소할 수 있으므로, <b>학습 보상 상승 = 일반화 성공</b>으로 해석하지 않았다.')+
     call('학습 Safe-Guard 종료 15%는 비교 백테스트를 중간 종료시키는 것과 다르다. 비교의 MDD 초과 시점은 별도 보고한다.'),source_ids=(168,170,172))

# rewards 4
page('04 / REWARD','세 보상 함수의 설계','모든 보상은 같은 비용 반영 로그수익률에서 출발',
     table(['보상 함수','핵심 수식(개념)','확인하려는 효과'],[
       ('return','rₜ','누적 수익 극대화 기준'),
       ('sharpe','rₜ / max(σₜ, 1e−8)','변동성 대비 수익'),
       ('mdd_penalty','rₜ − λ × 현재 낙폭','낙폭에 직접 벌점')])+
     h2('변경하지 않은 공통 조건')+
     ul(['기존 W2 실험: 3개 보상 × seed 42·123·2024 = 9개 학습, 공통 10만 스텝 및 평가 정책.','Validation 2024에서 seed 평균 Sharpe가 높은 보상을 선택했다.','원본 W2에서는 return을 선택했고, 확장 세 창 평균에서는 sharpe를 선택했다.','확장 27개 실험은 기존 W2와 별도 집계했다.'])+
     call('<b>보상 선택 원칙</b> Test 2025에서 더 높게 나온 보상으로 선택을 바꾸면 사전 검증 설계를 훼손하므로 그렇게 하지 않는다.'),source_ids=(168,191))

page('04 / REWARD','기존 W2 보상 비교','Validation에서는 return, Test에서는 mdd_penalty 평균 Sharpe 최고',
     fig_png(['return','sharpe','mdd_penalty'],{'Validation':[1.292,1.287,1.266],'Test':[1.503,1.517,1.549]},title='기존 W2 보상별 seed 3개 평균 Sharpe',ytitle='Sharpe',ylim=(0,1.8),foot='W2 기존 연구 PR #168 수치 재구성. Test 최고를 보상 선택에 이용하지 않음.')+
     table(['보상','Val 평균','Test 평균','Test 수익률','Test MDD'],[
       ('return','1.292','1.503','15.96%','7.90%'),('sharpe','1.287','1.517','16.12%','7.94%'),('mdd_penalty','1.266','1.549','16.45%','7.85%')])+
     p('세 보상 간 Test 평균 Sharpe 차이의 최대값은 약 0.05로, 같은 보상 내 seed에 따른 차이보다 작았다. 초기 실험에서 나타난 보상 순위는 정책의 안정된 우열을 확정하는 증거가 아니다.'),source_ids=(168,192))

page('04 / REWARD','확장 W2 보상별 학습 곡선','보상별 3 seed · 1만 스텝 간격',
     report_figure('w2-2018-reward-learning-curves.png','실선은 seed 평균, 음영은 seed 최솟값과 최댓값이다.')+
     p('각 실행의 완료 에피소드 이동평균 보상을 공통 스텝에 선형 보간했다. 보상별 수식과 스케일이 달라 패널 사이의 보상 높이는 직접 비교할 수 없다.')+
     p('보상 선택은 같은 단위인 Validation Sharpe 평균을 기준으로 했다. 관측 기간과 λ는 각각 별도 실험에서 비교했다.'),source_ids=(189,191))

page('04 / REWARD','관측 기간 N 선택','20일 · 40일 · 60일 민감도',
     fig_png(['N=20','N=40','N=60'],{'Val Sharpe':[1.292,1.245,1.223],'Test Sharpe':[1.503,1.457,1.383]},title='관측 기간별 Sharpe',ytitle='Sharpe',ylim=(0,1.72),foot='PR #186의 seed 평균 집계값 재구성.')+
     table(['관측 일수','입력 차원','Validation Sharpe','Test Sharpe'],[
       ('20일','289','1.292','1.503'),('40일','529','1.245','1.457'),('60일','769','1.223','1.383')])+
     h2('해석')+
     p('이 연구 설정에서는 20일이 Validation에서 가장 좋은 점수를 보였다. 관측 일수가 길어질수록 입력 차원은 증가했지만 성능은 하락했다. 데이터가 714거래일인 한정된 학습 환경에서 더 긴 이력의 신호가 유용하다고 보기 어렵다.')+
     call('이는 관측 길이 선택에 관한 연구 결과이며, 관측 차원 증가가 성능 하락의 유일한 원인이라는 인과 검증은 아니다.'),source_ids=(183,186))

page('04 / REWARD','MDD 페널티 λ 분석','낙폭 제어의 한계와 공식 후보 구분',
     fig_png(['0.5','1.0','2.0','5.0'],{'Validation MDD (%)':[4.96,5.08,5.03,4.90],'Test MDD (%)':[7.84,7.85,7.92,7.75]},title='λ별 MDD 비교 (낮을수록 작은 낙폭)',ytitle='MDD %',ylim=(0,9.3),foot='PR #186 수치 재구성. λ=5.0은 공식 후보 밖의 추가 탐색 값.')+
     table(['λ','Val Sharpe','Val MDD','Test Sharpe','Test MDD'],[
       ('0.5','1.254','4.96%','1.522','7.84%'),('1.0','1.266','5.08%','1.549','7.85%'),('2.0','1.272','5.03%','1.517','7.92%'),('5.0','1.293','4.90%','1.444','7.75%')])+
     p('λ를 0.5에서 5.0까지 바꿨지만 Validation MDD 범위는 4.90–5.08%, Test MDD는 7.75–7.92%에 머물렀다. 명확한 보상-위험 트레이드오프가 확인되지는 않았다.')+
     call('공식 후보는 λ = {0.5, 1.0, 2.0}이고 단일 seed(42) Validation 비교에서 1.0이 가장 높았다. 세 seed 평균에서 5.0의 Val이 높은 탐색 결과와 별개로 표기한다.'),source_ids=(183,186,192))

# backtest 4
page('05 / BACKTEST','기존 W2 전략별 성능지표','동일 수익률 전이 232개, 공통 시각·비용 기준',
    table(['지표','PPO 3 seed','MVO','동일가중','시장 50:50'],[
       ('누적수익률','15.96%','30.49%','17.23%','42.54%'),('CAGR','17.45%','33.52%','18.85%','46.96%'),
       ('연 변동성','11.10%','12.50%','11.83%','17.31%'),('일간 VaR 95%','1.01%','1.20%','1.11%','1.62%'),
       ('일간 CVaR 95%','1.62%','1.88%','1.73%','2.40%'),('MDD','7.90%','4.79%','8.35%','15.11%'),
       ('Sharpe','1.5031','2.3766','1.5197','2.3118'),('Sortino','2.3038','3.6375','2.3059','3.5117'),
       ('Calmar','2.2079','6.9982','2.2583','3.1072'),('연율 Alpha','−4.05%','+13.89%','−4.00%','0.00%'),
       ('Beta','0.5185','0.3952','0.5491','1.0000'),('Information Ratio','−2.2010','−0.6968','−2.0979','N/A')])+
    h2('평가 기준')+
    p('선택된 기존 W2 기본 PPO는 동일가중 대비 Sharpe −0.0166, 시장 대비 −0.8087, 시장 대비 누적수익률 −26.58%p다. 해당 비교는 과제 및 팀 성능 목표에 미달한다.')+
    call('시장 벤치마크는 거래비용이 없는 가격지수 기준. PPO·MVO·동일가중의 거래비용은 해당 전략의 일별 수익률에 반영됐다.'),source_ids=(168,171,192))

page('05 / BACKTEST','확장 W1·W2 성과 비교','2018년부터 학습 시작 · 보상 sharpe 선택',
     fig_png(['W1 Test 2024','W2 Test 2025'],{'PPO':[1.315,1.542],'MVO':[2.015,2.377],'동일가중':[1.322,1.520],'시장':[0.953,2.312]},title='확장 모델과 비교 전략의 Test Sharpe',ytitle='Sharpe',ylim=(0,2.8),foot='PR #191 확장 실험의 비교 지표를 재구성. 동일평가일 기준.')+
     table(['윈도우','PPO 수익률','동일가중 수익률','시장 수익률'],[
       ('W1 Test 2024','12.57%','13.70%','12.48%'),('W2 Test 2025','16.81%','17.23%','42.54%')])+
     p('W1은 PPO가 시장보다 Sharpe +0.36 높지만, 누적수익률은 +0.09%p만 높았다. W2는 PPO가 동일가중보다 Sharpe 약 +0.023 높은 반면 시장·MVO보다 낮았다.')+
     call('W1 시장 대비 Sharpe 조건 하나만 충족했을 뿐 누적수익률 +10%p 조건을 동시 달성하지 못했다. 공식 두 창 연속·seed 5개 판정과 동일하지 않다.'),source_ids=(188,189,191))

for window, year in WINDOWS:
    aggregate = json.loads((ROOT / f'2018-{window}-aggregate.json').read_text(encoding='utf-8'))
    w0_note = (
        p('2022년 하락장에 PPO 누적수익률은 −9.66%, 시장은 −18.91%로 손실이 9.25%p 작았다. '
          'W0 학습은 약 3년이며 과제 예시의 4년보다 짧다.')
        if window == 'w0' else ''
    )
    page('05 / BACKTEST', f'확장 {window.upper()} 전략별 12개 지표', f'Test {year} · 공통 전이 {aggregate["transitions"]}개',
         table(['지표','PPO 3 seed','MVO','동일가중','시장 50:50'], expanded_metrics_rows(aggregate))+
         p('PPO는 seed별 지표를 계산한 뒤 평균했다. 시장을 자기 자신과 비교한 Information Ratio는 초과수익 변동성이 0이므로 정의되지 않는다.')+
         w0_note,
         source_ids=(217,) if window == 'w0' else (191,197))

page('05 / BACKTEST','거래 규칙의 효과 분해','실행 규칙이 만든 개선과 PPO 학습 효과를 구별',
     table(['Test 2025 비교','Sharpe','동일가중 대비'],[
        ('월간 동일가중','1.520','기준'),('PPO 기본','1.503','−0.017'),
        ('동일가중 + 5%p 문턱','1.634','+0.114'),('13칸 균등 + 5%p 문턱','1.662','+0.142'),
        ('PPO + 현금 유지 + 5%p 문턱','1.732','+0.213')])+
     h2('무엇이 개선을 만들었나?')+
     p('기존 PPO의 성과 저하 원인을 현금 유지, 일간 리밸런싱·비용, 비중 기울기 효과로 분해했다. 누적수익률 격차는 현금 약 9% 보유의 영향이 컸고, Sharpe 격차는 일간 리밸런싱 관련 영향이 컸다.')+
     p('같은 5%p 거래 문턱을 동일가중에 적용해도 Test Sharpe가 +0.114 상승했다. PPO와 같은 규칙의 동일가중 사이에 남는 차이는 약 +0.07~+0.10 수준이었다.')+
     call('<b>표기 원칙</b> 1.732는 단독 PPO 성과가 아니라 <b>PPO + 실행 규칙</b> 성과다. 평가가 여러 번 관측된 Test 구간이라는 한계도 공개한다.','warn'),source_ids=(174,192))

page('05 / BACKTEST','추가 실험이 보여준 제한','Tilt·경량화·신호 예측력 검증',
     table(['검증 내용','핵심 결과','해석'],[
       ('Tilt (3설정×3 seed)','선택 T1 Test 1.579 / 동일문턱 EW 1.565','PPO 순수 추가분 +0.014'),
       ('경량화 [32,32]','Val 최고 1.3323 / Test 1.497','Test에서 EW 1.520 미달'),
       ('5일 반전 신호','Val IC +0.314 (t=+3.42)','통계적 신호 일부 확인'),
       ('5일 반전 실제 규칙','Test Sharpe 1.319','다음 시가 체결·비용 후 EW 미달')])+
     h2('실험들의 공통 해석')+
     p('학습 과적합의 극단적인 붕괴는 Tilt처럼 행동 범위를 좁힐 때 줄어들었다. 그러나 정책이 동일가중에서 크게 벗어나지 않아 학습 자체로 얻는 초과성과는 제한적이었다.')+
     p('신경망을 축소하거나 입력 신호를 관찰하는 것만으로 성과가 일관되게 개선되지는 않았다. 데이터·관측 주기·보상·거래 정책의 결합을 분리해서 실험해야 한다.')+
     call('이 페이지는 후속 연구의 결과를 요약한 것으로, W2 기본 모델 평가와 동일한 정책·실행 조건을 공유하지 않는 항목은 직접적인 우열로 해석하지 않는다.'),source_ids=(174,178,179,181))


# 상대 추세 PPO (서비스 모델) 3
MODE_ROWS=[('balanced','SPY·KODEX 200 50:50'),('fast_trend','21일 지수가중·63일 상대추세로 SPY 10–90%'),('slow_trend','63일 상대추세로 SPY 15–85%'),
           ('defensive_trend','fast_trend + 시장 추세 음수면 변동성 목표로 위험자산 축소'),('trend_mvo','fast_trend와 월간 MVO 절반씩'),('diversified','월간 MVO')]
page('05 / BACKTEST','서비스 모델: 상대 추세 PPO','월 1회 6개 배분 모드 중 하나를 선택 · 10만 스텝',
     table(['모드','배분 방식'],MODE_ROWS)+
     table(['구성','설명'],[
       ('관측 27차원','추세·변동성·낙폭·환율·상대추세 12 + 현재 비중 12 + 시장 추세·포트폴리오 낙폭·Safe-Guard 상태 3'),
       ('행동','Discrete(6): 위 모드 중 하나. 결정은 매월 첫 결정일'),
       ('보상','월간 로그수익률×100 − 25 × 고점 대비 낙폭 증가분'),
       ('Safe-Guard','고점 대비 15% 하락 시 현금, 21거래일 냉각과 단기 추세 회복 뒤 월초 재진입'),
       ('선택','4개 창 × seed 3개, 단일 10만 스텝 체크포인트, 2024 Validation으로 seed 선택')])+
     call('채택 기준은 학습 전에 정했다: 선택 체크포인트 10만 스텝 이상, 2026 보류 구간에서 동일가중 대비 Sharpe +0.2와 시장 대비 누적수익률 +10%p 동시 충족, MVO를 그대로 따르지 않음.'),
     source_ids=(222,224))

WF_LABEL={'2018-2019':'2018–19','2020-2021':'2020–21','2022-2023':'2022–23','2025-replay':'2025'}
wf_rows=[]
for key,label in WF_LABEL.items():
    v=TREND['walk_forward'][key]; pp=v['ppo']
    cell=lambda x:f"{x['sharpe']:.2f} / {x['cumulative_return']*100:+.1f}%"
    ok=pp['sharpe_delta']>=0.2 and pp['return_delta']>=0.1
    wf_rows.append((label,cell(pp),cell(v['mvo']),cell(v['equal']),cell(v['market']),f"{pp['sharpe_delta']:+.2f} / {pp['return_delta']*100:+.1f}%p",'충족' if ok else '미달'))
H=TREND['holdout_2026']['score']
wf_rows.append(('2026 보류',f"{H['ppo']['sharpe']:.2f} / {H['ppo']['cumulative_return']*100:+.1f}%",'0.75 / +15.3%',f"{H['equal']['sharpe']:.2f} / {H['equal']['cumulative_return']*100:+.1f}%",f"{H['market']['sharpe']:.2f} / {H['market']['cumulative_return']*100:+.1f}%",f"{H['ppo']['sharpe_delta']:+.2f} / {H['ppo']['return_delta']*100:+.1f}%p",'충족'))
page('05 / BACKTEST','상대 추세 PPO 워크포워드와 2026 보류 구간','Sharpe / 누적수익률 · 목표 차이는 동일가중 대비 Sharpe / 시장 대비 누적',
     fig_png(list(WF_LABEL.values())+['2026 보류'],
             {'PPO':[TREND['walk_forward'][k]['ppo']['sharpe'] for k in WF_LABEL]+[H['ppo']['sharpe']],
              'MVO':[TREND['walk_forward'][k]['mvo']['sharpe'] for k in WF_LABEL]+[0.752],
              '동일가중':[TREND['walk_forward'][k]['equal']['sharpe'] for k in WF_LABEL]+[H['equal']['sharpe']],
              '시장':[TREND['walk_forward'][k]['market']['sharpe'] for k in WF_LABEL]+[H['market']['sharpe']]},
             title='상대 추세 PPO와 비교 전략의 Sharpe',ytitle='Sharpe',ylim=(-0.9,3.2),foot='w2-relative-trend-100k.json 집계값. 2026 보류 구간은 동결 모델을 재학습 없이 평가.')+
     table(['구간','PPO','MVO','동일가중','시장 50:50','목표 차이','판정'],wf_rows)+
     p('2026 보류 구간에서는 두 목표를 모두 충족했다. 2018–2023 세 창은 미달했고 2025 창만 충족했다. 같은 창에서 1만 간격 격자 학습(6만 선택)보다 2018–2023 세 창 모두 나았다.')+
     p('평가 프로토콜대로 seed 42–46을 각각 학습해 두 테스트 창(2025·2026)을 이어 붙인 2년으로 판정하면, 5개 seed 평균이 동일가중 대비 Sharpe <b>+0.93</b>, 시장 대비 누적수익률 <b>+30.0%p</b>로 목표를 달성했고 5개 seed 모두 두 기준을 넘었다.')+
     call('평가 전에 2025 창 일별 순수익률을 1e-12 이내로 재현해 동결 모델과 입력을 확인했다. 2026 보류 구간은 11번의 월간 결정이라 표본이 작다.','warn'),
     source_ids=(222,224))

M12=TREND['holdout_2026']['metrics_12']
PCT={'cumulative_return','cagr','volatility','var_95','cvar_95','mdd','alpha'}
LAB={'cumulative_return':'누적수익률','cagr':'CAGR','volatility':'연 변동성','var_95':'일간 VaR 95%','cvar_95':'일간 CVaR 95%','mdd':'MDD','sharpe':'Sharpe','sortino':'Sortino','calmar':'Calmar','alpha':'연율 Alpha','beta':'Beta','information_ratio':'Information Ratio'}
fmt=lambda k,v:format(v,'.2%' if k in PCT else '.3f')
modes={}
for d in TREND['decisions']: modes[d['mode']]=modes.get(d['mode'],0)+1
page('05 / BACKTEST','2026 보류 구간 12개 지표와 월별 결정','2026-01-05–2026-11-30 · 수익률 관측 216개',
     table(['지표','PPO','MVO','동일가중'],[(LAB[k],fmt(k,M12['ppo'][k]),fmt(k,M12['mvo'][k]),fmt(k,M12['equal_weight'][k])) for k in LAB])+
     table(['결정 시기','고른 모드','최대 확률','Safe-Guard'],[
         ('2026-01–08 (8회)','diversified (MVO)',f"{min(d['top_probability'] for d in TREND['decisions'][:8]):.2f}–{max(d['top_probability'] for d in TREND['decisions'][:8]):.2f}",''),
         *[(d['as_of'][:10],d['mode'],f"{d['top_probability']:.2f}",'작동 중' if d['safeguard_active'] else '') for d in TREND['decisions'][8:]]])+
     p(f"11번 결정 중 MVO 모드(diversified)가 {modes.get('diversified',0)}번이다. 9월에 slow_trend를 골랐고 Safe-Guard가 2026-09-16에 작동했다. 기본 256스텝 모델(MVO 모드만 선택)과 일별 수익이 다른 날은 216일 중 26일이다.")+
     call('MVO와 동일가중은 Safe-Guard 없이 같은 실행 규칙으로 평가했다. 성과의 상당 부분이 MVO 배분과 Safe-Guard에서 나왔으므로, PPO 모드 선택 자체의 기여는 작다.','warn'),
     source_ids=(224,))

WL=list(TM['metrics_12'])
pc=lambda v:'정의 불가' if v is None else f'{v*100:.2f}%'
nm=lambda v:'정의 불가' if v is None else f'{v:.3f}'
page('05 / BACKTEST','서비스 모델 창별 12개 지표와 학습 곡선','PPO = 창별 Validation 선택 seed · 2026은 seed 42',
     table(['창','Sharpe','누적','CAGR','변동성','MDD','VaR','CVaR','Sortino','Calmar','Alpha','Beta','IR'],
           [(w,nm(m['sharpe']),pc(m['cumulative_return']),pc(m['cagr']),pc(m['volatility']),pc(m['mdd']),pc(m['var_95']),pc(m['cvar_95']),nm(m['sortino']),nm(m['calmar']),pc(m['alpha']),nm(m['beta']),nm(m['information_ratio'])) for w in WL for m in [TM['metrics_12'][w]['ppo_service']]])+
     report_figure('trend-learning-curves.png','창별 seed 3개를 1만 스텝마다 Validation으로 평가한 점수(1만 간격 격자 실행).')+
     p('2018–19 창은 세 seed가 같은 점수로 수렴했고, 2022–23 창은 6만 스텝 이후 점수가 떨어진 채 유지됐다. 2025 창은 대부분 양수 구간에 머물렀다. Alpha·Beta·IR은 시장 50:50 대비다.'),
     source_ids=(224,))


# shap 2
page('06 / SHAP','정책 출력의 SHAP 설명','기여도 계산은 정책 logit에 대한 설명',
     table(['특성 그룹','특성 수','평균 |SHAP| 기여 비율','특성 1개당 비율'],[
       ('20일 수익률','240','48.4%','0.20%'),('RSI','12','46.7%','3.89%'),
       ('현재 비중','13','3.0%','0.23%'),('MACD','12','2.0%','0.16%'),('리스크 점수','12','0.0%','0.00%')])+
     fig_png(['수익률','RSI','비중','MACD','RiskTag'],[48.4,46.7,3.0,2.0,0.0],title='특성 그룹별 SHAP 절대기여도 (%)',ytitle='평균 절대기여도 비중 (%)',ylim=(0,58),foot='기존 W2 seed 42 KernelSHAP 그룹 요약값을 재작성.')+
     p('13개 출력 × Test 결정 233개를 설명했다. Train 배경 64개, KernelSHAP 표본 1,000개를 사용했으며, 기준값과 기여도 합은 정책 평균 logit을 근사했다.')+
     call('RiskTag 기여도가 0인 이유는 실험 입력에서 리스크 태그가 없어서 점수가 0이었기 때문이다. “RiskTag 기능이 무의미하다”는 결론이 아니다.'),source_ids=(168,192))

page('06 / SHAP','SPY Force Plot의 검증 경계','SPY 출력 logit: 기준값 0.076490 → 0.030829',
     kpi([('기준 logit','0.076490'),('SHAP 순기여','−0.045661'),('최종 logit','0.030829')])+
     h2('원자료에 근거한 설명')+
     p('기존 W2의 seed 42 체크포인트를 사용했다. 2025-01-02 15:30 KST 첫 Test 결정에서 SPY 출력의 기준 logit은 0.076490이었고, 긍정·부정 SHAP 기여도 합계를 더하면 0.030829로 재구성된다.')+
     table(['합산 요소','값'],[('기준값','+0.076490'),('양의 기여도 합','+0.155825'),('음의 기여도 합','−0.201486'),('예측 logit','+0.030829')])+
     p('전체 시점의 기준값 + 기여도 합과 예측 logit의 최대 절대 오차는 약 5.98 × 10⁻⁸이었다. 원본 피처 값이 공개 자료에 없으므로 개별 피처의 실제 원값을 PDF에 임의로 넣지 않았다.')+
     call('<b>의미</b> SHAP Force Plot은 softmax 전 Gaussian 정책 평균 출력의 설명이다. 13개 logit으로 softmax 후 만든 목표 비중 및 체결 뒤 실제 보유 비중과는 다른 단계다.'),source_ids=(190,192))

page('06 / SHAP','확장 W2 서빙 모델의 SPY 기여도','seed 2024 · 첫 Test 결정 2025-01-02 15:30 KST',
     report_figure('w2-2018-spy-shap-force.png','상위 8개 기여도와 나머지 기여도의 합을 표시했다. 단위는 정책 평균 logit이다.')+
     p('서빙 결정표와 같은 체크포인트를 사용했다. 233개 결정의 289개 기여도를 검증했고, 기준값과 기여도 합은 예측에 최대 절대오차 6.02×10⁻⁸ 이내로 일치했다.')+
     p('이 그림은 추천 근거의 추적을 돕는다. 최종 비중은 모든 출력의 softmax와 체결 과정을 거치므로, SPY 한 출력의 기여도만으로 주문량을 해석할 수 없다.'),
     source_ids=(190,197))


G=TREND['shap_group_share']; GL={'trend':'추세','relative_trend':'상대추세','risk':'위험(변동성·낙폭)','state':'상태','weights':'현재 비중','fx':'환율'}
SL=TREND['shap_latest']
page('06 / SHAP','서비스 모델(상대 추세 PPO)의 SHAP','출력: 모드 확률로 가중한 자산별 기대 목표 비중',
     report_figure('trend-shap-summary.png','2026 결정 11개 × 출력 12개. KernelSHAP 배경 64행, nsamples 1,000.')+
     report_figure('trend-shap-force.png','2026-11-02 SPY 목표 비중의 상위 기여 특성.')+
     table(['그룹','특성 수','비중'],[(GL[k],str(G[k]['features']),f"{G[k]['share']*100:.1f}%") for k in G])+
     p(f"2026-11-02 {SL['output']} 목표 비중의 기준값은 {SL['base_value']:.3f}, 예측은 {SL['prediction']:.3f}다. KODEX 200 252일 추세가 {SL['force'][0]['contribution']:+.3f}로 가장 크게 낮췄고, 시장 낙폭({SL['force'][1]['contribution']:+.3f})과 SPY 63일 추세({SL['force'][2]['contribution']:+.3f})가 높였다.")+
     call('기존 모델의 SHAP은 softmax 전 logit을 설명했지만, 이 모델은 목표 비중 단위로 설명한다. 결정마다 모드별 비중이 달라 기준값을 결정별로 저장했고, 기여도 합과 예측의 차이가 1e-6 이내인지 검사했다.'),
     source_ids=(224,))

T1=TM['test1_schedule']['effects'][0]; T2=TM['test2_strategy']['effects'][0]
T3={e['effect']:e for e in TM['test3_strategy_regime']['effects']}
SB=TM['test2_strategy']['sensitivity']
fp=lambda v:'<0.001' if v<0.001 else f'{v:.3f}'
page('07 / ANOVA','서비스 모델 ANOVA 3종','상대 추세 PPO · 학습 일정 · 전략 · 시장 국면',
     table(['검정','F','p','η²','판정'],[
       ('1. 학습 일정 3종 (36개)',f"{T1['F']:.3f}",fp(T1['p']),f"{T1['eta_squared']:.3f}",'비유의'),
       (f"2. 전략 3종 (블록 {TM['test2_strategy']['blocks']}개)",f"{T2['F']:.3f}",fp(T2['p']),f"{T2['eta_squared']:.3f}",'비유의'),
       ('2. 확률화 블록 모형',f"{SB['randomized_block_anova']['strategy']['F']:.3f}",fp(SB['randomized_block_anova']['strategy']['p']),f"{SB['randomized_block_anova']['strategy']['eta_squared']:.3f}",'비유의'),
       ('3. 전략',f"{T3['strategy']['F']:.3f}",fp(T3['strategy']['p']),f"{T3['strategy']['eta_squared']:.3f}",'비유의'),
       ('3. 국면',f"{T3['regime']['F']:.3f}",fp(T3['regime']['p']),f"{T3['regime']['eta_squared']:.3f}",'<b>유의</b>'),
       ('3. 전략 × 국면',f"{T3['strategy:regime']['F']:.3f}",fp(T3['strategy:regime']['p']),f"{T3['strategy:regime']['eta_squared']:.3f}",'비유의')])+
     report_figure('trend-test3-regime.png','시장 국면별 전략 블록 Sharpe 평균. 상승 36·횡보 36·하락 12블록.')+
     p('검정 1은 보상이 하나인 새 모델에 맞춰 보상 대신 학습 일정 3종을 비교했다. 블록 Sharpe 평균은 PPO 1.23, MVO 1.09, 동일가중 1.02였지만 전략 차이는 유의하지 않았다. 국면만 유의했고 Tukey에서 상승–횡보(p<0.001)와 상승–하락(p=0.028)이 유의했다. 잔차 정규성(Shapiro p<0.001)과 등분산(Levene p=0.007)이 위배되어 보수적으로 해석한다. 2018–19의 한 블록은 MVO가 현금이라 Sharpe가 정의되지 않아 세 전략 모두에서 뺐다.'),
     source_ids=(224,))


# ANOVA 3
page('07 / ANOVA','이전 모델: 기존 W2 통계 검정','보상·전략 One-way 두 검정 모두 유의하지 않음',
     table(['검정','F','p','η²','판정'],[
       ('보상 3종 One-way','F(2,6)=0.65','0.554','0.180','비유의'),
       ('전략 One-way','F(2,30)=0.11','0.892','0.008','비유의')])+
     h2('표본과 검정력')+
     ul(['검정 1은 보상 3개×seed 3개, 총 9개 Test Sharpe를 사용했다. 효과 크기를 관찰했어도 그룹당 표본이 3개라 유의성을 판단하기 어렵다.','검정 2는 Test 2025의 완전한 21거래일 블록 11개×전략 3개를 이용했다. 세 전략이 같은 시장 블록을 공유한다는 반복측정 한계가 존재한다.','관측 효과 기준 80% 검정력에 필요한 표본은 검정 1 그룹당 약 16개, 검정 2 그룹당 약 420블록으로 추정됐다.'])+
     p('p가 크다는 사실은 모든 보상·전략의 성능이 같다는 뜻이 아니라, <b>현재 표본으로 차이를 검출하지 못했다</b>는 뜻이다.'),source_ids=(168,172))

def effect_row(label, effect, f_precision=3):
    return (label, f'{effect["F"]:.{f_precision}f}', f'{effect["p"]:.3f}', f'{effect["eta_squared"]:.3f}')


reward_test = SWEEP['test1_reward']['effects'][0]
strategy_test = SWEEP['test2_strategy']['effects'][0]
block_test = SWEEP['test2_strategy']['sensitivity']['randomized_block_anova']['strategy']
page('07 / ANOVA','이전 모델: 확장 세 창의 보상 검정','W0·W1·W2 · 보상별 seed 3개',
     report_figure('fig12-2018-reward-sharpe.png','세 창의 보상별 Test Sharpe 비교.')+
     table(['효과','F','p','η²'], [effect_row('보상', reward_test)])+
     p('보상·seed·윈도우별 27개 Test Sharpe를 사용했다. 그룹당 9개는 팀 프로토콜의 10개보다 적으며 보상 효과는 유의하지 않았다. 보상 선택은 Validation 평균이 가장 높은 sharpe였다.'),
     source_ids=(217,))

page('07 / ANOVA','이전 모델: 확장 세 창의 전략 검정','21거래일 완전 블록 33개 · 각 창 11개',
     report_figure('fig13-2018-block-sharpe.png','동일 평가 블록에서 PPO·MVO·동일가중의 Sharpe.')+
     table(['모형의 전략 효과','F','p','η²'], [
         effect_row('One-way', strategy_test), effect_row('확률화 블록 모형', block_test, 2)])+
     p('주 검정인 One-way에서는 전략 차이를 검출하지 못했다. 같은 시장 블록을 공유하는 구조를 반영한 민감도 분석의 확률화 블록 모형에서는 전략 차이가 유의했다.'),
     source_ids=(217,))

regime_test = SWEEP['test3_strategy_regime']
regime_labels = {'strategy': '전략', 'regime': '국면', 'strategy:regime': '전략 × 국면'}
regime_rows = [effect_row(regime_labels[e['effect']], e, 2)
               for e in regime_test['effects'] if e['effect'] in regime_labels]
with (ROOT/'anova-2018'/'test3-strategy-regime'/'tukey.csv').open(encoding='utf-8', newline='') as stream:
    up_sideways = next(row for row in csv.DictReader(stream) if {row['group1'], row['group2']} == {'up', 'sideways'})
page('07 / ANOVA','이전 모델: 전략 × 국면 Two-way ANOVA','세 창 · 완전 블록 33개 × 전략 3개',
     report_figure('fig14-2018-regime.png','세 창의 상승·횡보·하락 국면별 블록 Sharpe.')+
     table(['효과','F','p','η²'], regime_rows)+
     p(f'국면만 유의했다. Tukey 상승–횡보 평균 차이 {abs(float(up_sideways["meandiff"])):.2f}, 조정 p={float(up_sideways["p_adj"]):.3f}. '
       '잔차 정규성은 위배됐다(Shapiro p=0.030). 등분산 위배는 관찰되지 않았다(Levene p=0.098).')+
     p('직전 60거래일 시장 복리수익률 ±5%로 국면을 정했다. W0의 하락 5블록을 포함해 상승 15·횡보 12·하락 6블록을 확보했다. W0 학습은 약 3년으로 과제 예시 4년보다 짧다.'),
     source_ids=(217,))

# limitations 3
page('08 / LIMITS','학습 중 Safe-Guard 종료의 영향','확장 W2 · sharpe 보상 · 동일 seed 3개',
     table(['seed','15% 학습 종료','학습 중 관찰','Test Sharpe 차이'],[
         ('42','1.472','1.426','−0.045'),('123','1.554','1.486','−0.069'),
         ('2024','1.601','1.582','−0.020'),('평균','1.542','1.498','−0.045')])+
     p('완료된 학습 에피소드 중 낙폭 종료는 기본 636/1,522회(41.8%), 관찰 0/1,275회(0%)였다. Validation·Test의 15% 조건은 동일했다.')+
     p('동일가중 가정에서 추정한 하락 직후 경험량은 실제 PPO 방문량과 구분한다. 이번 3개 seed에서는 학습 종료를 완화해도 Test 성과가 개선되지 않았다.'),source_ids=(206,))

page('08 / LIMITS','실험의 주요 한계','현재 확보한 증빙의 범위를 정확히 표시',
     table(['주제','보고할 제한 사항'],[
       ('원천 승인','training_approved=false, 학술·파생 결과 범위만 허용'),
       ('실험 설계','기존 W2는 단일 창·3 seed, 확장 W1/W2도 3 seed의 expanding 연구'),
       ('추정 대상','가격 기준 ETF 수익률과 시장 PR의 완전한 총수익 등가성 미확인'),
       ('정책 성과','정책이 동일가중 근처에 머무르며 실행 문턱 효과가 큼'),
       ('서비스 모델','목표 충족 근거는 2026 보류 구간 11개 결정뿐. 2018–2023 세 창 미달, MVO 모드 8/11'),
       ('Test 반복','2024·2025 Test는 여러 연구에서 이미 확인한 구간'),
       ('통계 검정','세 창으로 ANOVA 3종 수행. 검정 3은 하락 6블록과 잔차 정규성 한계를 함께 해석'),
       ('설명가능성','기존 W2와 확장 W2 서빙 모델의 SHAP 검증. 확장 W1 그림은 미확보')])+
     h2('해석 원칙')+
     p('연구 목적의 backtest 성과와 실제 투자 자문에서 필요한 데이터 이용권한·외부 배포 승인·운영 위험 관리의 수준은 다르다. 관측된 상관을 투자 성과의 인과적 증명으로 과장하지 않는다.')+
     p('시장 노출 진단(#210)에서 KODEX 200·SPY 월간 50:50 고정 규칙은 2025년 누적수익률 47.74%, Sharpe 2.389였고, 시장 지수 대비 +5.20%p 차이는 주로 ETF와 지수의 차이에서 나왔다. 시장 코어 PPO의 두 seed는 Validation에서 각각 85%와 65%만 선택해 해당 고정 대조군과 일별 원장이 일치했다. 2008년 시작 11종 PPO의 2025년 Sharpe는 1.330으로 2018년 시작 12자산 PPO의 1.542보다 낮았다. 이후 상대 추세 PPO가 2026 보류 구간에서 목표를 충족해 서비스 모델을 교체했다(#224). 다음 실험은 초과수익 예측 신호를 먼저 검증한 뒤 같은 신호의 고정 규칙과 PPO를 비교한다.'),source_ids=(191,192,210,224))

page('08 / LIMITS','실데이터 리서치와 리스크 태그','DART 공시·한국경제 RSS·네이버 뉴스 검색 API',
     table(['검증 항목','실측 결과'],[
         ('서빙 코퍼스','1,600건: DART 344건, 한국경제 150건, 네이버 뉴스 검색 API 1,106건'),
         ('자산 질의','12건 모두 출처 인용과 함께 완료'),
         ('신규 /research 접수','2–23ms'),
         ('신규 /research 결과 완료','8–16초, LLM 네 단계. 과제 기준 5초 초과'),
         ('모니터 리스크 태그','6개: 규제 1개, 급등락 4개, 지정학 1개')])+
     p('태그에는 출처 URL, 게시·가용 시각과 실행 추적 ID를 기록했다. 현재 서빙 묶음은 태그 가용 시각과 과거 백테스트 지표의 평가일을 함께 표시한다.')+
     p('W2 PPO의 VaR·CVaR 95%는 1.00%·1.61%, 같은 Test 구간 월간 동일가중 비교 한도는 1.11%·1.73%다. 이 경로에서 낙폭 경보는 0건이었다.')+
     p('현재 태그는 모니터에서 조회된다. 과거 W2의 학습 관측이나 성과는 바뀌지 않았다. 수집 문서와 태그 원본은 내부 증빙으로 보관한다.'),
     source_ids=(213,))

page('08 / LIMITS','공식 요구사항 충족 현황','완료된 연구 결과와 제출 보완 과제를 구분',
     table(['요구사항','현재 증빙','후속 필요'],[
       ('실험 분석 8개 섹션','본 PDF에서 모두 설명','팀 리뷰와 원문 대조'),
       ('PDF 20페이지 이상','본 PDF 자동 페이지 검사','편집·인용·시각 QA 승인'),
       ('성능 목표','seed 42–46 평균, 2025·2026 2년 Sharpe +0.93·누적 +30.0%p 달성(5개 모두 통과)','2018–2023 워크포워드 미달 보완'),
       ('W0·W1·W2 연구','확장 27개 실행 완료','W0 약 3년 학습·3 seed와 공식 rolling 구분'),
       ('12개 성과지표','기존 W2와 확장 W1·W2 원장으로 재산출','공식 rolling 평가 시 동일 절차 적용'),
       ('SHAP','기존 W2·확장 W2·서비스 모델 기여도 확인','확장 W1 설명'),
       ('ANOVA 3종','서비스 모델 검정 1·2·3과 Tukey, 이전 모델 세 창 결과','정규성·등분산 위배로 보수적 해석'),
       ('금융 원천 승인','연구 허용과 해시 추적','정식 사용·배포 권한 증빙')])+
     p('서식, 차트, 페이지 수, 면책 조항 등을 검증하는 #60의 완료 조건은 실험의 공식 성과 목표 달성과 분리해서 판정해야 한다.')+
     call('이 제출본은 연구 결과와 평가 설계상의 차이, 데이터 이용 상태를 함께 기록한다.','warn'),source_ids=(60,125,191,192))

page('08 / LIMITS','후속 작업 권장 순서','상태를 올바르게 고정하고 다음 의사결정에 연결',
     table(['순서','후속 검증','완료 조건'],[
       ('1','확장 12지표 독립 검산','manifest·일별 원장·benchmark 비교 해시 일치'),
       ('2','공식 평가 프로토콜 일치 여부','rolling vs expanding·seed 수·윈도우 정의 정리'),
       ('3','시장 국면 재현','독립 평가 구간에서 국면 효과와 잔차 분포 재검증'),
       ('4','확장 SHAP·출력 표기','실제 checkpoint 시점·입력·출력 단위 명시'),
       ('5','금융 원천 사용·배포 범위','원천 품질과 이용 허용 조건 분리 증빙'),
       ('6','최종 제출 QA','보고서 링크·이미지·표·기술 용어 검수 완료')])+
     h2('팀 의사결정에서 구분할 항목')+
     ul(['기술적으로 실행 가능한 것과 공식 제출 증빙으로 인정되는 것을 구분한다.','숫자가 좋은 특정 seed나 특정 Test만을 사후 선택하지 않는다.','기존 W2, 확장 W1·W2, Tilt·실행규칙 등의 실험 조건을 명확히 라벨링한다.','새로운 실험을 추가하면 GitHub 보고서와 노션 관리표를 같은 실험 ID로 연결한다.']),source_ids=(60,125,191,192))

# appendices 2
page('APPENDIX','재현 및 출처 목록','최종 검토 시 확인할 GitHub 문서와 스크립트',
     table(['자료','경로 / PR'],[
       ('W2 기본 분석','docs/report/w2-results.md · #168'),
       ('확장 W0 성과 및 세 창 ANOVA','docs/report/2018-extension.md 3·4절 · #217'),
       ('확장 ANOVA 재현 자료','docs/report/2018-sweep-summary.json · docs/report/anova-2018/'),
       ('상대성과·SHAP 제출 근거','docs/report/final-requirements-evidence.md · #192'),
       ('실행규칙 및 원인 분해','docs/report/w2-execution-rules.md · #174'),
       ('관측기간·λ 탐색','docs/report/w2-lookback-lambda.md · #186'),
       ('경량화 탐색','docs/report/w2-arch-sweep.md · #181'),
       ('Tilt 실험','docs/report/w2-tilt-experiment.md · #178'),
       ('신호 IC·반전 전략','docs/report/w2-signal-check.md · #179·#184'),
       ('상대 추세 PPO·2026 보류','docs/report/w2-relative-trend-100k.md · .json · #224'),
       ('평가 기준','docs/evaluation-protocol.md · #125')])+
     h2('연구 결과 추적 원칙')+
     p('신규 도표는 기존 공개 집계 수치를 재구성했다. 원문 표·그림에서 확정되지 않은 일별 시계열을 생성하지 않았다. 보고서 수치가 변경되면 대응 PR·집계 JSON과 함께 갱신해야 한다.')+
     p('2026-12-03 기준 W0와 ANOVA 검정 3의 변경은 PR #217에서 develop에 병합됐다. 검정 3의 수치와 설계 편차는 제출 증빙 문서 4절에도 기록했다.'),source_ids=(60,191,192,197,206,217))

page('APPENDIX','PDF 시각 검수·최종 면책','표·그림·인용·잘림 확인을 위한 검수 기록',
     h2('자동 확인 대상')+
     table(['검사','기준'],[
       ('페이지 수','20페이지 이상'),('8개 필수 섹션','제목과 상세 텍스트 존재'),
       ('비어 있는 페이지','목차·표지 이외에도 본문이 실제로 존재'),
       ('텍스트 인코딩','한국어·수학 기호가 사각형으로 표시되지 않음'),
       ('표/그림','잘림·중첩·알 수 없는 빈칸 없음'),
       ('출처·면책','원문 링크·비상업 연구·투자 권유 아님 고지')])+
     h2('시각 QA 추가 확인 대상')+
     ul(['특히 다열 수치표, SPY Force 설명, 본문 내 수치·단위 불일치를 사람이 읽어 확인한다.','인쇄 축소 또는 화면 100% 보기에서 표 제목·단위·각주가 읽히는지 확인한다.','제출판에는 연구별 그래프의 실제 이미지와 원본 파일을 다시 대조한다.'])+
     call('<b>금융 면책</b> 본 자료는 교육·비상업 연구 목적이며, 어떠한 투자 자문·추천·권유도 아니다. 과거 백테스트 성과는 미래 수익률을 보장하지 않으며, 데이터 가용 시각·가격 기준·연구 입력 승인에 한계가 있다. 실제 투자 판단 및 손실 위험은 이용자가 별도로 평가해야 한다.','warn')+
     p('제작일 2026-12-03. 확장 연구의 ANOVA 3종, 상대 추세 PPO 2026 보류 구간 결과와 평가 설계 차이를 기록했다.'),source_ids=(60,125,192))

css='''
@page {size:A4; margin: 15mm 17mm 16mm; @bottom-left {content: 'TEAM BROKE  /  RESEARCH REPORT  /  2026-12-03'; color:#81919B; font-family:'Noto Sans CJK KR';font-size:7pt;} @bottom-right {content: counter(page); color:#48646D; font-family:'Noto Sans CJK KR';font-size:9pt;font-weight:bold;}}
*{box-sizing:border-box}body{font-family:'Noto Sans CJK KR','Noto Sans KR','Apple SD Gothic Neo','NanumSquare','Malgun Gothic',sans-serif;color:#18313E;margin:0;line-height:1.65;letter-spacing:-.18px;font-size:9pt}
.page{page-break-after:always;position:relative;min-height:247mm;overflow:visible}.page:last-child{page-break-after:auto}
.page-head{border-bottom:1.4px solid #99ADB6;margin-bottom:18px;padding:4px 0 12px}.numline{font-weight:750;font-size:7.6pt;letter-spacing:1.7px;color:#147D85}.page-head h1{font-size:23pt;line-height:1.29;letter-spacing:-.9px;margin:6px 0 5px;color:#102B39}.deck{font-size:10pt;color:#73848D;margin:0}.page-body{padding:0 1px}
h2{font-size:11pt;line-height:1.5;color:#1B6575;margin:17px 0 7px;font-weight:740}h3{font-size:9.6pt;color:#224A5C;margin:12px 0 5px}p{margin:9px 0 11px;orphans:3;widows:3}ul{padding-left:18px;margin:8px 0 14px}li{margin:0 0 8px;padding-left:2px}strong,b{font-weight:740} .note{font-size:8pt;color:#6B7C87}.source{border-top:1px solid #DCE6EB;padding-top:7px;margin-top:20px;color:#8499A2;font-size:7pt}
.source a{color:#2E7C88;text-decoration:none}.data{border-collapse:collapse;width:100%;margin:10px 0 14px;table-layout:auto;font-size:8.25pt;line-height:1.45;break-inside:avoid}.data th{background:#EFF4F5;color:#315363;border-top:1px solid #96ADB4;border-bottom:1px solid #96ADB4;text-align:left;padding:7px 7px}.data td{padding:6px 7px;border-bottom:1px solid #D7E1E6;vertical-align:top;word-wrap:break-word}.data tbody tr:nth-child(even){background:#FAFCFC}
.call{margin:14px 0 15px;padding:12px 14px;background:#F3F7F7;border-left:3px solid #1D7E83;color:#35535C;font-size:8.5pt;break-inside:avoid}.call.warn{background:#F8F4EC;border-color:#B78F5A;color:#5C523D}
.kpis{display:flex;gap:9px;margin:13px 0 19px}.kpi{flex:1;border:1px solid #DBE7E9;background:#F8FAFA;border-radius:5px;padding:12px 10px}.kpi strong{display:block;color:#126E76;font-size:18.8pt;line-height:1.3;font-weight:760}.kpi span{display:block;color:#617C83;font-size:7.5pt;margin-top:4px}.chart{margin:9px 0 8px;break-inside:avoid}.chart img{width:100%;height:auto;max-height:96mm;object-fit:contain}.chart figcaption{font-size:7.1pt;color:#8A9A9F;text-align:center;margin-top:-4px}
.workflow{margin:20px auto;max-width:120mm;text-align:center}.node{border:1px solid #B5C9CE;background:#F8FBFB;padding:10px;margin:0 auto;max-width:110mm;border-radius:6px}.node b{display:block;color:#236676;font-size:9.7pt}.node small{display:block;color:#73868D;font-size:8pt;margin-top:2px}.arrow{color:#167F84;font-weight:700;font-size:14pt;line-height:1.4}
.cover{color:#18313E}.cover-ribbon{font-size:10pt;letter-spacing:2.3px;color:#147D85;padding-top:14mm}.cover-top{margin-top:20mm;color:#537F89;font-size:12pt;font-weight:700}.cover h1{font-size:35pt;line-height:1.34;margin:12px 0;color:#142C3B;letter-spacing:-1.1px}.cover-en{font-size:10pt;letter-spacing:1.1px;color:#67828E}.cover-rule{height:3px;width:35mm;background:#187B80;margin:17mm 0 13mm}.cover-sub{font-size:12pt;color:#607B86;line-height:1.9}.cover-grid{display:flex;gap:14px;margin-top:14mm;padding:16px 0;border-top:1px solid #BED2D6;border-bottom:1px solid #BED2D6;color:#4E6E7A}.cover-grid>div{flex:1;font-size:9pt}.cover-grid strong{font-size:8.4pt;color:#126F7E}.cover-foot{font-size:8.5pt;color:#8199A0;margin-top:10mm}
'''

def main():
    html_doc='<html lang="ko"><head><meta charset="UTF-8"><style>'+css+'</style></head><body>'+''.join(pages)+'</body></html>'
    ROOT.mkdir(parents=True,exist_ok=True)
    HTML(string=html_doc,base_url=ROOT.as_uri()+'/').write_pdf(str(OUT))
    pdf=fitz.open(OUT);count=len(pdf)
    all_text='\n'.join(x.get_text() for x in pdf)
    checked={name:name in all_text for name in ['프로젝트 목표','자산 유니버스','PPO 상태','세 보상 함수','기존 W2 전략별','정책 출력의 SHAP','기존 W2 통계','실험의 주요 한계','금융 면책']}
    pagecounts=[]
    for i,pg in enumerate(pdf):
        txt=pg.get_text();pagecounts.append({'page':i+1,'chars':len(txt.strip()),'shapes':len(pg.get_drawings()),'images':len(pg.get_images())})
    qa={
      'file':OUT.name,'pages':count,'min20':count>=20,'required_sections':checked,
      'pages_with_low_text':[x for x in pagecounts if x['chars']<100],
      'page_metrics':pagecounts,'source_repo':SRC,'source_branch':'develop',
      'current_merge_confirmed':[190,191,192,197,206,217,222,224],
      'report_status':'제출본 / 확장 W0·W1·W2 및 ANOVA 3종. 공식 rolling·데이터 승인 범위 별도',
    }
    print('GENERATED',OUT,'PAGES',count,'LOW',qa['pages_with_low_text'],'SECTIONS',checked)
    return qa

if __name__=='__main__':main()
