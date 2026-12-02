# Issue #60: PDF 생성·시각 QA 결과

**대상** [36페이지 제출본](final-report-review-20261203.pdf)

**작성 기준** 2026-12-03. 확장 W1·W2의 12개 지표, 확장 W2 서빙 모델의 SPY 기여도, Safe-Guard 조기 종료 민감도, 실데이터 리서치 시간과 리스크 태그 검증을 반영했다.

| 검사 항목 | 결과 |
|---|---|
| PDF 렌더링 | 36/36페이지 성공 |
| 20페이지 이상 | 충족 (36페이지) |
| 필수 8개 섹션 | 모두 존재 |
| 금융 면책 조항 | 포함 |
| 공백 페이지 | 0개 |
| PDF 텍스트 경계 이탈 블록 | 0개 |
| 한국어·기호 추출 대체 문자 | 0개 |
| 그래프 | 모든 페이지 렌더링. 확장 W2 SPY 그림은 해시 검증된 기여도에서 생성 |
| 표·이미지·인용 시각 QA | 전체 썸네일과 추가 표·그림 점검. 최종 제출 전 팀 승인 필요 |

## 결과 내용에 관한 유의사항

- [x] 기존 W2와 2018년 확장 W1·W2의 성과지표를 각각 별도 표로 표시
- [ ] **원본 GitHub 그림 그대로 삽입하지 않았음**: 공개 집계값으로 새로 그린 차트임을 캡션에서 유지
- [ ] 기존 W2의 시장 상대성과 Alpha·Beta·IR을 #192 최종 기록과 대조
- [ ] 정식 평가 조건의 rolling 4년·5 seed와 확장형 expanding 2018 연구의 차이를 명시
- [x] [#217](https://github.com/team-broke/Robo-Advisor/pull/217)의 확장 W0 12개 지표, 세 창 ANOVA 1·2·3과 그림 12–14 반영. W0 학습 약 3년과 과제 예시 4년의 차이 명시
- [ ] `training_approved=false` 및 비상업 학술·파생 결과 공개 제한 명시
- [ ] 금융 면책 조항, 출처·PR 링크, 이미지·표 잘림을 전 페이지 개별 확대 검수

## 재생성 / 검수

```bash
python -m pip install -r docs/report/requirements-pdf.txt
python docs/report/build_issue60_report.py
python docs/report/qa_issue60_pdf.py docs/report/final-report-review-20261203.pdf --output /tmp/issue60-qa
```

위 명령을 실행할 때 한국어 시스템 글꼴(Nanum, Noto CJK, 맑은 고딕 등)이 필요함. 폰트 파일은 패키지에 포함하지 않음.

## 남은 승인

공식 rolling 평가, ANOVA 검정 3, 데이터 사용 승인 상태는 보고서에 별도로 표시했다. 최종 제출은 팀 검토 후 진행한다.
