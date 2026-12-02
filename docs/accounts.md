# 계정·로그인

대시보드는 이메일 회원가입·로그인 뒤에만 열린다. 계정 기능은 API 서버에 있고, 대시보드는 지금처럼
HTTP로만 API를 호출한다.

## 구성

| 항목 | 내용 |
|---|---|
| 저장소 | `API_DATABASE_URL` (SQLAlchemy). 로컬은 SQLite, Railway는 PostgreSQL |
| 비밀번호 | 표준 라이브러리 scrypt(n=2^14, r=8, p=1)와 사용자별 salt |
| 세션 | 무작위 토큰을 발급하고 SHA-256 해시만 저장. 7일 뒤 만료, 로그아웃 시 즉시 폐기 |
| 잠금 | 비밀번호를 5번 틀리면 15분 동안 로그인 차단 |
| 비밀번호 변경 | 현재 세션만 남기고 다른 기기의 세션을 모두 폐기 |
| 탈퇴 | 비밀번호 확인 뒤 계정·세션·투자 성향을 즉시 삭제 |
| 대시보드 쿠키 | `ra_session` (SameSite=Lax, HTTPS에서는 Secure). 새로고침해도 로그인이 유지된다 |

존재하지 않는 이메일로 로그인해도 같은 비용의 해시 검증을 하므로, 응답 시간으로 가입 여부를 알 수 없다.
오류 응답은 다른 엔드포인트와 같은 `{code, message, correlation_id}` 형식이며 `code`로 원인을 구분한다.

## 엔드포인트

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/auth/signup` | 이름·이메일·비밀번호·약관 동의로 가입하고 토큰 발급 |
| POST | `/auth/login` | 토큰 발급 |
| POST | `/auth/logout` | 현재 토큰 폐기 |
| GET · PATCH · DELETE | `/me` | 내 정보 조회 · 이름 변경 · 탈퇴(비밀번호 확인) |
| PUT | `/me/password` | 비밀번호 변경 |
| GET | `/profile/questions` | 투자 성향 진단 문항 |
| PUT | `/me/profile` | 진단 응답 저장. 점수와 성향은 서버가 계산 |

`/auth/logout`과 `/me*`는 `Authorization: Bearer <token>` 헤더가 필요하다. 기존 모델 엔드포인트
(`/optimize`, `/explain`, `/backtest`, `/dashboard/*`, `/research`)는 내부망 전용 API라 토큰을 요구하지 않는다.
공개 도메인은 대시보드에만 연다.

## 투자 성향

금융투자협회 표준 투자자 정보 확인서를 단순화한 5문항(투자 목적, 기간, 경험, 손실 감내, 투자 비중)을 각
1~4점으로 더해 안정형(5~7) · 안정추구형(8~10) · 위험중립형(11~13) · 적극투자형(14~16) · 공격투자형(17~20)으로 나눈다.
결과는 화면 안내에만 쓰고 모델 추론에는 쓰지 않는다. 안정형·안정추구형이면 포트폴리오·리스크 화면에서
MDD 15% 한도가 성향보다 높을 수 있다고 알려 준다. 투자 권유가 아니다.

## 실행

로컬 `docker compose`는 `state` 볼륨의 SQLite(`/app/state/accounts.db`)를 기본으로 쓴다.

Railway에서는 PostgreSQL을 추가하고 `api` 서비스 변수에 참조를 건다.

```bash
railway add -d postgres
railway variables -s api --set 'API_DATABASE_URL=${{Postgres.DATABASE_URL}}'
```

`postgres://` 형식 URL은 자동으로 psycopg 드라이버 URL로 바뀐다. 테이블은 API 시작 시 없으면 만든다.
