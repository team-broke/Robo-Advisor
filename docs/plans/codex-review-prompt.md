`docs/plans/web-redesign-master-plan.md`(v2)와 `docs/plans/web-motion-ui.md`(v1)를 검증해 줘. 파일은 절대 수정하지 말고 읽기·실행만 해.

1. 1장 원인 P1–P6를 실제 코드로 확인해 줘. 특히:
   - `dashboard/home.py:72`가 현재 시각으로 `/optimize`를 불러서 `lifecycle.py:143-146`에서 항상 404가 나는지
   - `.env.example`의 빈 `API_DATABASE_URL` 때문에 계정 API가 503인지
   - `pyproject.toml`·`uv.lock`에 psycopg가 없는지
   가능하면 `.env` 없이 uvicorn을 띄우고 `/health`를 호출해 재현해 줘. 빠진 원인이 있으면 추가해 줘.
2. 7장 체크리스트 1–7번에 하나씩 답해 줘. 각 답은 **동의 / 수정 필요 / 반대** 중 하나와 근거 파일:라인으로 적어 줘.
3. 계획에 빠진 위험, 순서가 잘못된 단계, 과하거나 부족한 범위가 있으면 지적해 줘.
4. 마지막에 "그대로 진행 가능 / 수정 후 진행 / 재설계 필요" 중 하나로 결론을 내 줘.

GitHub에는 아무것도 올리지 마(이슈·PR·커밋 금지).
