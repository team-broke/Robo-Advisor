# b0e2 PR 자동 승인

`team-broke/Robo-Advisor`에서 `b0e2`가 내부 브랜치로 작성한 `develop` 또는 `main` 대상 PR의 생성, head 업데이트, 재오픈 이벤트에서 실행한다. 실행 조건과 API 검증 양쪽에서 head와 base가 같은 저장소 ID인지 확인한다. 외부 Fork와 삭제된 head 저장소는 승인 대상에서 제외한다. 같은 PR의 실행을 직렬화하며, 동일 SHA에 봇의 승인 또는 승인 취소 기록이 있으면 건너뛴다. 리뷰 본문에 자동 승인이며 코드와 CI를 검토하지 않았음을 표시한다. [워크플로](../.github/workflows/auto-approve-b0e2.yml)

## 적용

1. 일반 검토·병합 절차로 워크플로를 기본 브랜치 `main`에 반영한다. `pull_request_target`는 기본 브랜치의 워크플로 정의를 사용한다. PR 변경 파일의 checkout이나 실행은 없다. [이벤트 기준](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request_target)
2. **Settings → Actions → Policies**에서 정책 `19397`이 활성 상태이며, `.github/workflows/auto-approve-b0e2.yml`에만 `pull_request_target`을 허용하는지 확인한다. 다른 워크플로에는 공개 저장소 기본 차단을 유지한다. [워크플로 실행 정책](https://docs.github.com/en/actions/how-tos/administer/control-workflow-execution)
3. [Settings → Actions → General](https://github.com/team-broke/Robo-Advisor/settings/actions)에서 **Allow GitHub Actions to create and approve pull requests**가 켜져 있는지 확인한다. 토큰 기본 권한은 `read`를 유지하고 이 job에만 `pull-requests: write`를 부여한다. [저장소의 Actions 권한 설정](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository#preventing-github-actions-from-creating-or-approving-pull-requests)

공개 저장소의 표준 `ubuntu-latest` 러너를 사용한다. `GITHUB_TOKEN`만 사용하며 외부 서비스, 자체 러너, 별도 토큰 또는 스케줄을 등록하지 않는다. 기존 CI, 브랜치 보호 및 일반 병합 절차를 그대로 적용한다. [GitHub Actions 요금](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

## 실제 승인 및 필수 리뷰 검증

저장소 API에서 승인 권한과 파일 경로 예외의 활성 상태를 확인했다. 실제 승인과 필수 리뷰 집계는 아래 절차로 기본 브랜치 반영 후 검증한다.

1. 배포 후 `b0e2`가 저장소 내부 브랜치에서 작은 테스트 PR을 열면 Actions 실행과 PR 타임라인을 확인한다. 워크플로 로그의 리뷰 ID와 `github-actions[bot]`의 승인, 현재 head SHA를 대조한다. 같은 작성자의 외부 Fork PR은 승인 작업이 건너뛰어지는지 확인한다.
2. 같은 head에서 해당 실행을 다시 돌리거나 PR을 재오픈해 리뷰가 추가되지 않는지 확인한다. 테스트 PR에 새 커밋을 올렸을 때 새 SHA에 승인 1건이 생기는지 확인한다.
3. 사람의 승인 없이 PR 병합 상자의 **필수 리뷰 항목**을 확인한다. 봇 리뷰만 존재할 때 요구 리뷰가 충족되면 해당 브랜치의 규칙에서 집계된 것이다. ‘Review required’가 유지되면 권한을 갖춘 리뷰어의 승인이 필요하다. CODEOWNERS 등 지정 리뷰어 규칙이나 CI 요구는 각각 그대로 확인한다. `develop`과 `main`에 서로 다른 규칙이 적용될 수 있어 각각 확인한다. [브랜치 보호 규칙](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches#require-pull-request-reviews-before-merging)

GitHub가 봇의 리뷰를 수락한 상태와 저장소의 필수 리뷰 수가 충족된 상태는 별도로 확인한다. 승인 요청이 403으로 실패하면 Actions 승인 허용 여부와 조직 정책을 먼저 확인한다. 리뷰 수를 맞추기 위해 보호 규칙을 완화하거나 Bypass를 추가하지 않는다.
