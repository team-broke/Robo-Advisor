"use client";

import { useRouter } from "next/navigation";
import { FormEvent, ReactNode, useState } from "react";

import { ViewTabs } from "@/components/ViewTabs";
import { ThemeToggle } from "@/components/ThemeToggle";
import { call } from "@/lib/source";
import type { User } from "@/lib/server-api";

type Question = { id: string; title: string; options: string[] };
type Status = { kind: "ok" | "error"; text: string } | null;

const ERRORS: Record<string, string> = {
  wrong_password: "현재 비밀번호가 맞지 않아요.",
  weak_password: "새 비밀번호는 8자 이상, 영문과 숫자를 섞어 주세요.",
  invalid_name: "이름을 1~50자로 입력해 주세요.",
  invalid_profile: "모든 문항에 답해 주세요.",
  unauthorized: "로그인이 만료됐어요. 다시 로그인해 주세요.",
  service_unavailable: "계정 서비스에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.",
};
const message = (code: string) => ERRORS[code] ?? "요청을 처리하지 못했어요. 입력값을 확인해 주세요.";

function Card({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return (
    <section className="glass rounded-2xl p-6 sm:p-7">
      <h2 className="text-[17px] font-medium">{title}</h2>
      {description && <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">{description}</p>}
      <div className="mt-5">{children}</div>
    </section>
  );
}

function Note({ status }: { status: Status }) {
  if (!status) return null;
  return (
    <p
      role={status.kind === "error" ? "alert" : "status"}
      className="mt-4 rounded-md border border-line-strong bg-tint/5 px-3 py-2.5 text-[13px]"
    >
      {status.text}
    </p>
  );
}

function Input(props: React.InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  const { label, ...rest } = props;
  return (
    <label className="block">
      <span className="text-[12px] text-ink-2">{label}</span>
      <input
        {...rest}
        className="mt-1.5 w-full rounded-md border border-line-strong bg-shade/30 px-3 py-2.5 text-[14px] outline-none focus:border-ink-2"
      />
    </label>
  );
}

const primary = "rounded-md bg-ink px-4 py-2.5 text-[13px] font-medium text-bg hover:bg-ink-hover disabled:opacity-60";

const views = [
  { id: "account", label: "계정과 화면" },
  { id: "profile", label: "투자 성향" },
  { id: "password", label: "비밀번호" },
  { id: "delete", label: "계정 삭제" },
] as const;
type View = (typeof views)[number]["id"];

export function AccountForms({ user, questions }: { user: User; questions: Question[] }) {
  const [view, setView] = useState<View>("account");

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 sm:gap-4">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2.5">
        <h1 className="text-xl font-medium tracking-tight sm:text-2xl">내 정보</h1>
        <ViewTabs label="내 정보 보기" views={views} selected={view} select={setView} />
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-0.5">
        <div hidden={view !== "account"}>
          <div className="grid max-w-5xl gap-4 lg:grid-cols-2">
            <NameForm user={user} />
            <Card title="화면 테마" description="시스템을 고르면 기기의 다크·라이트 설정에 맞춰 바뀌어요.">
              <ThemeToggle className="w-fit" />
            </Card>
          </div>
        </div>
        <div hidden={view !== "profile"} className="max-w-3xl"><ProfileForm user={user} questions={questions} /></div>
        <div hidden={view !== "password"} className="max-w-xl"><PasswordForm /></div>
        <div hidden={view !== "delete"} className="max-w-xl"><DeleteForm /></div>
      </div>
    </div>
  );
}

function NameForm({ user }: { user: User }) {
  const router = useRouter();
  const [status, setStatus] = useState<Status>(null);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const name = String(new FormData(event.currentTarget).get("name") ?? "").trim();
    const result = await call<User>("me", { method: "PATCH", body: JSON.stringify({ name }) });
    setStatus(result.ok ? { kind: "ok", text: "이름을 바꿨어요." } : { kind: "error", text: message(result.code) });
    if (result.ok) router.refresh();
  }
  return (
    <Card title="프로필" description={user.email}>
      <form onSubmit={submit} className="space-y-4">
        <Input label="이름" name="name" defaultValue={user.name} maxLength={50} autoComplete="name" required />
        <button type="submit" className={primary}>
          저장
        </button>
      </form>
      <Note status={status} />
    </Card>
  );
}

function ProfileForm({ user, questions }: { user: User; questions: Question[] }) {
  const router = useRouter();
  const saved = user.profile?.answers ?? {};
  const [answers, setAnswers] = useState<Record<string, number>>(saved);
  const [status, setStatus] = useState<Status>(null);
  const [riskType, setRiskType] = useState<string | undefined>(user.profile?.risk_type);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (questions.some((q) => answers[q.id] === undefined)) {
      setStatus({ kind: "error", text: ERRORS.invalid_profile });
      return;
    }
    const result = await call<User>("me/profile", { method: "PUT", body: JSON.stringify({ answers }) });
    if (result.ok) {
      setRiskType(result.value.profile?.risk_type);
      setStatus({
        kind: "ok",
        text: `저장했어요. 진단 결과는 ‘${result.value.profile?.risk_type}’이에요. 가이드는 이 답을 이어받아 같은 질문을 다시 묻지 않아요.`,
      });
      router.refresh();
    } else setStatus({ kind: "error", text: message(result.code) });
  }

  if (!questions.length) {
    return (
      <Card title="투자 성향 진단">
        <p className="text-[13px] text-ink-2">문항을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.</p>
      </Card>
    );
  }

  return (
    <Card
      title="투자 성향 진단"
      description="적합성 안내용이에요. 엔진이 계산하는 비중을 바꾸지 않고, 감수할 점을 설명할 때만 참고해요."
    >
      {riskType && (
        <p className="mb-5 inline-block rounded border border-line-strong px-2 py-1 text-[12px]">현재 결과 · {riskType}</p>
      )}
      <form onSubmit={submit} className="space-y-6">
        {questions.map((q, index) => (
          <fieldset key={q.id}>
            <legend className="text-[14px]">
              <span className="tabular mr-2 text-ink-3">{index + 1}</span>
              {q.title}
            </legend>
            <div className="mt-3 flex flex-wrap gap-2">
              {q.options.map((option, choice) => {
                const checked = answers[q.id] === choice;
                return (
                  <label
                    key={option}
                    className={`cursor-pointer rounded-full border px-3.5 py-2 text-[13px] transition-colors ${
                      checked ? "border-ink bg-ink text-bg" : "border-line-strong hover:border-ink-2"
                    }`}
                  >
                    <input
                      type="radio"
                      name={q.id}
                      value={choice}
                      checked={checked}
                      onChange={() => setAnswers((a) => ({ ...a, [q.id]: choice }))}
                      className="sr-only"
                    />
                    {option}
                  </label>
                );
              })}
            </div>
          </fieldset>
        ))}
        <button type="submit" className={primary}>
          진단 저장
        </button>
      </form>
      <Note status={status} />
    </Card>
  );
}

function PasswordForm() {
  const [status, setStatus] = useState<Status>(null);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const result = await call<null>("me/password", {
      method: "PUT",
      body: JSON.stringify({
        current_password: String(data.get("current") ?? ""),
        new_password: String(data.get("next") ?? ""),
      }),
    });
    if (result.ok) {
      form.reset();
      setStatus({ kind: "ok", text: "비밀번호를 바꿨어요. 다른 기기의 로그인은 끝나고 이 기기는 그대로 유지돼요." });
    } else setStatus({ kind: "error", text: message(result.code) });
  }
  return (
    <Card title="비밀번호 변경">
      <form onSubmit={submit} className="space-y-4">
        <Input label="현재 비밀번호" name="current" type="password" autoComplete="current-password" required />
        <Input label="새 비밀번호" name="next" type="password" autoComplete="new-password" required />
        <p className="text-[11px] text-ink-3">8자 이상, 영문과 숫자 포함</p>
        <button type="submit" className={primary}>
          변경
        </button>
      </form>
      <Note status={status} />
    </Card>
  );
}

function DeleteForm() {
  const router = useRouter();
  const [status, setStatus] = useState<Status>(null);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!confirm("계정과 투자 성향, 입력한 보유 자산이 모두 삭제돼요. 탈퇴할까요?")) return;
    const password = String(new FormData(event.currentTarget).get("password") ?? "");
    const result = await call<null>("me", { method: "DELETE", body: JSON.stringify({ password }) });
    if (result.ok) {
      router.push("/");
      router.refresh();
    } else setStatus({ kind: "error", text: message(result.code) });
  }
  return (
    <Card title="회원 탈퇴" description="계정, 투자 성향, 입력한 보유 자산이 모두 삭제되고 되돌릴 수 없어요.">
      <form onSubmit={submit} className="space-y-4">
        <Input label="비밀번호 확인" name="password" type="password" autoComplete="current-password" required />
        <button type="submit" className="rounded-md border border-line-strong px-4 py-2.5 text-[13px] hover:bg-tint/5">
          탈퇴하기
        </button>
      </form>
      <Note status={status} />
    </Card>
  );
}
