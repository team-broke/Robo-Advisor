"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import { FormEvent, useState } from "react";

import { Mark } from "@/components/Mark";
import { ThemeToggle } from "@/components/ThemeToggle";
import { EASE } from "@/components/motion/primitives";

const ERRORS: Record<string, string> = {
  invalid_credentials: "이메일 또는 비밀번호가 맞지 않아요.",
  email_taken: "이미 가입된 이메일이에요. 로그인해 주세요.",
  locked: "로그인 시도가 너무 많아요. 잠시 후 다시 시도해 주세요.",
  invalid_email: "이메일 형식을 확인해 주세요.",
  weak_password: "비밀번호는 8자 이상, 영문과 숫자를 섞어 주세요.",
  invalid_name: "이름을 1~50자로 입력해 주세요.",
  terms_required: "이용 약관에 동의해 주세요.",
  validation_error: "입력값을 확인해 주세요.",
  service_unavailable: "계정 서비스에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.",
  forbidden: "요청을 확인할 수 없어요. 페이지를 새로고침해 주세요.",
};

type Mode = "login" | "signup";

export function AuthForm({ mode }: { mode: Mode }) {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const signup = mode === "signup";

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    const form = new FormData(event.currentTarget);
    const body = signup
      ? {
          email: String(form.get("email") ?? "").trim(),
          password: String(form.get("password") ?? ""),
          name: String(form.get("name") ?? "").trim(),
          accepted_terms: form.get("terms") === "on",
        }
      : { email: String(form.get("email") ?? "").trim(), password: String(form.get("password") ?? "") };

    setPending(true);
    try {
      const response = await fetch(`/api/auth/${mode}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      if (response.ok) {
        router.push("/app");
        router.refresh();
        return;
      }
      const data = await response.json().catch(() => ({}));
      setError(ERRORS[data.code] ?? "요청을 처리하지 못했어요. 잠시 후 다시 시도해 주세요.");
    } catch {
      setError(ERRORS.service_unavailable);
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="relative isolate grid min-h-dvh place-items-center p-4">
      <div className="grain-panel pointer-events-none fixed inset-0 -z-10 opacity-20" aria-hidden />
      <motion.div
        initial={{ opacity: 0, y: 16, filter: "blur(8px)" }}
        animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
        transition={{ duration: 0.7, ease: EASE }}
        className="glass w-full max-w-[400px] rounded-2xl p-7 sm:p-9"
      >
        <div className="flex items-center justify-between gap-3">
          <Link href="/" className="flex items-center gap-2 text-[15px] font-medium">
            <Mark className="size-5" />
            Robo-Advisor
          </Link>
          <ThemeToggle />
        </div>
        <h1 className="mt-8 text-[26px] font-medium tracking-tight">{signup ? "회원가입" : "로그인"}</h1>
        <p className="mt-2 text-[13px] text-ink-2">
          {signup ? "가입하면 투자 성향을 저장하고 내 기준으로 비교할 수 있어요." : "다시 오셨네요."}
        </p>

        <form onSubmit={submit} className="mt-8 space-y-4" noValidate>
          {signup && <Field name="name" label="이름" autoComplete="name" />}
          <Field name="email" label="이메일" type="email" autoComplete="email" />
          <Field
            name="password"
            label="비밀번호"
            type="password"
            autoComplete={signup ? "new-password" : "current-password"}
            hint={signup ? "8자 이상, 영문과 숫자 포함" : undefined}
          />
          {signup && (
            <label className="flex items-start gap-2.5 text-[13px] text-ink-2">
              <input name="terms" type="checkbox" className="mt-0.5 size-4 accent-white" />
              이용 약관과 개인정보 처리에 동의해요. 투자 권유가 아닌 정보 제공 서비스예요.
            </label>
          )}

          <AnimatePresence>
            {error && (
              <motion.p
                role="alert"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="flex gap-2 overflow-hidden rounded-md border border-line-strong bg-tint/5 px-3 py-2.5 text-[13px]"
              >
                <span aria-hidden>!</span>
                {error}
              </motion.p>
            )}
          </AnimatePresence>

          <button
            type="submit"
            disabled={pending}
            className="w-full rounded-md bg-ink py-3 text-[14px] font-medium text-bg transition-colors hover:bg-ink-hover disabled:opacity-60"
          >
            {pending ? "확인 중…" : signup ? "가입하기" : "로그인"}
          </button>
        </form>

        <div className="mt-6 flex justify-between text-[13px] text-ink-2">
          {signup ? (
            <Link href="/login" className="hover:text-ink">
              이미 계정이 있어요
            </Link>
          ) : (
            <Link href="/signup" className="hover:text-ink">
              회원가입
            </Link>
          )}
        </div>
      </motion.div>
    </main>
  );
}

function Field({
  name,
  label,
  type = "text",
  autoComplete,
  hint,
}: {
  name: string;
  label: string;
  type?: string;
  autoComplete?: string;
  hint?: string;
}) {
  return (
    <label className="block">
      <span className="text-[12px] text-ink-2">{label}</span>
      <input
        name={name}
        type={type}
        autoComplete={autoComplete}
        required
        className="mt-1.5 w-full rounded-md border border-line-strong bg-shade/30 px-3 py-2.5 text-[14px] text-ink outline-none transition-colors placeholder:text-ink-4 focus:border-ink-2"
      />
      {hint && <span className="mt-1 block text-[11px] text-ink-3">{hint}</span>}
    </label>
  );
}
