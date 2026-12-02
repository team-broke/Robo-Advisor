"use client";

import { useEffect, useState } from "react";

import { THEME_KEY, THEME_MODES, type ThemeMode, applyTheme, parseMode } from "@/lib/theme";

/** 시스템·블랙·실버 중 하나를 고른다. 선택은 이 브라우저에만 저장된다. */
export function ThemeToggle({ className = "" }: { className?: string }) {
  const [mode, setMode] = useState<ThemeMode>("system");

  useEffect(() => {
    try {
      setMode(parseMode(localStorage.getItem(THEME_KEY)));
    } catch {
      // 저장소를 못 쓰면 시스템 설정을 따른다.
    }
  }, []);

  const choose = (next: ThemeMode) => {
    setMode(next);
    try {
      if (next === "system") localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, next);
    } catch {
      // 저장하지 못해도 이번 화면에는 적용한다.
    }
    applyTheme(next);
  };

  return (
    <div role="radiogroup" aria-label="화면 테마" className={`flex rounded-md border border-line p-0.5 text-[12px] ${className}`}>
      {THEME_MODES.map((item) => (
        <button
          key={item.mode}
          type="button"
          role="radio"
          aria-checked={mode === item.mode}
          onClick={() => choose(item.mode)}
          className={`rounded px-2 py-1 transition-colors ${
            mode === item.mode ? "bg-tint/[0.08] text-ink" : "text-ink-3 hover:text-ink"
          }`}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}
