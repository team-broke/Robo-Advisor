"use client";

import { useEffect } from "react";

import { THEME_KEY, applyTheme, parseMode } from "@/lib/theme";

/** React가 <html>을 다시 그려 data-theme이 서버 값으로 돌아가도 저장된 테마를 다시 적용한다. */
export function ThemeSync() {
  useEffect(() => {
    let stored: string | null = null;
    try {
      stored = localStorage.getItem(THEME_KEY);
    } catch {
      // 저장소를 못 쓰면 시스템 설정을 따른다.
    }
    applyTheme(parseMode(stored));
  }, []);
  return null;
}
