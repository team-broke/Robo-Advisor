/**
 * 화면 테마. 사용자가 고른 값(system·dark·silver)을 localStorage에 두고, <html data-theme>에는
 * 실제로 적용할 값(dark·silver)만 쓴다. system이면 OS 설정(prefers-color-scheme)을 따른다.
 */

export type ThemeMode = "system" | "dark" | "silver";
export type Theme = "dark" | "silver";

export const THEME_KEY = "ra-theme";
export const THEME_MODES: { mode: ThemeMode; label: string }[] = [
  { mode: "system", label: "시스템" },
  { mode: "dark", label: "블랙" },
  { mode: "silver", label: "실버" },
];

const LIGHT = "(prefers-color-scheme: light)";

export function parseMode(value: string | null | undefined): ThemeMode {
  return value === "dark" || value === "silver" ? value : "system";
}

export function resolveTheme(mode: ThemeMode, prefersLight: boolean): Theme {
  if (mode !== "system") return mode;
  return prefersLight ? "silver" : "dark";
}

export function applyTheme(mode: ThemeMode) {
  document.documentElement.dataset.theme = resolveTheme(mode, window.matchMedia(LIGHT).matches);
}

/**
 * 첫 페인트 전에 <head>에서 실행하는 스크립트. 저장 값을 읽어 data-theme을 정하고,
 * system이면 OS 설정이 바뀔 때 따라간다. 저장소를 못 읽으면 블랙으로 둔다.
 */
export const THEME_BOOT = `(function(){var d=document.documentElement,q=window.matchMedia("${LIGHT}");function m(){try{var v=localStorage.getItem("${THEME_KEY}");return v==="dark"||v==="silver"?v:"system"}catch(e){return"system"}}function a(){var v=m();d.dataset.theme=v==="system"?(q.matches?"silver":"dark"):v}a();q.addEventListener("change",function(){if(m()==="system")a()})})();`;
