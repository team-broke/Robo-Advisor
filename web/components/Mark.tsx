/** 기존 로고 마크(dashboard/assets/mark.svg)를 흑백으로 옮긴 것. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect x="2" y="2" width="28" height="28" rx="8" fill="var(--ink)" />
      <path
        d="M9 21.5 14.5 15l4 3.5L23.5 10"
        fill="none"
        stroke="var(--bg)"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="23.5" cy="10" r="2.2" fill="var(--bg)" />
    </svg>
  );
}
