import "pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css";
import "./globals.css";

import type { Metadata, Viewport } from "next";

import { ThemeSync } from "@/components/ThemeSync";
import { THEME_BOOT } from "@/lib/theme";

export const metadata: Metadata = {
  title: "Robo-Advisor",
  description: "자산배분 엔진의 제안을 지금 비중과 비교하고, 이유와 감수할 점을 함께 보여주는 로보어드바이저",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0b0c0d" },
    { media: "(prefers-color-scheme: light)", color: "#e6e7e9" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // data-theme은 첫 페인트 전에 THEME_BOOT가 정하므로 서버 HTML(속성 없음 = 블랙)과 다를 수 있다.
    <html lang="ko" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOT }} />
      </head>
      <body>
        <ThemeSync />
        {children}
      </body>
    </html>
  );
}
