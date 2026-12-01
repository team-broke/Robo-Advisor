import type { NextConfig } from "next";

const config: NextConfig = {
  // dev.sh는 .next-dev를 써서, 개발 서버를 띄운 채 빌드해도 서로 산출물을 덮어쓰지 않는다.
  distDir: process.env.NEXT_DIST_DIR || ".next",
  output: "standalone",
  poweredByHeader: false,
  devIndicators: false,
  reactStrictMode: true,
};

export default config;
