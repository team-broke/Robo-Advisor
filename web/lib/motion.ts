"use client";

import { useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";

/**
 * 움직임 줄이기 설정. 서버에는 이 설정이 없으므로 마운트 전에는 false를 돌려 첫 렌더를 서버 HTML과
 * 같게 두고(하이드레이션 불일치 방지), 마운트한 뒤에 실제 설정을 따른다.
 */
export function useReducedMotionSafe(): boolean {
  const reduce = useReducedMotion();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  return mounted && Boolean(reduce);
}
