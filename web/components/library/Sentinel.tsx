"use client";

import { useEffect, useRef } from "react";

/** Calls ``onVisible`` whenever it scrolls near the viewport: the end of an endless list. */
export default function Sentinel({ onVisible }: { onVisible: () => void }) {
  const element = useRef<HTMLDivElement>(null);
  const callback = useRef(onVisible);
  useEffect(() => {
    callback.current = onVisible;
  });
  useEffect(() => {
    if (!element.current) return;
    const observer = new IntersectionObserver(
      (entries) => entries.some((entry) => entry.isIntersecting) && callback.current(),
      { rootMargin: "600px" },
    );
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  return <div ref={element} className="h-px" aria-hidden="true" />;
}
