"use client";

import Image from "next/image";
import { useState } from "react";
import styles from "./LoadingImage.module.css";

const loadedArtwork = new Set<string>();

/** An image that fades in once loaded. If ``src`` fails, ``fallbackSrc`` is shown instead. */
export default function LoadingImage({
  src: requested,
  fallbackSrc,
  alt = "",
  sizes,
  priority = false,
  className = "",
}: {
  src: string;
  fallbackSrc?: string;
  alt?: string;
  sizes: string;
  priority?: boolean;
  className?: string;
}) {
  const [failedSrc, setFailedSrc] = useState("");
  const src = failedSrc === requested && fallbackSrc ? fallbackSrc : requested;
  const [loadedSrc, setLoadedSrc] = useState(() => (loadedArtwork.has(src) ? src : ""));
  const loaded = loadedSrc === src || loadedArtwork.has(src) || (failedSrc === src && !fallbackSrc);
  function markLoaded() {
    loadedArtwork.add(src);
    setLoadedSrc(src);
  }
  function markFailed() {
    if (src === requested) setFailedSrc(requested);
  }
  return (
    <span className={`${styles.frame} ${className}`}>
      {!loaded && <i className={styles.spinner} aria-label="Loading artwork" />}
      <Image
        unoptimized
        fill
        sizes={sizes}
        priority={priority}
        src={src}
        alt={alt}
        className={loaded ? styles.loaded : styles.loading}
        onLoad={markLoaded}
        onError={markFailed}
      />
    </span>
  );
}
