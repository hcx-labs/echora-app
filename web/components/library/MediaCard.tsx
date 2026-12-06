"use client";

import { Pause, Play } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import TransitionLink from "../shell/TransitionLink";
import Artwork from "../ui/Artwork";
import styles from "./library.module.css";

/**
 * An album, artist, mix or curation tile: artwork (or any ``art`` node), a title and a line
 * under it. The whole card links to ``href``; the round play button plays without navigating.
 */
export default function MediaCard({
  href,
  title,
  subtitle,
  src,
  fallbackSrc,
  art,
  round = false,
  playing = false,
  onPlay,
  playLabel,
}: {
  href: string;
  title: string;
  subtitle?: ReactNode;
  src?: string;
  /** Shown when ``src`` fails (an artist without a photo shows their album art). */
  fallbackSrc?: string;
  art?: ReactNode;
  round?: boolean;
  /** This collection is what is playing now. */
  playing?: boolean;
  onPlay?: () => void;
  playLabel?: string;
}) {
  return (
    <article className={cn(styles.card, round && styles.round)}>
      <TransitionLink href={href} className={styles.cardLink} aria-label={title} />
      <div className="relative">
        {art ?? (
          <Artwork src={src} fallbackSrc={fallbackSrc} className={styles.cardArt} sizes="200px" />
        )}
        {onPlay && (
          <button
            type="button"
            className={styles.cardPlay}
            data-active={playing || undefined}
            onClick={onPlay}
            aria-label={playLabel ?? `${playing ? "Pause" : "Play"} ${title}`}
          >
            {playing ? (
              <Pause fill="currentColor" />
            ) : (
              <Play fill="currentColor" className="ml-0.5" />
            )}
          </button>
        )}
      </div>
      <div className={styles.cardText}>
        <strong title={title}>{title}</strong>
        {subtitle && <small>{subtitle}</small>}
      </div>
    </article>
  );
}

export function CardSkeleton({ round = false, lines = 2 }: { round?: boolean; lines?: number }) {
  return (
    <div className={cn(styles.card, round && styles.round)} aria-hidden="true">
      <div className={styles.skeleton} />
      <div className={styles.cardText}>
        <span className="h-3 w-3/4 bg-surface" />
        {lines > 1 && <span className="h-3 w-1/2 bg-surface" />}
      </div>
    </div>
  );
}
