"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { cn } from "@/lib/utils";
import TransitionLink from "../shell/TransitionLink";
import { Button } from "../ui/button";
import { CardSkeleton } from "./MediaCard";
import styles from "./library.module.css";

/** A titled row of cards that scrolls sideways, with "Show all" and arrow buttons. */
export default function Shelf({
  title,
  description,
  href,
  hrefLabel = "Show all",
  loading = false,
  round = false,
  wide = false,
  actions,
  children,
}: {
  title: string;
  description?: ReactNode;
  href?: string;
  hrefLabel?: string;
  loading?: boolean;
  round?: boolean;
  wide?: boolean;
  actions?: ReactNode;
  children?: ReactNode;
}) {
  const row = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState({ start: true, end: true });
  const measure = useCallback(() => {
    const element = row.current;
    if (!element) return;
    setEdges({
      start: element.scrollLeft <= 4,
      end: element.scrollLeft + element.clientWidth >= element.scrollWidth - 4,
    });
  }, []);
  useEffect(() => {
    const element = row.current;
    if (!element) return;
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [measure, loading, children]);
  const page = (direction: 1 | -1) =>
    row.current?.scrollBy({ left: direction * row.current.clientWidth * 0.9, behavior: "smooth" });
  const id = `shelf-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  return (
    <section className={styles.shelf} aria-labelledby={id}>
      <header className={styles.shelfHeader}>
        <div className="min-w-0">
          <h2 id={id}>{title}</h2>
          {description && <p>{description}</p>}
        </div>
        <div className={styles.shelfTools}>
          {actions}
          {href && <TransitionLink href={href}>{hrefLabel}</TransitionLink>}
          <Button
            variant="ghost"
            size="icon-xs"
            className="max-md:hidden"
            onClick={() => page(-1)}
            disabled={edges.start}
            aria-label={`Scroll ${title} back`}
          >
            <ChevronLeft />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            className="max-md:hidden"
            onClick={() => page(1)}
            disabled={edges.end}
            aria-label={`Scroll ${title} forward`}
          >
            <ChevronRight />
          </Button>
        </div>
      </header>
      <div ref={row} onScroll={measure} className={cn(styles.shelfRow, wide && styles.wide)}>
        {loading
          ? Array.from({ length: 7 }, (_, index) => <CardSkeleton key={index} round={round} />)
          : children}
      </div>
    </section>
  );
}
