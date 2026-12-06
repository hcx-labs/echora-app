"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchJson } from "./catalog";

/**
 * Pages of a list endpoint that answers ``{[key]: T[], total}``; ``loadMore`` fetches the next
 * (a ``Sentinel`` at the list's end calls it). Changing ``url`` (its filters) starts over.
 */
export function usePaged<T>(url: string, key: string, pageSize = 60) {
  const [items, setItems] = useState<T[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const state = useRef({ url, offset: 0, busy: false, done: false });

  const load = useCallback(
    async (reset: boolean) => {
      const current = state.current;
      if (current.busy || (!reset && current.done)) return;
      current.busy = true;
      const offset = reset ? 0 : current.offset;
      const requested = url;
      setLoading(true);
      try {
        const separator = url.includes("?") ? "&" : "?";
        const body = await fetchJson<Record<string, unknown> & { total: number }>(
          `${url}${separator}limit=${pageSize}&offset=${offset}`,
        );
        if (state.current.url !== requested) return;
        const page = (body[key] as T[]) || [];
        current.offset = offset + page.length;
        current.done = current.offset >= body.total || page.length === 0;
        setTotal(body.total);
        setItems((previous) => (reset ? page : [...previous, ...page]));
        setError("");
      } catch (reason) {
        if (state.current.url === requested)
          setError(reason instanceof Error ? reason.message : "Could not load");
      } finally {
        if (state.current.url === requested) {
          current.busy = false;
          setLoading(false);
        }
      }
    },
    [url, key, pageSize],
  );

  useEffect(() => {
    state.current = { url, offset: 0, busy: false, done: false };
    queueMicrotask(() => {
      setItems([]);
      setTotal(null);
      void load(true);
    });
  }, [url, load]);

  return { items, total, loading, error, loadMore: () => void load(false) };
}
