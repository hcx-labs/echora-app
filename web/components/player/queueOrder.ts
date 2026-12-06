// Pure queue arithmetic for the player: shuffle, repeat and adding songs. Items only need an id.

export type RepeatMode = "off" | "all" | "one";
type Item = { id: string };

/** A Fisher–Yates shuffle with an injectable random source (tests pass a seeded one). */
export function shuffled<T>(items: readonly T[], random: () => number = Math.random): T[] {
  const result = [...items];
  for (let index = result.length - 1; index > 0; index--) {
    const other = Math.floor(random() * (index + 1));
    [result[index], result[other]] = [result[other], result[index]];
  }
  return result;
}

/**
 * Shuffle what has not played yet: songs up to and including the current one keep their place,
 * so turning shuffle on never interrupts or repeats what you heard.
 */
export function shuffleUpcoming<T extends Item>(
  queue: readonly T[],
  index: number,
  random: () => number = Math.random,
): T[] {
  const keep = Math.max(index + 1, 0);
  return [...queue.slice(0, keep), ...shuffled(queue.slice(keep), random)];
}

/**
 * Turning shuffle off: the current song stays current, and what follows it is the original
 * order after that song (songs added while shuffled keep their place at the end).
 */
export function unshuffle<T extends Item>(
  queue: readonly T[],
  index: number,
  original: readonly T[],
): { queue: T[]; index: number } {
  const current = queue[index];
  if (!current) return { queue: [...queue], index };
  const known = new Set(original.map((item) => item.id));
  const added = queue.filter((item) => !known.has(item.id));
  const present = new Set(queue.map((item) => item.id));
  const ordered = [...original.filter((item) => present.has(item.id)), ...added];
  return { queue: ordered, index: ordered.findIndex((item) => item.id === current.id) };
}

/** The index to play after ``index`` ends or is skipped, or -1 to stop. */
export function nextIndex(
  length: number,
  index: number,
  repeat: RepeatMode,
  { skipped = false }: { skipped?: boolean } = {},
): number {
  if (length === 0 || index < 0) return -1;
  // Repeat one replays a song that ended, but a skip still moves on.
  if (repeat === "one" && !skipped) return index;
  if (index < length - 1) return index + 1;
  return repeat === "off" ? -1 : 0;
}

/** Append songs to the end, without duplicating any already queued. */
export function appendToQueue<T extends Item>(queue: readonly T[], items: readonly T[]): T[] {
  const present = new Set(queue.map((item) => item.id));
  return [...queue, ...items.filter((item) => !present.has(item.id) && present.add(item.id))];
}

export function cycleRepeat(mode: RepeatMode): RepeatMode {
  return mode === "off" ? "all" : mode === "all" ? "one" : "off";
}
