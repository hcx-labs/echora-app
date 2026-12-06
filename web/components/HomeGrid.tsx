"use client";

import { useSearchParams } from "next/navigation";
import { setUrl } from "./shell/urlState";
import {
  ArrowUpRight,
  LibraryBig,
  ListMusic,
  Orbit,
  Pause,
  Play,
  RefreshCw,
  WandSparkles,
} from "lucide-react";
import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { EmptyState } from "./layout/empty-state";
import TransitionLink from "./shell/TransitionLink";
import { usePlayer } from "./player/PlayerProvider";
import { getCachedUser } from "./session/sessionUser";
import Artwork from "./ui/Artwork";
import { Button } from "./ui/button";
import { Notice } from "./ui/notice";
import { Tabs, TabsList, TabsTrigger } from "./ui/tabs";
import { formatDuration } from "./ui/TrackRow";
import { AlbumCard, ArtistCard, MixCard, QuickTile } from "./library/Cards";
import {
  cover,
  fetchJson,
  greeting,
  toPlayerTracks,
  useConnection,
  type Album,
  type Artist,
  type LibraryTrack,
} from "./library/catalog";
import { MixCover, useCollectionPlayback } from "./library/Collection";
import MediaCard from "./library/MediaCard";
import { useMixes } from "./library/MixesView";
import Shelf from "./library/Shelf";
import styles from "./library/library.module.css";

type Curation = { id: string; name: string; tracks: LibraryTrack[] };
type Period = "7day" | "1month" | "12month" | "overall";
// Last.fm ranks listening periods; Navidrome only has all-time play counts.
type TopTracks = {
  available: boolean;
  source?: "lastfm" | "navidrome" | null;
  tracks: (LibraryTrack & { play_count?: number })[];
};
const periods: [Period, string][] = [
  ["7day", "Week"],
  ["1month", "Month"],
  ["12month", "Year"],
  ["overall", "All time"],
];
const periodSlugs: [Period, string][] = [
  ["7day", "week"],
  ["1month", "month"],
  ["12month", "year"],
  ["overall", "all"],
];
const tools = [
  {
    title: "Find any song",
    note: "Search, hum a melody, or match a recording.",
    href: "/library",
    Icon: LibraryBig,
  },
  {
    title: "Make a curation",
    note: "Turn a sound or a feeling into a living playlist.",
    href: "/curate",
    Icon: WandSparkles,
  },
  { title: "Enter the galaxy", note: "See how your songs connect.", href: "/galaxy", Icon: Orbit },
];

type ListState<T> = { items: T[] | null; total: number; failed: boolean };

/** Load a list once; ``items`` is ``null`` while loading and ``[]`` when it failed. */
function useList<T>(url: string, key: string, retry = 0): ListState<T> {
  const [state, setState] = useState<ListState<T>>({ items: null, total: 0, failed: false });
  useEffect(() => {
    const abort = new AbortController();
    fetchJson<Record<string, unknown>>(url, abort.signal)
      .then((body) => {
        if (!abort.signal.aborted)
          setState({
            items: (body[key] as T[]) || [],
            total: Number(body.total) || 0,
            failed: false,
          });
      })
      .catch(() => {
        if (!abort.signal.aborted) setState({ items: [], total: 0, failed: true });
      });
    return () => abort.abort();
  }, [url, key, retry]);
  return state;
}

export default function HomeGrid() {
  const player = usePlayer();
  const connection = useConnection();
  const [retry, setRetry] = useState(0);
  const { mixes } = useMixes();
  const jumpBack = useList<Album>(
    "/api/v1/library/albums?sort=played&played_only=true&limit=20",
    "albums",
    retry,
  );
  const recentAlbums = useList<Album>(
    "/api/v1/library/albums?sort=recent&limit=20",
    "albums",
    retry,
  );
  const topArtists = useList<Artist>(
    "/api/v1/library/artists?sort=plays&limit=20",
    "artists",
    retry,
  );
  const library = useList<LibraryTrack>(
    "/api/v1/library/tracks?limit=1&sort_by=date_added&sort_direction=desc",
    "tracks",
    retry,
  );
  const curations = useList<Curation>("/api/v1/curations", "curations", retry);
  const firstName = (getCachedUser()?.display_name || "").split(/\s+/)[0];
  const [hello, setHello] = useState("Welcome back");
  useEffect(() => queueMicrotask(() => setHello(greeting())), []);

  const empty = library.items !== null && !library.failed && library.total === 0;

  // Quick picks: two rows of tiles, your curations first, today's mixes after.
  const curationTiles = (curations.items ?? []).slice(0, 4).map((curation) => ({
    key: curation.id,
    href: `/curate/${curation.id}`,
    title: curation.name,
    art: (
      <Collage
        covers={curation.tracks
          .map((track) => cover(connection, track.cover_art, 120))
          .filter((value): value is string => Boolean(value))
          .slice(0, 4)}
      />
    ),
    tracks: curation.tracks,
  }));
  const mixTiles = (mixes ?? []).map((mix) => ({
    key: mix.id,
    href: `/mixes/${encodeURIComponent(mix.id)}`,
    title: mix.title,
    art: <MixCover mix={mix} connection={connection} size={120} label={false} badge={false} />,
    tracks: mix.tracks,
  }));
  const quick = [...curationTiles, ...mixTiles].slice(0, 8);

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <div className="px-[var(--gutter)] pt-8 pb-16 max-md:pt-5">
        <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div className="min-w-0">
            <h1 className="text-[30px] leading-tight font-extrabold tracking-tight max-md:text-[24px]">
              {hello}
              {firstName ? `, ${firstName}` : ""}
            </h1>
            {library.items !== null && library.total > 0 && (
              <p className="mt-1 text-[13px] text-muted-foreground">
                {library.total.toLocaleString()} songs in your library
              </p>
            )}
          </div>
          <Button asChild variant="outline" size="sm" className="rounded-full">
            <TransitionLink href="/sync">
              <RefreshCw />
              Sync
            </TransitionLink>
          </Button>
        </header>

        {empty ? (
          <EmptyState
            icon={<LibraryBig />}
            title="Your next discovery starts here"
            description="Sync your library to bring your music into Echora."
            actions={
              <Button asChild>
                <TransitionLink href="/sync">
                  <RefreshCw />
                  Sync library
                </TransitionLink>
              </Button>
            }
          />
        ) : (
          <>
            {library.failed && (
              <Notice
                tone="error"
                action={
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setRetry((value) => value + 1)}
                  >
                    Try again
                  </Button>
                }
              >
                Could not load your library. Try again or check your connection in Settings.
              </Notice>
            )}
            {quick.length > 0 && (
              <div className={styles.quick}>
                {quick.map(({ key, ...item }) => (
                  <QuickPick key={key} {...item} connection={connection} />
                ))}
              </div>
            )}

            <Shelf
              title="Made for you"
              description="Fresh every day from what you play."
              href="/mixes"
              loading={mixes === null}
            >
              {(mixes ?? []).map((mix) => (
                <MixCard key={mix.id} mix={mix} connection={connection} />
              ))}
            </Shelf>

            {(jumpBack.items === null || jumpBack.items.length > 0) && (
              <Shelf title="Jump back in" loading={jumpBack.items === null} href="/albums">
                {(jumpBack.items ?? []).map((album) => (
                  <AlbumCard key={album.id} album={album} connection={connection} />
                ))}
              </Shelf>
            )}

            <TopTracks connection={connection} />

            {(topArtists.items === null || topArtists.items.length > 0) && (
              <Shelf
                title="Your top artists"
                href="/artists"
                loading={topArtists.items === null}
                round
              >
                {(topArtists.items ?? []).map((artist) => (
                  <ArtistCard key={artist.name} artist={artist} connection={connection} />
                ))}
              </Shelf>
            )}

            <Shelf title="Recently added" href="/albums" loading={recentAlbums.items === null}>
              {(recentAlbums.items ?? []).map((album) => (
                <AlbumCard key={album.id} album={album} connection={connection} />
              ))}
            </Shelf>

            <Shelf
              title="Your curations"
              href="/curate"
              hrefLabel={curations.items?.length ? "Show all" : "Create one"}
              loading={curations.items === null}
            >
              {(curations.items ?? []).map((curation) => (
                <MediaCard
                  key={curation.id}
                  href={`/curate/${curation.id}`}
                  title={curation.name}
                  subtitle={`Curation • ${curation.tracks.length} songs`}
                  art={
                    <Collage
                      covers={curation.tracks
                        .map((track) => cover(connection, track.cover_art, 200))
                        .filter((value): value is string => Boolean(value))
                        .slice(0, 4)}
                    />
                  }
                  playing={
                    player.playing &&
                    Boolean(player.track && curation.tracks.some((t) => t.id === player.track!.id))
                  }
                  onPlay={() => player.playQueue(toPlayerTracks(curation.tracks, connection), 0)}
                />
              ))}
              {curations.items?.length === 0 && (
                <TransitionLink
                  href="/curate"
                  className="flex aspect-square flex-col items-center justify-center gap-3 border border-dashed border-border-strong p-4 text-center hover:border-primary/60 hover:bg-surface"
                >
                  <ListMusic className="size-6 text-primary" />
                  <strong className="text-[13px] font-semibold">Create your first curation</strong>
                  <span className="text-xs text-muted-foreground">
                    A mood, a melody, a late-night drive.
                  </span>
                </TransitionLink>
              )}
            </Shelf>

            <section className={styles.shelf} aria-labelledby="explore-echora">
              <header className={styles.shelfHeader}>
                <h2 id="explore-echora">Explore Echora</h2>
              </header>
              <div className="grid gap-3 md:grid-cols-3">
                {tools.map(({ title, note, href, Icon }) => (
                  <TransitionLink
                    key={href}
                    href={href}
                    className="group flex items-center gap-3 bg-surface p-4 transition-colors hover:bg-raised"
                  >
                    <span className="grid size-10 shrink-0 place-items-center bg-raised text-primary group-hover:bg-surface">
                      <Icon className="size-5" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <strong className="block text-[13px] font-semibold">{title}</strong>
                      <span className="mt-0.5 block text-xs leading-relaxed text-muted-foreground">
                        {note}
                      </span>
                    </span>
                    <ArrowUpRight className="size-4 text-subtle-foreground group-hover:text-foreground" />
                  </TransitionLink>
                ))}
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
}

function QuickPick({
  href,
  title,
  art,
  tracks,
  connection,
}: {
  href: string;
  title: string;
  art: React.ReactNode;
  tracks: LibraryTrack[];
  connection: string;
}) {
  const playback = useCollectionPlayback(tracks, connection);
  return (
    <QuickTile
      href={href}
      title={title}
      art={art}
      playing={playback.playing}
      onPlay={playback.playable ? playback.toggle : undefined}
    />
  );
}

/** Most played songs: Last.fm periods when connected, else Navidrome's all-time counts. */
function TopTracks({ connection }: { connection: string }) {
  const player = usePlayer();
  // The period is in the URL (/home?period=year) so it survives reloads.
  const periodSlug = useSearchParams().get("period");
  const period: Period = periodSlugs.find(([, slug]) => slug === periodSlug)?.[0] ?? "1month";
  const setPeriod = (next: Period) =>
    setUrl(
      next === "1month"
        ? "/home"
        : `/home?period=${periodSlugs.find(([value]) => value === next)?.[1]}`,
      "replace",
    );
  const [top, setTop] = useState<TopTracks | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const abort = new AbortController();
    queueMicrotask(() => {
      if (abort.signal.aborted) return;
      setLoading(true);
      setError("");
    });
    fetchJson<TopTracks>(`/api/v1/library/top-tracks?limit=10&period=${period}`, abort.signal)
      .then((body) => !abort.signal.aborted && setTop(body))
      .catch((reason) => {
        if (!abort.signal.aborted && reason.name !== "AbortError")
          setError(reason.message || "Most played tracks are unavailable right now.");
      })
      .finally(() => !abort.signal.aborted && setLoading(false));
    return () => abort.abort();
  }, [period]);
  const tracks = top?.tracks ?? [];
  const playable = toPlayerTracks(tracks, connection);
  function playFrom(index: number) {
    const target = tracks[index];
    if (player.track?.id === target.id) return player.toggle();
    const start = playable.findIndex((item) => item.id === target.id);
    if (start >= 0) player.playQueue(playable, start);
  }
  if (top && !top.available) return null;
  return (
    <section className={styles.shelf} aria-labelledby="most-played">
      <header className={styles.shelfHeader}>
        <div className="min-w-0">
          <h2 id="most-played">Most played</h2>
          <p>
            {top?.source === "navidrome"
              ? "All-time plays from Navidrome. Connect Last.fm in Settings for weekly and yearly charts."
              : "Your top songs from Last.fm, matched to your library."}
          </p>
        </div>
        {top?.source !== "navidrome" && (
          <Tabs value={period} onValueChange={(value) => setPeriod(value as Period)}>
            <TabsList aria-label="Listening period" className="h-8">
              {periods.map(([value, label]) => (
                <TabsTrigger key={value} value={value} className="px-2.5 text-xs">
                  {label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        )}
      </header>
      {error ? (
        <Notice tone="warning" title="Most played unavailable">
          {error}
        </Notice>
      ) : top && !tracks.length ? (
        <p className="py-6 text-[13px] text-muted-foreground">
          {top.source === "navidrome"
            ? "Navidrome has no plays recorded for your library yet."
            : "No plays matched your library for this period."}
        </p>
      ) : (
        <ol
          key={period}
          className={cn(
            "motion-fade grid gap-x-8 transition-opacity lg:grid-flow-col lg:grid-cols-2 lg:grid-rows-5",
            loading && "opacity-50",
          )}
        >
          {(top ? tracks : Array.from({ length: 10 }, () => null)).map((track, index) => {
            if (!track)
              return <li key={index} className="h-[60px] animate-pulse border-b border-border" />;
            const current = player.track?.id === track.id;
            const playing = current && player.playing;
            return (
              <li
                key={track.id}
                className={cn(
                  "group grid grid-cols-[28px_44px_minmax(0,1fr)_auto] items-center gap-3 border-b border-border px-2 py-2 hover:bg-surface",
                  current && "bg-raised",
                )}
              >
                <Button
                  size="icon-sm"
                  variant="ghost"
                  disabled={!playable.some((item) => item.id === track.id)}
                  aria-label={`${playing ? "Pause" : "Play"} ${track.title}`}
                  onClick={() => playFrom(index)}
                >
                  {playing ? (
                    <Pause className="text-primary" fill="currentColor" />
                  ) : (
                    <>
                      <span className="text-xs font-semibold tabular-nums text-subtle-foreground group-hover:hidden">
                        {index + 1}
                      </span>
                      <Play className="hidden group-hover:block" fill="currentColor" />
                    </>
                  )}
                </Button>
                <Artwork
                  trackId={track.id}
                  src={cover(connection, track.cover_art, 96)}
                  className="size-11"
                />
                <div className="min-w-0">
                  <div
                    className={cn("truncate text-[13px] font-semibold", current && "text-primary")}
                  >
                    {track.title}
                  </div>
                  <div className="truncate text-xs text-muted-foreground">
                    {track.artist || "Unknown artist"}
                  </div>
                </div>
                <div className="text-right text-xs tabular-nums text-muted-foreground">
                  <span className="font-medium text-foreground">
                    {(track.play_count || 0).toLocaleString()}
                  </span>{" "}
                  plays
                  <span className="ml-3 max-sm:hidden">
                    {formatDuration(track.duration_seconds)}
                  </span>
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}

/** Up to four covers in a 2×2 grid. */
function Collage({ covers }: { covers: string[] }) {
  if (!covers.length) return <Artwork className="w-full" />;
  const cells = covers.length >= 4 ? covers.slice(0, 4) : covers.slice(0, 1);
  return (
    <div
      className={cn(
        "grid aspect-square w-full overflow-hidden bg-raised",
        cells.length === 4 ? "grid-cols-2" : "grid-cols-1",
      )}
    >
      {cells.map((src, index) => (
        <Artwork key={`${src}-${index}`} src={src} sizes="100px" className="size-full" />
      ))}
    </div>
  );
}
