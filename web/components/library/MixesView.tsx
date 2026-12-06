"use client";

import { Radio, RefreshCw, Search } from "lucide-react";
import { useDeferredValue, useEffect, useState } from "react";
import { PageHeader } from "../layout/page-header";
import { usePlayer } from "../player/PlayerProvider";
import Artwork from "../ui/Artwork";
import { Button } from "../ui/button";
import { Input } from "../ui/input";
import { Notice } from "../ui/notice";
import { LoadingState } from "../ui/spinner";
import { MixCard } from "./Cards";
import {
  artistImage,
  cover,
  fetchJson,
  startRadio,
  useConnection,
  type Artist,
  type LibraryTrack,
  type Mix,
} from "./catalog";
import {
  CollectionActions,
  CollectionHero,
  MixCover,
  SongList,
  mixKindLabel,
  useCollectionPlayback,
} from "./Collection";
import { CardSkeleton } from "./MediaCard";
import styles from "./library.module.css";

// Mixes are computed once per day per user; keep the answer for the session.
let cached: { day: string; mixes: Mix[] } | null = null;
const today = () => new Date().toISOString().slice(0, 10);

export function useMixes() {
  const [mixes, setMixes] = useState<Mix[] | null>(() =>
    cached?.day === today() ? cached.mixes : null,
  );
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (cached?.day === today() && attempt === 0) return;
    const abort = new AbortController();
    fetchJson<{ mixes: Mix[] }>("/api/v1/library/mixes", abort.signal)
      .then((body) => {
        cached = { day: today(), mixes: body.mixes };
        if (!abort.signal.aborted) {
          setMixes(body.mixes);
          setError("");
        }
      })
      .catch((reason) => {
        if (!abort.signal.aborted) setError(reason.message || "Could not make your mixes");
      });
    return () => abort.abort();
  }, [attempt]);
  return { mixes, error, retry: () => setAttempt((value) => value + 1) };
}

/** "Made for you": today's mixes, and a radio from any artist or song. */
export function MixesView() {
  const connection = useConnection();
  const { mixes, error, retry } = useMixes();
  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <PageHeader
        eyebrow="Made for you"
        title="Mixes"
        description="New every day from what you play: your favourite artists and the songs around them, discoveries, and songs worth coming back to."
      />
      <div className="px-[var(--gutter)] pb-16">
        {error ? (
          <Notice
            tone="error"
            action={
              <Button variant="outline" size="sm" onClick={retry}>
                <RefreshCw />
                Retry
              </Button>
            }
          >
            {error}
          </Notice>
        ) : (
          <div className={styles.grid}>
            {mixes
              ? mixes.map((mix) => <MixCard key={mix.id} mix={mix} connection={connection} />)
              : Array.from({ length: 8 }, (_, index) => <CardSkeleton key={index} />)}
          </div>
        )}
        {mixes?.length === 0 && (
          <Notice>Play a few songs and your mixes will appear here tomorrow.</Notice>
        )}
        <RadioStarter connection={connection} />
      </div>
    </div>
  );
}

/** Search an artist or song to start a radio from it. */
function RadioStarter({ connection }: { connection: string }) {
  const player = usePlayer();
  const [query, setQuery] = useState("");
  const deferred = useDeferredValue(query.trim());
  const [artists, setArtists] = useState<Artist[]>([]);
  const [songs, setSongs] = useState<LibraryTrack[]>([]);
  useEffect(() => {
    const abort = new AbortController();
    if (!deferred) {
      queueMicrotask(() => {
        setArtists([]);
        setSongs([]);
      });
      return;
    }
    Promise.all([
      fetchJson<{ artists: Artist[] }>(
        `/api/v1/library/artists?${new URLSearchParams({ q: deferred, sort: "plays", limit: "4" })}`,
        abort.signal,
      ),
      fetchJson<{ tracks: LibraryTrack[] }>(
        `/api/v1/library/tracks?${new URLSearchParams({ q: deferred, limit: "6" })}`,
        abort.signal,
      ),
    ])
      .then(([foundArtists, foundSongs]) => {
        if (abort.signal.aborted) return;
        setArtists(foundArtists.artists);
        setSongs(foundSongs.tracks);
      })
      .catch(() => {});
    return () => abort.abort();
  }, [deferred]);
  const results = [
    ...artists.map((artist) => ({
      key: `artist:${artist.name}`,
      title: artist.name,
      detail: "Artist radio",
      art: cover(connection, artistImage(artist), 96),
      fallback: cover(connection, artist.cover_art, 96),
      round: true,
      start: () => void startRadio(player, connection, { artist: artist.name }, artist.name),
    })),
    ...songs.map((song) => ({
      key: song.id,
      title: song.title,
      detail: `Song radio • ${song.artist || "Unknown artist"}`,
      art: cover(connection, song.cover_art, 96),
      fallback: undefined,
      round: false,
      start: () => void startRadio(player, connection, { trackId: song.id }, song.title),
    })),
  ];
  return (
    <section aria-labelledby="radio-starter" className="mt-12">
      <h2 id="radio-starter" className={styles.sectionTitle}>
        Start a radio
      </h2>
      <p className="-mt-2 mb-4 text-xs text-muted-foreground">
        Pick any artist or song; Echora queues what sounds closest to it.
      </p>
      <label className="relative block max-w-md">
        <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-subtle-foreground" />
        <Input
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Artist or song"
          aria-label="Search an artist or song for radio"
          className="rounded-full pl-9"
        />
      </label>
      {results.length > 0 && (
        <ul className="mt-4 grid max-w-3xl gap-1 sm:grid-cols-2">
          {results.map((result) => (
            <li key={result.key}>
              <button
                type="button"
                onClick={result.start}
                className="flex w-full items-center gap-3 p-2 text-left hover:bg-surface"
              >
                <Artwork
                  src={result.art}
                  fallbackSrc={result.fallback}
                  sizes="44px"
                  className={result.round ? "size-11 shrink-0 rounded-full" : "size-11 shrink-0"}
                />
                <span className="min-w-0 flex-1">
                  <strong className="block truncate text-[13px] font-semibold">
                    {result.title}
                  </strong>
                  <small className="block truncate text-xs text-muted-foreground">
                    {result.detail}
                  </small>
                </span>
                <Radio className="size-4 shrink-0 text-primary" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

/** One of today's mixes. */
export function MixView({ mixId }: { mixId: string }) {
  const connection = useConnection();
  const player = usePlayer();
  const { mixes, error } = useMixes();
  const mix = mixes?.find((item) => item.id === mixId);
  const playback = useCollectionPlayback(mix?.tracks ?? [], connection);
  if (error)
    return (
      <div className="p-[var(--gutter)]">
        <Notice tone="error">{error}</Notice>
      </div>
    );
  if (!mixes) return <LoadingState label="Mixing…" />;
  if (!mix)
    return (
      <div className="p-[var(--gutter)]">
        <Notice>This mix is not in today’s set. Mixes change every day.</Notice>
      </div>
    );
  const duration = mix.tracks.reduce((total, track) => total + track.duration_seconds, 0);
  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <CollectionHero
        kind={mixKindLabel(mix.kind)}
        title={mix.title}
        backdrop={cover(connection, mix.tracks.find((track) => track.cover_art)?.cover_art, 400)}
        art={<MixCover mix={mix} connection={connection} size={480} label={false} />}
        description={mix.description}
        meta={[
          "Made for you",
          `${mix.tracks.length} songs`,
          `about ${Math.round(duration / 60)} min`,
        ]}
      />
      <CollectionActions
        playback={playback}
        onRadio={
          mix.seed
            ? () => void startRadio(player, connection, { artist: mix.seed! }, mix.seed!)
            : undefined
        }
        radioLabel="Artist radio"
      />
      <div className="px-[var(--gutter)] pb-16">
        <SongList tracks={mix.tracks} connection={connection} />
      </div>
    </div>
  );
}
