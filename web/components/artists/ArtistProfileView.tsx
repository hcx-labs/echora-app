"use client";

import { ChevronDown, ChevronUp } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { cn } from "@/lib/utils";
import { AlbumCard, ArtistCard } from "../library/Cards";
import {
  CollectionActions,
  CollectionHero,
  SongList,
  useCollectionPlayback,
} from "../library/Collection";
import {
  cover,
  fetchJson,
  startRadio,
  useConnection,
  type Album,
  type Artist,
  type LibraryTrack,
} from "../library/catalog";
import Shelf from "../library/Shelf";
import styles from "../library/library.module.css";
import { usePlayer } from "../player/PlayerProvider";
import Artwork from "../ui/Artwork";
import { Button } from "../ui/button";
import { Notice } from "../ui/notice";
import { LoadingState } from "../ui/spinner";
import { Tabs, TabsList, TabsTrigger } from "../ui/tabs";

type Track = { id: string; title: string; artist?: string; album?: string };
type Facet = { index: number; weight: number; track_count: number; representative_track: Track };
type Profile = { artist: string; track_count: number; component_count: number; facets: Facet[] };
type Similar = { artist: string; similarity: number; track_count: number };

const POPULAR = 5;

/** An artist: their songs and albums, radio, and the artists and sounds around them. */
export default function ArtistProfileView({ artist }: { artist: string }) {
  const player = usePlayer();
  const connection = useConnection();
  const [summary, setSummary] = useState<Artist | null>(null);
  const [songs, setSongs] = useState<LibraryTrack[]>([]);
  const [albums, setAlbums] = useState<Album[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    queueMicrotask(() => {
      if (abort.signal.aborted) return;
      setLoading(true);
      setError("");
      setExpanded(false);
    });
    const songQuery = new URLSearchParams({
      artist,
      limit: "100",
      sort_by: "play_count",
      sort_direction: "desc",
    });
    Promise.all([
      fetchJson<{ artists: Artist[] }>(
        `/api/v1/library/artists?${new URLSearchParams({ name: artist })}`,
        abort.signal,
      ),
      fetchJson<{ tracks: LibraryTrack[] }>(`/api/v1/library/tracks?${songQuery}`, abort.signal),
      fetchJson<{ albums: Album[] }>(
        `/api/v1/library/albums?${new URLSearchParams({ artist, sort: "year", limit: "100" })}`,
        abort.signal,
      ),
    ])
      .then(([artists, tracks, discography]) => {
        if (abort.signal.aborted) return;
        setSummary(artists.artists[0] ?? null);
        setSongs(tracks.tracks);
        setAlbums(discography.albums);
      })
      .catch((reason) => {
        if (!abort.signal.aborted) setError(reason.message || "Could not load this artist");
      })
      .finally(() => {
        if (!abort.signal.aborted) setLoading(false);
      });
    return () => abort.abort();
  }, [artist]);

  const playback = useCollectionPlayback(songs, connection);
  // Their own releases first; albums they only feature on go under "Appears on".
  const own = albums.filter((album) => album.artist === artist);
  const appearsOn = albums.filter((album) => album.artist !== artist);
  const art = cover(connection, summary?.cover_art, 640);
  const popular = expanded ? songs.slice(0, POPULAR * 2) : songs.slice(0, POPULAR);

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <CollectionHero
        round
        kind="Artist"
        title={artist}
        backdrop={art}
        art={<Artwork src={art} sizes="240px" className="rounded-full" />}
        meta={
          summary
            ? [
                `${summary.tracks} song${summary.tracks === 1 ? "" : "s"}`,
                `${summary.albums} release${summary.albums === 1 ? "" : "s"}`,
                summary.play_count ? `${summary.play_count} plays` : null,
              ]
            : []
        }
      />
      <CollectionActions
        playback={playback}
        onRadio={() => void startRadio(player, connection, { artist }, artist)}
        radioLabel="Artist radio"
      />
      <div className="px-[var(--gutter)] pb-16">
        {loading ? (
          <LoadingState label="Loading artist…" />
        ) : error ? (
          <Notice tone="error">{error}</Notice>
        ) : !songs.length ? (
          <Notice>No songs by {artist} in your library.</Notice>
        ) : (
          <>
            <section aria-labelledby="popular">
              <h2 id="popular" className={styles.sectionTitle}>
                Popular
              </h2>
              <SongList tracks={popular} connection={connection} />
              {songs.length > POPULAR && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="mt-2"
                  onClick={() => setExpanded((value) => !value)}
                >
                  {expanded ? <ChevronUp /> : <ChevronDown />}
                  {expanded ? "Show less" : "Show more"}
                </Button>
              )}
            </section>
            {own.length > 0 && (
              <Shelf title="Discography">
                {own.map((album) => (
                  <AlbumCard key={album.id} album={album} connection={connection} subtitle="year" />
                ))}
              </Shelf>
            )}
            {appearsOn.length > 0 && (
              <Shelf title="Appears on">
                {appearsOn.map((album) => (
                  <AlbumCard key={album.id} album={album} connection={connection} />
                ))}
              </Shelf>
            )}
            <SoundAround artist={artist} connection={connection} />
            {songs.length > POPULAR * 2 && (
              <section aria-labelledby="all-songs">
                <h2 id="all-songs" className={styles.sectionTitle}>
                  All songs
                </h2>
                <SongList tracks={songs} connection={connection} />
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
}

/** "Fans also like" and the facets of the artist's sound, from the analysis. */
function SoundAround({ artist, connection }: { artist: string; connection: string }) {
  const [model, setModel] = useState("muq_mulan");
  const [profile, setProfile] = useState<Profile | null>(null);
  const [similar, setSimilar] = useState<Similar[]>([]);
  const [artists, setArtists] = useState<Artist[]>([]);
  const [state, setState] = useState<"loading" | "ready" | "unavailable">("loading");

  useEffect(() => {
    const abort = new AbortController();
    queueMicrotask(() => !abort.signal.aborted && setState("loading"));
    const query = new URLSearchParams({ artist, model });
    Promise.all([
      fetchJson<Profile>(`/api/v1/library/artists/profile?${query}`, abort.signal),
      fetchJson<{ results: Similar[] }>(`/api/v1/library/artists/similar?${query}`, abort.signal),
    ])
      .then(async ([nextProfile, nextSimilar]) => {
        const names = nextSimilar.results.map((item) => item.artist).slice(0, 12);
        const cards = names.length
          ? await fetchJson<{ artists: Artist[] }>(
              `/api/v1/library/artists?${new URLSearchParams(names.map((name) => ["name", name]))}&limit=12`,
              abort.signal,
            )
          : { artists: [] };
        if (abort.signal.aborted) return;
        setProfile(nextProfile);
        setSimilar(nextSimilar.results);
        setArtists(cards.artists);
        setState("ready");
      })
      .catch(() => {
        if (!abort.signal.aborted) setState("unavailable");
      });
    return () => abort.abort();
  }, [artist, model]);

  const ordered = useMemo(() => {
    const byName = new Map(artists.map((item) => [item.name, item]));
    return similar
      .map((item) => byName.get(item.artist))
      .filter((item): item is Artist => Boolean(item));
  }, [artists, similar]);

  if (state === "unavailable") return null;
  return (
    <>
      <Shelf
        title="Fans also like"
        description="Artists in your library whose sound overlaps this one."
        loading={state === "loading"}
        round
      >
        {ordered.map((item) => (
          <ArtistCard key={item.name} artist={item} connection={connection} />
        ))}
      </Shelf>
      {state === "ready" && profile && profile.facets.length > 0 && (
        <section aria-labelledby="sound-facets">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <h2 id="sound-facets" className={styles.sectionTitle}>
              Sound facets
            </h2>
            <Tabs value={model} onValueChange={setModel} className="mb-3.5">
              <TabsList aria-label="Representation">
                <TabsTrigger value="muq_mulan">Semantic</TabsTrigger>
                <TabsTrigger value="mert">Acoustic</TabsTrigger>
              </TabsList>
            </Tabs>
          </div>
          <p className="-mt-2 mb-5 max-w-[68ch] text-xs leading-relaxed text-muted-foreground">
            The distinct sounds across {profile.track_count} analyzed songs. Each facet is named
            after the song that represents it best.
          </p>
          <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {profile.facets.map((facet) => (
              <li key={facet.index} className="relative overflow-hidden bg-surface p-4">
                <span
                  className={cn("absolute inset-y-0 left-0 bg-primary/15")}
                  style={{ width: `${Math.round(facet.weight * 100)}%` }}
                  aria-hidden="true"
                />
                <div className="relative">
                  <p className="text-xs font-semibold text-primary tabular-nums">
                    {Math.round(facet.weight * 100)}% of the catalogue
                  </p>
                  <h3 className="mt-1 truncate text-sm font-semibold">
                    {facet.representative_track.title}
                  </h3>
                  <p className="mt-0.5 truncate text-xs text-muted-foreground">
                    {facet.track_count} song{facet.track_count === 1 ? "" : "s"}
                    {facet.representative_track.album
                      ? ` • ${facet.representative_track.album}`
                      : ""}
                  </p>
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}
    </>
  );
}
