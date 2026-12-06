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
  artistImage,
  cover,
  fetchJson,
  startRadio,
  useConnection,
  type Album,
  type Artist,
  type ArtistInfo,
  type LibraryTrack,
} from "../library/catalog";
import Shelf from "../library/Shelf";
import styles from "../library/library.module.css";
import { usePlayer } from "../player/PlayerProvider";
import Artwork from "../ui/Artwork";
import { Button } from "../ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger } from "../ui/dialog";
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
  // Photo, biography, chart and similar artists from Navidrome; the page works without them.
  const [info, setInfo] = useState<ArtistInfo | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    queueMicrotask(() => !abort.signal.aborted && setInfo(null));
    fetchJson<ArtistInfo>(
      `/api/v1/library/artists/info?${new URLSearchParams({ artist })}`,
      abort.signal,
    )
      .then((next) => !abort.signal.aborted && setInfo(next))
      .catch(() => {});
    return () => abort.abort();
  }, [artist]);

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
  const art = cover(connection, info?.image ?? (summary ? artistImage(summary) : null), 640);
  // Popular: the charts' order for songs the user has, then the user's own most played.
  const ranked = useMemo(() => {
    const charted = info?.popular ?? [];
    const seen = new Set(charted.map((song) => song.id));
    return [...charted, ...songs.filter((song) => !seen.has(song.id))];
  }, [info, songs]);
  const popular = expanded ? ranked.slice(0, POPULAR * 2) : ranked.slice(0, POPULAR);

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <CollectionHero
        round
        kind="Artist"
        title={artist}
        backdrop={art}
        aside={
          info?.biography ? (
            <HeroBio artist={artist} biography={info.biography} sourceUrl={info.source_url} />
          ) : undefined
        }
        art={
          <Artwork
            src={art}
            fallbackSrc={cover(connection, summary?.cover_art, 640)}
            sizes="240px"
            className="rounded-full"
          />
        }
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
            <SoundAround
              artist={artist}
              connection={connection}
              fans={info ? info.similar : null}
            />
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

/** The start of the artist's biography, and all of it in a dialog. */
function HeroBio({
  artist,
  biography,
  sourceUrl,
}: {
  artist: string;
  biography: string;
  sourceUrl?: string | null;
}) {
  const paragraphs = biography.split("\n");
  return (
    <>
      <p className={styles.heroBio}>{paragraphs.join(" ")}</p>
      <Dialog>
        <DialogTrigger asChild>
          <button type="button" className={styles.heroBioMore}>
            Read more
          </button>
        </DialogTrigger>
        <DialogContent className="max-h-[80vh] overflow-y-auto sm:max-w-xl">
          <DialogHeader>
            <DialogTitle>About {artist}</DialogTitle>
          </DialogHeader>
          <div className="grid gap-3 text-sm leading-relaxed text-muted-foreground">
            {paragraphs.map((paragraph, index) => (
              <p key={index}>{paragraph}</p>
            ))}
          </div>
          {sourceUrl && (
            <a
              href={sourceUrl}
              target="_blank"
              rel="noreferrer"
              className="text-xs text-subtle-foreground hover:text-foreground hover:underline"
            >
              Biography from Last.fm
            </a>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}

/**
 * "Fans also like" and the facets of the artist's sound. Fans come from Navidrome's similar
 * artists (``fans``) when it has some, else from the sound analysis.
 */
function SoundAround({
  artist,
  connection,
  fans,
}: {
  artist: string;
  connection: string;
  fans: Artist[] | null;
}) {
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

  const bySound = useMemo(() => {
    const byName = new Map(artists.map((item) => [item.name, item]));
    return similar
      .map((item) => byName.get(item.artist))
      .filter((item): item is Artist => Boolean(item));
  }, [artists, similar]);
  const fromNavidrome = Boolean(fans?.length);
  const ordered = fromNavidrome ? fans! : bySound;

  if (state === "unavailable" && !fromNavidrome) return null;
  return (
    <>
      <Shelf
        title="Fans also like"
        description={
          fromNavidrome
            ? "Similar artists you have songs by, from Navidrome."
            : "Artists in your library whose sound overlaps this one."
        }
        loading={!fromNavidrome && state === "loading"}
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
