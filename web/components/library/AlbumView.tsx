"use client";

import { Disc3 } from "lucide-react";
import { Fragment, useEffect, useState } from "react";
import TransitionLink from "../shell/TransitionLink";
import { usePlayer } from "../player/PlayerProvider";
import Artwork from "../ui/Artwork";
import { Notice } from "../ui/notice";
import { LoadingState } from "../ui/spinner";
import { AlbumCard } from "./Cards";
import {
  artistHref,
  cover,
  fetchJson,
  formatTotalDuration,
  startRadio,
  useConnection,
  type Album,
  type AlbumDetail,
  type LibraryTrack,
} from "./catalog";
import { CollectionActions, CollectionHero, SongList, useCollectionPlayback } from "./Collection";
import Shelf from "./Shelf";
import styles from "./library.module.css";

const kindOf = (tracks: number) => (tracks === 1 ? "Single" : tracks <= 6 ? "EP" : "Album");

export default function AlbumView({ albumId }: { albumId: string }) {
  const player = usePlayer();
  const connection = useConnection();
  const [album, setAlbum] = useState<AlbumDetail | null>(null);
  const [more, setMore] = useState<Album[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    const abort = new AbortController();
    queueMicrotask(() => {
      if (abort.signal.aborted) return;
      setAlbum(null);
      setMore([]);
      setError("");
    });
    fetchJson<AlbumDetail>(`/api/v1/library/albums/${encodeURIComponent(albumId)}`, abort.signal)
      .then(async (next) => {
        if (abort.signal.aborted) return;
        setAlbum(next);
        if (!next.artist) return;
        const others = await fetchJson<{ albums: Album[] }>(
          `/api/v1/library/albums?${new URLSearchParams({ artist: next.artist, sort: "year", limit: "24" })}`,
          abort.signal,
        );
        if (!abort.signal.aborted) setMore(others.albums.filter((item) => item.id !== next.id));
      })
      .catch((reason) => {
        if (!abort.signal.aborted) setError(reason.message || "Could not load this album");
      });
    return () => abort.abort();
  }, [albumId]);

  const songs = album?.songs ?? [];
  const playback = useCollectionPlayback(songs, connection);
  const patch = (id: string, change: Partial<LibraryTrack>) =>
    setAlbum((current) =>
      current
        ? {
            ...current,
            songs: current.songs.map((song) => (song.id === id ? { ...song, ...change } : song)),
          }
        : current,
    );
  if (error)
    return (
      <div className="p-[var(--gutter)]">
        <Notice tone="error">{error}</Notice>
      </div>
    );
  if (!album) return <LoadingState label="Loading album…" />;

  const art = cover(connection, album.cover_art, 640);
  const discs = [...new Set(songs.map((song) => song.disc_number ?? 1))];
  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <CollectionHero
        kind={kindOf(album.tracks)}
        title={album.name}
        backdrop={art}
        art={<Artwork src={art} sizes="240px" />}
        meta={[
          album.artist ? (
            <TransitionLink key="artist" href={artistHref(album.artist)}>
              {album.artist}
            </TransitionLink>
          ) : null,
          album.year,
          `${album.tracks} song${album.tracks === 1 ? "" : "s"}`,
          album.duration_seconds ? formatTotalDuration(album.duration_seconds) : null,
          album.genres.slice(0, 2).join(", ") || null,
        ]}
      />
      <CollectionActions
        playback={playback}
        onRadio={
          album.artist
            ? () => void startRadio(player, connection, { artist: album.artist! }, album.artist!)
            : undefined
        }
        radioLabel="Artist radio"
      />
      <div className="px-[var(--gutter)] pb-16">
        {discs.length > 1 ? (
          discs.map((disc) => (
            <Fragment key={disc}>
              <h2 className={styles.discTitle}>
                <Disc3 className="size-4" /> Disc {disc}
              </h2>
              <SongList
                tracks={songs.filter((song) => (song.disc_number ?? 1) === disc)}
                connection={connection}
                numbering="track"
                showCover={false}
                onPatch={patch}
              />
            </Fragment>
          ))
        ) : (
          <SongList
            tracks={songs}
            connection={connection}
            numbering="track"
            showCover={false}
            onPatch={patch}
          />
        )}
        {album.added_at && (
          <p className="mt-6 text-xs text-subtle-foreground">
            Added{" "}
            {new Date(album.added_at).toLocaleDateString(undefined, {
              year: "numeric",
              month: "long",
              day: "numeric",
            })}
            {album.play_count ? ` • ${album.play_count} plays` : ""}
          </p>
        )}
        {more.length > 0 && album.artist && (
          <Shelf
            title={`More by ${album.artist}`}
            href={artistHref(album.artist)}
            hrefLabel="Artist"
          >
            {more.map((item) => (
              <AlbumCard key={item.id} album={item} connection={connection} subtitle="year" />
            ))}
          </Shelf>
        )}
      </div>
    </div>
  );
}
