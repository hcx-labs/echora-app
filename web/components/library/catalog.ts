"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { coverArtUrl } from "../media/coverArt";
import { mediaUrl } from "../media/mediaOrigin";
import type { PlayerTrack } from "../player/PlayerProvider";
import { getCachedUser } from "../session/sessionUser";

/** A song as ``/library/tracks`` (and albums, radio, mixes) return it. */
export type LibraryTrack = {
  id: string;
  title: string;
  artist?: string | null;
  album?: string | null;
  year?: number | null;
  duration_seconds: number;
  genres?: string[] | null;
  lyrics_status?: string | null;
  date_added?: string | null;
  source_id?: string | null;
  album_id?: string | null;
  cover_art?: string | null;
  album_artist?: string | null;
  artists?: { id?: string; name: string }[] | null;
  track_number?: number | null;
  disc_number?: number | null;
  play_count?: number | null;
  played_at?: string | null;
};

export type Album = {
  id: string;
  name: string;
  artist?: string | null;
  year?: number | null;
  tracks: number;
  duration_seconds?: number | null;
  cover_art?: string | null;
  added_at?: string | null;
  played_at?: string | null;
  play_count: number;
};

export type AlbumDetail = Album & { genres: string[]; songs: LibraryTrack[] };

export type Artist = {
  name: string;
  artist_id?: string | null;
  tracks: number;
  albums: number;
  cover_art?: string | null;
  play_count: number;
  played_at?: string | null;
};

/** What Navidrome's metadata agents say of an artist, linked to the user's library. */
export type ArtistInfo = {
  name: string;
  artist_id?: string | null;
  image?: string | null;
  biography?: string | null;
  source_url?: string | null;
  similar: Artist[];
  popular: LibraryTrack[];
};

/** The artist's photo from Navidrome, or the cover of their most played album without an id. */
export function artistImage(artist: Pick<Artist, "artist_id" | "cover_art">) {
  return artist.artist_id ? `ar-${artist.artist_id}` : artist.cover_art;
}

export type Mix = {
  id: string;
  kind: "artist" | "discovery" | "forgotten" | "fresh";
  title: string;
  description: string;
  seed?: string | null;
  tracks: LibraryTrack[];
};

export const albumHref = (id: string) => `/albums/${encodeURIComponent(id)}`;
export const artistHref = (name: string) => `/artists/${encodeURIComponent(name)}`;
export const mixHref = (id: string) => `/mixes/${encodeURIComponent(id)}`;

/** The credited artists of a song: Navidrome's list, else its artist tag. */
export function creditedArtists(track: Pick<LibraryTrack, "artist" | "artists">): string[] {
  const names = (track.artists || []).map((artist) => artist.name).filter(Boolean);
  return names.length ? names : track.artist ? [track.artist] : [];
}

/** The user's Navidrome connection id ("" until known or without one). */
export function useConnection(): string {
  const [connection, setConnection] = useState(
    () => getCachedUser()?.navidrome_connection_id || "",
  );
  useEffect(() => {
    if (connection) return;
    const abort = new AbortController();
    fetch("/api/v1/auth/me", { signal: abort.signal })
      .then((response) => (response.ok ? response.json() : null))
      .then((user) => {
        if (!abort.signal.aborted && user?.navidrome_connection_id)
          setConnection(user.navidrome_connection_id);
      })
      .catch(() => {});
    return () => abort.abort();
  }, [connection]);
  return connection;
}

export function cover(connection: string, coverArt?: string | null, size = 320) {
  return coverArt && connection ? coverArtUrl(connection, coverArt, size) : undefined;
}

export function toPlayerTrack(track: LibraryTrack, connection: string): PlayerTrack | null {
  if (!connection || !track.source_id) return null;
  return {
    id: track.id,
    title: track.title,
    artist: track.artist || undefined,
    album: track.album || undefined,
    durationSeconds: track.duration_seconds,
    streamUrl: mediaUrl(
      `/media/connections/${connection}/stream/${encodeURIComponent(track.source_id)}`,
    ),
    connectionId: connection,
    sourceId: track.source_id,
    coverUrl: cover(connection, track.cover_art, 512),
  };
}

export function toPlayerTracks(tracks: LibraryTrack[], connection: string): PlayerTrack[] {
  return tracks
    .map((track) => toPlayerTrack(track, connection))
    .filter((track): track is PlayerTrack => Boolean(track));
}

export async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.detail || `Request failed (${response.status})`);
  return body as T;
}

type QueuePlayer = {
  playQueue: (tracks: PlayerTrack[], startIndex?: number, options?: { shuffle?: boolean }) => void;
};

/** Fetch a radio queue (from a song or an artist) and play it. */
export async function startRadio(
  player: QueuePlayer,
  connection: string,
  seed: { trackId: string } | { artist: string },
  label: string,
) {
  const query = new URLSearchParams(
    "trackId" in seed ? { track_id: seed.trackId } : { artist: seed.artist },
  );
  const pending = toast.loading(`Tuning ${label} radio…`);
  try {
    const body = await fetchJson<{ tracks: LibraryTrack[] }>(`/api/v1/library/radio?${query}`);
    const queue = toPlayerTracks(body.tracks, connection);
    if (!queue.length) throw new Error("No playable songs for this radio yet");
    player.playQueue(queue, 0);
    toast.success(`${label} radio`, { id: pending, description: `${queue.length} songs queued` });
  } catch (reason) {
    toast.error("Could not start radio", {
      id: pending,
      description: reason instanceof Error ? reason.message : undefined,
    });
  }
}

export function formatTotalDuration(seconds: number): string {
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `${hours} hr ${minutes % 60} min`;
}

export function greeting(date = new Date()): string {
  const hour = date.getHours();
  return hour < 5
    ? "Up late"
    : hour < 12
      ? "Good morning"
      : hour < 18
        ? "Good afternoon"
        : "Good evening";
}

/** Play an artist's songs, most played first. */
export async function playArtist(
  player: QueuePlayer,
  connection: string,
  artist: string,
  options: { shuffle?: boolean } = {},
) {
  try {
    const query = new URLSearchParams({
      artist,
      limit: "100",
      sort_by: "play_count",
      sort_direction: "desc",
    });
    const body = await fetchJson<{ tracks: LibraryTrack[] }>(`/api/v1/library/tracks?${query}`);
    const queue = toPlayerTracks(body.tracks, connection);
    if (!queue.length) throw new Error("No playable songs by this artist");
    player.playQueue(queue, 0, options);
  } catch (reason) {
    toast.error(`Could not play ${artist}`, {
      description: reason instanceof Error ? reason.message : undefined,
    });
  }
}

/** Play an album from its first song. */
export async function playAlbum(
  player: QueuePlayer,
  connection: string,
  albumId: string,
  options: { shuffle?: boolean } = {},
) {
  try {
    const body = await fetchJson<AlbumDetail>(
      `/api/v1/library/albums/${encodeURIComponent(albumId)}`,
    );
    const queue = toPlayerTracks(body.songs, connection);
    if (!queue.length) throw new Error("No playable songs on this album");
    player.playQueue(queue, 0, options);
  } catch (reason) {
    toast.error("Could not play album", {
      description: reason instanceof Error ? reason.message : undefined,
    });
  }
}
