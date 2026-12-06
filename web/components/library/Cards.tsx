"use client";

import { Pause, Play } from "lucide-react";
import type { ReactNode } from "react";
import { usePlayer } from "../player/PlayerProvider";
import TransitionLink from "../shell/TransitionLink";
import {
  albumHref,
  artistHref,
  artistImage,
  cover,
  mixHref,
  playAlbum,
  playArtist,
  toPlayerTracks,
  type Album,
  type Artist,
  type Mix,
} from "./catalog";
import { MixCover } from "./Collection";
import MediaCard from "./MediaCard";
import styles from "./library.module.css";

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

export function AlbumCard({
  album,
  connection,
  subtitle,
}: {
  album: Album;
  connection: string;
  subtitle?: "artist" | "year";
}) {
  const player = usePlayer();
  const playing = Boolean(player.playing && player.track && player.track.album === album.name);
  const line =
    subtitle === "year"
      ? [album.year, album.tracks > 1 ? "Album" : "Single"].filter(Boolean).join(" • ")
      : [album.artist, subtitle === "artist" ? undefined : album.year].filter(Boolean).join(" • ");
  return (
    <MediaCard
      href={albumHref(album.id)}
      title={album.name}
      subtitle={line || plural(album.tracks, "song")}
      src={cover(connection, album.cover_art, 400)}
      playing={playing}
      onPlay={() => (playing ? player.toggle() : void playAlbum(player, connection, album.id))}
    />
  );
}

export function ArtistCard({ artist, connection }: { artist: Artist; connection: string }) {
  const player = usePlayer();
  return (
    <MediaCard
      round
      href={artistHref(artist.name)}
      title={artist.name}
      subtitle="Artist"
      src={cover(connection, artistImage(artist), 400)}
      fallbackSrc={cover(connection, artist.cover_art, 400)}
      onPlay={() => void playArtist(player, connection, artist.name)}
      playLabel={`Play ${artist.name}`}
    />
  );
}

export function MixCard({ mix, connection }: { mix: Mix; connection: string }) {
  const player = usePlayer();
  const ids = new Set(mix.tracks.map((track) => track.id));
  const current = Boolean(player.track && ids.has(player.track.id));
  return (
    <MediaCard
      href={mixHref(mix.id)}
      title={mix.title}
      subtitle={mix.description}
      art={<MixCover mix={mix} connection={connection} />}
      playing={current && player.playing}
      onPlay={() =>
        current ? player.toggle() : player.playQueue(toPlayerTracks(mix.tracks, connection), 0)
      }
    />
  );
}

/** A compact tile for Home's quick picks. */
export function QuickTile({
  href,
  title,
  art,
  onPlay,
  playing = false,
}: {
  href: string;
  title: string;
  art: ReactNode;
  onPlay?: () => void;
  playing?: boolean;
}) {
  return (
    <article className={styles.quickTile}>
      {art}
      <TransitionLink href={href} className={styles.cardLink} aria-label={title} />
      <span className={styles.quickName}>{title}</span>
      {onPlay && (
        <button
          type="button"
          className={styles.cardPlay}
          data-active={playing || undefined}
          onClick={onPlay}
          aria-label={`${playing ? "Pause" : "Play"} ${title}`}
        >
          {playing ? (
            <Pause fill="currentColor" />
          ) : (
            <Play fill="currentColor" className="ml-0.5" />
          )}
        </button>
      )}
    </article>
  );
}
