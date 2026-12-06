"use client";

import { Compass, History, Pause, Play, Radio, Shuffle, Sparkles, UserRound } from "lucide-react";
import type { CSSProperties, ReactNode } from "react";
import { cn } from "@/lib/utils";
import TrackMenu from "../browse/TrackMenu";
import { usePlayer, type PlayerTrack } from "../player/PlayerProvider";
import Artwork from "../ui/Artwork";
import { Button } from "../ui/button";
import TrackRow from "../ui/TrackRow";
import {
  cover,
  creditedArtists,
  toPlayerTrack,
  toPlayerTracks,
  type LibraryTrack,
  type Mix,
} from "./catalog";
import styles from "./library.module.css";

// Each mix kind keeps one hue, so a mix is recognisable before its title is read.
const MIX_HUES: Record<Mix["kind"], string> = {
  artist: "rgb(94 160 255 / 0.85)",
  discovery: "rgb(186 116 255 / 0.85)",
  forgotten: "rgb(255 168 88 / 0.85)",
  fresh: "rgb(84 214 160 / 0.85)",
};
const MIX_ICONS = { artist: UserRound, discovery: Compass, forgotten: History, fresh: Sparkles };
const MIX_KINDS: Record<Mix["kind"], string> = {
  artist: "Artist mix",
  discovery: "Discovery",
  forgotten: "Rewind",
  fresh: "New in library",
};

/** Four covers of the mix under its colour, the title set on top. */
export function MixCover({
  mix,
  connection,
  size = 240,
  label = true,
  badge = true,
}: {
  mix: Mix;
  connection: string;
  size?: number;
  label?: boolean;
  badge?: boolean;
}) {
  const covers = [
    ...new Set(mix.tracks.map((track) => track.cover_art).filter((art): art is string => !!art)),
  ].slice(0, 4);
  const Icon = MIX_ICONS[mix.kind] ?? Sparkles;
  return (
    <div
      className={cn(styles.mixCover, covers.length < 4 && styles.single)}
      style={{ "--mix-hue": MIX_HUES[mix.kind] } as CSSProperties}
    >
      {(covers.length >= 4 ? covers : covers.slice(0, 1)).map((art) => (
        <Artwork
          key={art}
          src={cover(connection, art, size / 2)}
          sizes={`${size / 2}px`}
          className={styles.mixTile}
        />
      ))}
      {badge && (
        <span className={styles.mixBadge} aria-hidden="true">
          <Icon />
        </span>
      )}
      {label && (
        <span className={styles.mixLabel}>
          <small>{MIX_KINDS[mix.kind]}</small>
          {mix.kind === "artist" && mix.seed ? mix.seed : mix.title}
        </span>
      )}
    </div>
  );
}

export const mixKindLabel = (kind: Mix["kind"]) => MIX_KINDS[kind];

/** Whether the playing song belongs to these songs, and a play/pause for them. */
export function useCollectionPlayback(tracks: LibraryTrack[], connection: string) {
  const player = usePlayer();
  const ids = new Set(tracks.map((track) => track.id));
  const current = Boolean(player.track && ids.has(player.track.id));
  const queue = () => toPlayerTracks(tracks, connection);
  return {
    current,
    playing: current && player.playing,
    playable: Boolean(connection) && tracks.some((track) => track.source_id),
    /** Pause or resume when these songs are playing, else play them from the top. */
    toggle() {
      if (current) player.toggle();
      else player.playQueue(queue(), 0);
    },
    shuffle() {
      player.playQueue(queue(), 0, { shuffle: true });
    },
    playFrom(index: number) {
      const target = tracks[index];
      if (player.track?.id === target?.id) {
        player.toggle();
        return;
      }
      const list = queue();
      const start = list.findIndex((track) => track.id === target?.id);
      if (start >= 0) player.playQueue(list, start);
    },
  };
}

/** A big blurred-art header for an album, artist, mix or curation. */
export function CollectionHero({
  kind,
  title,
  art,
  backdrop,
  round = false,
  meta,
  description,
  aside,
}: {
  kind: string;
  title: string;
  art: ReactNode;
  backdrop?: string;
  round?: boolean;
  meta?: ReactNode[];
  description?: ReactNode;
  /** Shown opposite the title on wide screens and under it on narrow ones (a biography). */
  aside?: ReactNode;
}) {
  return (
    <header className={cn(styles.hero, round && styles.round)}>
      {backdrop && (
        <div
          className={styles.heroBackdrop}
          style={{ backgroundImage: `url("${backdrop}")` }}
          aria-hidden="true"
        />
      )}
      <div className={styles.heroArt}>{art}</div>
      <div className={styles.heroText}>
        <span className={styles.heroKind}>{kind}</span>
        <h1 className={styles.heroTitle} title={title}>
          {title}
        </h1>
        {description && <p className={styles.heroDescription}>{description}</p>}
        {meta && meta.filter(Boolean).length > 0 && (
          <div className={styles.heroMeta}>
            {meta.filter(Boolean).map((item, index) => (
              <span key={index}>{item}</span>
            ))}
          </div>
        )}
      </div>
      {aside && <div className={styles.heroAside}>{aside}</div>}
    </header>
  );
}

/** Play, shuffle, radio and any extra actions under a hero. */
export function CollectionActions({
  playback,
  onRadio,
  radioLabel = "Radio",
  children,
}: {
  playback: ReturnType<typeof useCollectionPlayback>;
  onRadio?: () => void;
  radioLabel?: string;
  children?: ReactNode;
}) {
  return (
    <div className={styles.actions}>
      <button
        type="button"
        className={styles.bigPlay}
        onClick={playback.toggle}
        disabled={!playback.playable}
        aria-label={playback.playing ? "Pause" : "Play"}
      >
        {playback.playing ? (
          <Pause fill="currentColor" />
        ) : (
          <Play fill="currentColor" className="ml-0.5" />
        )}
      </button>
      <Button
        variant="ghost"
        size="icon-lg"
        onClick={playback.shuffle}
        disabled={!playback.playable}
        aria-label="Shuffle play"
        title="Shuffle play"
      >
        <Shuffle />
      </Button>
      {onRadio && (
        <Button variant="outline" onClick={onRadio} className="rounded-full">
          <Radio />
          {radioLabel}
        </Button>
      )}
      {children}
    </div>
  );
}

/** Songs as rows: numbered, playable from any row, each with its menu. */
export function SongList({
  tracks,
  connection,
  numbering = "index",
  showCover = true,
  onPatch,
}: {
  tracks: LibraryTrack[];
  connection: string;
  numbering?: "index" | "track";
  showCover?: boolean;
  onPatch?: (id: string, patch: Partial<LibraryTrack>) => void;
}) {
  const player = usePlayer();
  const playback = useCollectionPlayback(tracks, connection);
  return (
    <div>
      {tracks.map((track, index) => {
        const playable: PlayerTrack | null = toPlayerTrack(track, connection);
        const active = player.track?.id === track.id;
        return (
          <TrackRow
            key={track.id}
            title={track.title}
            artist={creditedArtists(track).join(", ") || undefined}
            album={track.album || undefined}
            coverUrl={showCover ? cover(connection, track.cover_art, 96) : undefined}
            duration={track.duration_seconds}
            index={numbering === "track" ? (track.track_number ?? index + 1) - 1 : index}
            inAlbum={!showCover}
            active={active}
            playing={active && player.playing}
            disabled={!playable}
            onPlay={() => playback.playFrom(index)}
            actions={
              <TrackMenu
                track={{
                  ...track,
                  artist: track.artist || undefined,
                  lyrics_status: track.lyrics_status || undefined,
                  source_id: track.source_id || undefined,
                  connectionId: connection,
                  streamUrl: playable?.streamUrl,
                  coverUrl: playable?.coverUrl,
                }}
                onSaved={(patch) => onPatch?.(track.id, patch)}
              />
            }
          />
        );
      })}
    </div>
  );
}
