"use client";

import { Search } from "lucide-react";
import { useDeferredValue, useState, type ReactNode } from "react";
import { PageHeader } from "../layout/page-header";
import { Input } from "../ui/input";
import { Notice } from "../ui/notice";
import { AlbumCard, ArtistCard } from "./Cards";
import { useConnection, type Album, type Artist } from "./catalog";
import { CardSkeleton } from "./MediaCard";
import styles from "./library.module.css";
import Sentinel from "./Sentinel";
import { usePaged } from "./usePaged";

const ALBUM_SORTS = [
  ["recent", "Recently added"],
  ["played", "Recently played"],
  ["plays", "Most played"],
  ["name", "A–Z"],
  ["artist", "Artist"],
  ["year", "Release year"],
] as const;

const ARTIST_SORTS = [
  ["name", "A–Z"],
  ["plays", "Most played"],
  ["tracks", "Most songs"],
  ["played", "Recently played"],
  ["recent", "Recently added"],
] as const;

function Chips<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: readonly (readonly [T, string])[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div className={styles.chips} role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button
          key={key}
          type="button"
          className={styles.chip}
          aria-pressed={value === key}
          onClick={() => onChange(key)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

function SearchField({
  value,
  onChange,
  label,
}: {
  value: string;
  onChange: (value: string) => void;
  label: string;
}) {
  return (
    <label className="relative block w-full max-w-xs">
      <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-subtle-foreground" />
      <Input
        type="search"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={label}
        aria-label={label}
        className="rounded-full pl-9"
      />
    </label>
  );
}

function Page({
  title,
  description,
  toolbar,
  children,
}: {
  title: string;
  description: string;
  toolbar: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="h-full min-h-0 overflow-y-auto bg-workspace">
      <PageHeader title={title} description={description} />
      <div className="px-[var(--gutter)] pb-16">
        <div className={styles.toolbar}>{toolbar}</div>
        {children}
      </div>
    </div>
  );
}

function Grid<T>({
  paged,
  round = false,
  empty,
  render,
}: {
  paged: ReturnType<typeof usePaged<T>>;
  round?: boolean;
  empty: string;
  render: (item: T) => ReactNode;
}) {
  if (paged.error && !paged.items.length) return <Notice tone="error">{paged.error}</Notice>;
  if (!paged.loading && paged.total === 0) return <Notice>{empty}</Notice>;
  return (
    <>
      <div className={`${styles.grid} ${round ? styles.round : ""}`}>
        {paged.items.map(render)}
        {paged.loading &&
          Array.from({ length: paged.items.length ? 6 : 18 }, (_, index) => (
            <CardSkeleton key={`skeleton-${index}`} round={round} />
          ))}
      </div>
      <Sentinel onVisible={paged.loadMore} />
    </>
  );
}

export function AlbumsView() {
  const connection = useConnection();
  const [sort, setSort] = useState<(typeof ALBUM_SORTS)[number][0]>("recent");
  const [query, setQuery] = useState("");
  const [albumsOnly, setAlbumsOnly] = useState(false);
  const deferred = useDeferredValue(query.trim());
  const params = new URLSearchParams({ sort, q: deferred, min_tracks: albumsOnly ? "2" : "1" });
  const paged = usePaged<Album>(`/api/v1/library/albums?${params}`, "albums");
  return (
    <Page
      title="Albums"
      description={
        paged.total != null
          ? `${paged.total} release${paged.total === 1 ? "" : "s"} in your library.`
          : "Every release in your library."
      }
      toolbar={
        <>
          <SearchField value={query} onChange={setQuery} label="Search albums" />
          <Chips options={ALBUM_SORTS} value={sort} onChange={setSort} label="Sort albums" />
          <button
            type="button"
            className={styles.chip}
            aria-pressed={albumsOnly}
            onClick={() => setAlbumsOnly((value) => !value)}
          >
            Hide singles
          </button>
        </>
      }
    >
      <Grid
        paged={paged}
        empty={deferred ? `No albums match “${deferred}”.` : "No albums yet. Sync your library."}
        render={(album) => (
          <AlbumCard
            key={album.id}
            album={album}
            connection={connection}
            subtitle={sort === "year" ? "year" : undefined}
          />
        )}
      />
    </Page>
  );
}

export function ArtistsView() {
  const connection = useConnection();
  const [sort, setSort] = useState<(typeof ARTIST_SORTS)[number][0]>("name");
  const [query, setQuery] = useState("");
  const deferred = useDeferredValue(query.trim());
  const params = new URLSearchParams({ sort, q: deferred });
  const paged = usePaged<Artist>(`/api/v1/library/artists?${params}`, "artists");
  return (
    <Page
      title="Artists"
      description={
        paged.total != null
          ? `${paged.total} artist${paged.total === 1 ? "" : "s"}, features included.`
          : "Everyone credited in your library."
      }
      toolbar={
        <>
          <SearchField value={query} onChange={setQuery} label="Search artists" />
          <Chips options={ARTIST_SORTS} value={sort} onChange={setSort} label="Sort artists" />
        </>
      }
    >
      <Grid
        paged={paged}
        round
        empty={deferred ? `No artists match “${deferred}”.` : "No artists yet. Sync your library."}
        render={(artist) => (
          <ArtistCard key={artist.name} artist={artist} connection={connection} />
        )}
      />
    </Page>
  );
}
