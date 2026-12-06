"""The user's library as albums and artists, read from their Navidrome copies of each song.

Navidrome's song data (``track_sources.source_data``) names the album (``albumId``), its artist,
disc and track numbers, when the song was added and how often and when it was last played. An
album here is a Navidrome album the user sees at least one song of; songs without an ``albumId``
group by their album name. An artist is each artist Navidrome credits on a song ("A • B" is A and
B), or the song's artist tag when it credits none.
"""

from __future__ import annotations

import uuid
from typing import Any

from psycopg import Connection

from core.db.connection import fetch_all, fetch_one
from core.errors import InvalidQueryError
from core.library.browse import SOURCE_COLUMNS

# One row per visible song: its first Navidrome copy the user is linked through.
_VISIBLE = f"""visible AS MATERIALIZED (
    SELECT DISTINCT ON (t.id) t.id, t.title, t.artist, t.album, t.year, t.duration_seconds,
           t.genres, {SOURCE_COLUMNS},
           -- Every credited artist ("A • B" is A and B); the tag when Navidrome names none.
           coalesce((SELECT array_agg(credit->>'name' ORDER BY position)
                     FROM jsonb_array_elements(CASE WHEN jsonb_typeof(ts.source_data->'artists')
                          = 'array' THEN ts.source_data->'artists' ELSE '[]' END)
                          WITH ORDINALITY AS credits(credit, position)
                     WHERE nullif(credit->>'name', '') IS NOT NULL),
                    ARRAY[t.artist]) AS artist_names,
           coalesce((SELECT array_agg(credit->>'id' ORDER BY position)
                     FROM jsonb_array_elements(CASE WHEN jsonb_typeof(ts.source_data->'artists')
                          = 'array' THEN ts.source_data->'artists' ELSE '[]' END)
                          WITH ORDINALITY AS credits(credit, position)
                     WHERE nullif(credit->>'name', '') IS NOT NULL),
                    ARRAY[nullif(ts.source_data->>'artistId', '')]) AS artist_ids
    FROM user_track_links utl
    JOIN track_sources ts ON ts.library_id=utl.library_id AND ts.track_id=utl.track_id
     AND ts.external_id=utl.external_id AND ts.source_type='subsonic'
    JOIN tracks t ON t.id=utl.track_id
    WHERE utl.user_id=%s
    ORDER BY t.id, ts.id
)"""

_RUNNING_ORDER = "v.disc_number NULLS LAST, v.track_number NULLS LAST, lower(v.title)"

# Each album: its songs grouped by Navidrome album id (or name), with what a card shows.
_ALBUMS = f"""SELECT coalesce(v.album_id, 'name:' || lower(v.album)) AS id,
       (array_agg(v.album ORDER BY {_RUNNING_ORDER}))[1] AS name,
       coalesce(mode() WITHIN GROUP (ORDER BY v.album_artist),
                mode() WITHIN GROUP (ORDER BY v.artist)) AS artist,
       max(v.year) AS year,
       count(*) AS tracks,
       sum(v.duration_seconds) AS duration_seconds,
       (array_agg(v.cover_art ORDER BY {_RUNNING_ORDER})
           FILTER (WHERE v.cover_art IS NOT NULL))[1] AS cover_art,
       max(v.date_added) AS added_at,
       max(v.played_at) AS played_at,
       sum(v.play_count)::int AS play_count
    FROM visible v
    WHERE v.album IS NOT NULL {{where}}
    GROUP BY 1"""

ALBUM_SORTS = {
    "recent": "added_at DESC NULLS LAST",
    "name": "lower(name)",
    "artist": "lower(artist) NULLS LAST, year DESC NULLS LAST",
    "year": "year DESC NULLS LAST",
    "played": "played_at DESC NULLS LAST",
    "plays": "play_count DESC",
}

ARTIST_SORTS = {
    "name": "lower(name)",
    "tracks": "tracks DESC",
    "recent": "added_at DESC NULLS LAST",
    "played": "played_at DESC NULLS LAST",
    "plays": "play_count DESC",
}


def albums(
    db: Connection,
    user_id: uuid.UUID,
    *,
    q: str = "",
    artist: str = "",
    sort: str = "recent",
    limit: int = 50,
    offset: int = 0,
    played_only: bool = False,
    min_tracks: int = 1,
) -> tuple[list[dict[str, Any]], int]:
    """A page of the user's albums and how many match.

    ``artist`` keeps albums with a song by that artist or credited to them as album artist;
    ``played_only`` keeps albums played at least once; ``min_tracks`` hides singles.
    """
    ordering = ALBUM_SORTS.get(sort)
    if ordering is None:
        raise InvalidQueryError("Unknown album sort order")
    clauses, parameters = [], []
    if q.strip():
        clauses.append("AND (v.album ILIKE %s OR v.album_artist ILIKE %s OR v.artist ILIKE %s)")
        parameters.extend([f"%{q.strip()}%"] * 3)
    if artist:
        clauses.append("AND (%s = ANY(v.artist_names) OR v.album_artist = %s)")
        parameters.extend([artist, artist])
    filters = ["tracks >= %s"]
    if played_only:
        filters.append("played_at IS NOT NULL")
    query = f"""WITH {_VISIBLE}
        SELECT * FROM ({_ALBUMS.format(where=" ".join(clauses))}) album
        WHERE {" AND ".join(filters)}"""
    arguments = [user_id, *parameters, max(min_tracks, 1)]
    rows = fetch_all(
        db,
        f"{query} ORDER BY {ordering}, lower(name), id LIMIT %s OFFSET %s",
        [*arguments, limit, offset],
    )
    total = fetch_one(db, f"SELECT count(*) AS total FROM ({query}) page", arguments)
    return rows, total["total"] if total else 0


def album(db: Connection, user_id: uuid.UUID, album_id: str) -> dict[str, Any] | None:
    """One album of the user's (by Navidrome id or ``name:<lower name>``), or ``None``."""
    if album_id.startswith("name:"):
        where, value = "AND v.album_id IS NULL AND lower(v.album) = %s", album_id[5:]
    else:
        where, value = "AND v.album_id = %s", album_id
    row = fetch_one(
        db,
        f"WITH {_VISIBLE} {_ALBUMS.format(where=where)}",
        [user_id, value],
    )
    if row is None:
        return None
    genres = fetch_one(
        db,
        f"""WITH {_VISIBLE} SELECT coalesce(array_agg(DISTINCT g ORDER BY g), '{{}}') AS genres
            FROM visible v CROSS JOIN LATERAL unnest(v.genres) g
            WHERE v.album IS NOT NULL AND g <> '' {where}""",
        [user_id, value],
    )
    return {**row, "genres": genres["genres"] if genres else []}


def artists(
    db: Connection,
    user_id: uuid.UUID,
    *,
    q: str = "",
    sort: str = "name",
    limit: int = 50,
    offset: int = 0,
    names: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """A page of the user's artists (every credited artist) and how many match.

    Each has its song and album counts, plays, and the cover of its most played album as art.
    """
    ordering = ARTIST_SORTS.get(sort)
    if ordering is None:
        raise InvalidQueryError("Unknown artist sort order")
    clauses, parameters = ["credit.name IS NOT NULL", "credit.name <> ''"], []
    if q.strip():
        clauses.append("credit.name ILIKE %s")
        parameters.append(f"%{q.strip()}%")
    if names is not None:
        clauses.append("credit.name = ANY(%s)")
        parameters.append(names)
    query = f"""WITH {_VISIBLE}
        SELECT credit.name,
               (mode() WITHIN GROUP (ORDER BY credit.id)) AS artist_id,
               count(*) AS tracks,
               count(DISTINCT coalesce(v.album_id, lower(v.album))) AS albums,
               (array_agg(v.cover_art ORDER BY v.play_count DESC, v.date_added DESC NULLS LAST)
                   FILTER (WHERE v.cover_art IS NOT NULL))[1] AS cover_art,
               max(v.date_added) AS added_at,
               max(v.played_at) AS played_at,
               sum(v.play_count)::int AS play_count
        FROM visible v CROSS JOIN LATERAL unnest(v.artist_names, v.artist_ids) AS credit(name, id)
        WHERE {" AND ".join(clauses)}
        GROUP BY credit.name"""
    rows = fetch_all(
        db,
        f"SELECT * FROM ({query}) artist ORDER BY {ordering}, lower(name) LIMIT %s OFFSET %s",
        [user_id, *parameters, limit, offset],
    )
    total = fetch_one(db, f"SELECT count(*) AS total FROM ({query}) page", [user_id, *parameters])
    return rows, total["total"] if total else 0


def songs_by_source(db: Connection, user_id: uuid.UUID, external_ids: list[str]) -> dict[str, str]:
    """The user's song id for each Navidrome song id they see (others are left out)."""
    if not external_ids:
        return {}
    rows = fetch_all(
        db,
        f"""WITH {_VISIBLE}
            SELECT v.external_id, v.id FROM visible v WHERE v.external_id = ANY(%s)""",
        (user_id, list(external_ids)),
    )
    return {row["external_id"]: str(row["id"]) for row in rows}


def listening(db: Connection, user_id: uuid.UUID) -> list[dict[str, Any]]:
    """Every visible song with what mixes rank by: plays, last play, artist and when added."""
    return fetch_all(
        db,
        f"""WITH {_VISIBLE}
            SELECT v.id, v.artist, v.artist_names, v.album_id, v.play_count, v.played_at,
                   v.date_added
            FROM visible v""",
        (user_id,),
    )
