"""Response models of the album, artist, radio and mix endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime

from backend.api.responses import ResponseModel
from backend.api.v1.library.tracks import LibraryTrack
from core.library import browse


class Album(ResponseModel):
    """An album the user sees songs of: by Navidrome album id, or ``name:<name>`` without one."""

    id: str
    name: str
    artist: str | None = None
    year: int | None = None
    tracks: int
    duration_seconds: float | None = None
    cover_art: str | None = None
    added_at: datetime | None = None
    played_at: datetime | None = None
    play_count: int = 0


class AlbumPage(ResponseModel):
    albums: list[Album]
    total: int
    limit: int
    offset: int


class AlbumDetail(Album):
    """An album and its songs in running order (disc, then track)."""

    genres: list[str] = []
    songs: list[LibraryTrack]


class Artist(ResponseModel):
    """A credited artist of the user's songs."""

    name: str
    artist_id: str | None = None
    tracks: int
    albums: int
    cover_art: str | None = None
    added_at: datetime | None = None
    played_at: datetime | None = None
    play_count: int = 0


class ArtistPage(ResponseModel):
    artists: list[Artist]
    total: int
    limit: int
    offset: int


class Queue(ResponseModel):
    """Songs to play in this order."""

    tracks: list[LibraryTrack]


class Mix(ResponseModel):
    """A generated mix: favourite artist, discovery, forgotten favourites or fresh additions."""

    id: str
    kind: str
    title: str
    description: str
    seed: str | None = None
    """The artist of an artist mix."""
    tracks: list[LibraryTrack]


class Mixes(ResponseModel):
    mixes: list[Mix]


def hydrate(connection, user_id: uuid.UUID, ids: list[str]) -> list[dict]:
    """The user's songs of ``ids``, as the song page has them, in the order given."""
    if not ids:
        return []
    unique = list(dict.fromkeys(ids))
    rows, _ = browse.track_page(
        connection, user_id, limit=len(unique), offset=0, track_ids=[uuid.UUID(i) for i in unique]
    )
    by_id = {str(row["id"]): row for row in rows}
    return [by_id[i] for i in unique if i in by_id]
