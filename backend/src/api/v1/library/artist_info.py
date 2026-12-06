"""``GET /library/artists/info``."""

from __future__ import annotations

from fastapi import Depends

from backend.api.deps import SessionUser, current_user
from backend.api.endpoint import Endpoint
from backend.api.responses import ResponseModel
from backend.api.v1.library._catalog_models import Artist, hydrate
from backend.api.v1.library.tracks import LibraryTrack
from backend.library.artist_info import artist_info
from core.db.connection import connect


class ArtistInfo(ResponseModel):
    """An artist as Navidrome's metadata agents describe them, linked to the user's library."""

    name: str
    artist_id: str | None = None
    image: str | None = None
    """Navidrome cover id of the artist's photo (``ar-<id>``)."""
    biography: str | None = None
    source_url: str | None = None
    """Where the biography comes from (Last.fm)."""
    similar: list[Artist]
    """Similar artists the user has songs by, most similar first."""
    popular: list[LibraryTrack]
    """The artist's most popular songs (by the agents' charts) that the user has."""


class ArtistInfoEndpoint(Endpoint):
    """An artist's photo, biography, similar artists and popular songs, from Navidrome."""

    method = "GET"
    path = "/artists/info"
    response = ArtistInfo

    def handle(self, artist: str, user: SessionUser = Depends(current_user)) -> dict:
        info = artist_info(user, artist)
        with connect() as connection:
            info["popular"] = hydrate(connection, user["id"], info["popular"])
        return info
