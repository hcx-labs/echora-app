"""``GET /library/albums`` and ``GET /library/albums/{album_id}``."""

from __future__ import annotations

from fastapi import Depends

from backend.api.deps import SessionUser, current_user
from backend.api.endpoint import Endpoint
from backend.api.v1.library._catalog_models import AlbumDetail, AlbumPage
from core.db.connection import connect
from core.errors import NotFoundError
from core.library import browse, catalog


class Albums(Endpoint):
    """The user's albums: search, one artist's, sorted (recent, name, artist, year, played...)."""

    method = "GET"
    path = "/albums"
    response = AlbumPage

    def handle(
        self,
        q: str = "",
        artist: str = "",
        sort: str = "recent",
        played_only: bool = False,
        min_tracks: int = 1,
        limit: int = 50,
        offset: int = 0,
        user: SessionUser = Depends(current_user),
    ) -> dict:
        limit = min(max(limit, 1), 100)
        offset = max(offset, 0)
        with connect() as connection:
            albums, total = catalog.albums(
                connection,
                user["id"],
                q=q,
                artist=artist,
                sort=sort,
                limit=limit,
                offset=offset,
                played_only=played_only,
                min_tracks=min(max(min_tracks, 1), 100),
            )
        return {"albums": albums, "total": total, "limit": limit, "offset": offset}


class AlbumEndpoint(Endpoint):
    """One album and its songs in running order."""

    method = "GET"
    path = "/albums/{album_id:path}"
    response = AlbumDetail

    def handle(self, album_id: str, user: SessionUser = Depends(current_user)) -> dict:
        with connect() as connection:
            album = catalog.album(connection, user["id"], album_id)
            if album is None:
                raise NotFoundError("Album not found in your library")
            if album_id.startswith("name:"):
                songs, _ = browse.track_page(
                    connection,
                    user["id"],
                    limit=500,
                    offset=0,
                    album=album["name"],
                    sort_by="album_order",
                )
            else:
                songs, _ = browse.track_page(
                    connection,
                    user["id"],
                    limit=500,
                    offset=0,
                    album_id=album_id,
                    sort_by="album_order",
                )
        return {**album, "songs": songs}
