"""``GET /library/artists``."""

from __future__ import annotations

from fastapi import Depends, Query

from backend.api.deps import SessionUser, current_user
from backend.api.endpoint import Endpoint
from backend.api.v1.library._catalog_models import ArtistPage
from core.db.connection import connect
from core.library import catalog


class Artists(Endpoint):
    """The user's artists (each credited artist): search, sorted, or by name (``name``)."""

    method = "GET"
    path = "/artists"
    response = ArtistPage

    def handle(
        self,
        q: str = "",
        sort: str = "name",
        name: list[str] | None = Query(default=None),
        limit: int = 50,
        offset: int = 0,
        user: SessionUser = Depends(current_user),
    ) -> dict:
        limit = min(max(limit, 1), 100)
        offset = max(offset, 0)
        with connect() as connection:
            artists, total = catalog.artists(
                connection,
                user["id"],
                q=q,
                sort=sort,
                limit=limit,
                offset=offset,
                names=name[:100] if name else None,
            )
        return {"artists": artists, "total": total, "limit": limit, "offset": offset}
