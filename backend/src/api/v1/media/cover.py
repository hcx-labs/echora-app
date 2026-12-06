"""``GET /media/connections/{connection_id}/cover/{cover_id}``."""

from __future__ import annotations

import asyncio
import weakref

import anyio
from fastapi import Depends, HTTPException, Response

from backend.api.deps import SessionUser, current_user
from backend.api.endpoint import Endpoint
from backend.media.cache import cache_key, media_cache
from backend.media.placeholder import is_placeholder
from backend.sync.connections import owned_connection
from core.integrations.navidrome import media_navidrome_client

_CACHE_CONTROL = {"Cache-Control": "private, max-age=3600"}
# Navidrome can take 10-30 s to make a thumbnail it has not made before, and a page of cards asks
# for dozens at once. Covers get their own few threads so they cannot hold the API's whole pool.
COVER_THREADS = 8
_cover_threads: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, anyio.CapacityLimiter] = (
    weakref.WeakKeyDictionary()
)


def cover_threads() -> anyio.CapacityLimiter:
    """The cover proxy's own thread limit, one per event loop (a limiter belongs to its loop)."""
    loop = asyncio.get_running_loop()
    limiter = _cover_threads.get(loop)
    if limiter is None:
        limiter = _cover_threads[loop] = anyio.CapacityLimiter(COVER_THREADS)
    return limiter


# Cached in place of an artist "photo" that is a placeholder, so it is judged once.
_PLACEHOLDER = "application/x-echora-placeholder"


class Cover(Endpoint):
    """Cover art of a song, album or artist, ``size`` pixels square (64 to 1600), cached.

    An artist (``ar-…``) whose photo is a "no image" placeholder answers 404, so the page can
    show the artist's album art instead.
    """

    method = "GET"
    path = "/connections/{connection_id}/cover/{cover_id:path}"

    async def handle(
        self,
        connection_id: str,
        cover_id: str,
        size: int = 160,
        user: SessionUser = Depends(current_user),
    ) -> Response:
        return await anyio.to_thread.run_sync(
            self.fetch, connection_id, cover_id, size, user, limiter=cover_threads()
        )

    @staticmethod
    def fetch(connection_id: str, cover_id: str, size: int, user: SessionUser) -> Response:
        """Serve the cover from the cache or Navidrome (blocking; run on a cover thread)."""
        credentials = owned_connection(connection_id, user["id"])
        bounded_size = min(max(size, 64), 1600)
        cache = media_cache()
        key = cache_key("cover", user["id"], connection_id, cover_id, bounded_size)
        cached = cache.get(key) if cache else None
        if cached and cached.content_type == _PLACEHOLDER:
            raise HTTPException(status_code=404, detail="No artist photo")
        if cached:
            return Response(
                content=cached.content, media_type=cached.content_type, headers=_CACHE_CONTROL
            )
        try:
            with media_navidrome_client(*credentials) as client:
                content, content_type = client.cover_art(cover_id, bounded_size)
        except Exception as error:
            raise HTTPException(status_code=404, detail="Artwork unavailable") from error
        if cover_id.startswith("ar-") and is_placeholder(content):
            if cache:
                cache.set(key, b"-", _PLACEHOLDER)
            raise HTTPException(status_code=404, detail="No artist photo")
        if cache:
            cache.set(key, content, content_type)
        return Response(content=content, media_type=content_type, headers=_CACHE_CONTROL)
