"""An artist's photo, biography, similar artists and popular songs, from Navidrome.

Navidrome fetches these once through its metadata agents and keeps them: biographies and charts
from Last.fm's public catalogue, images from its image agents, and similar artists from the
first agent that has some, which is the Echora plugin when it is installed (so they rank by
sound, as Echora's own do). Asking again is cheap. Echora keeps each answer briefly in memory and links what it can to the user's library: similar artists the user has
songs by, and popular songs the user has.
"""

from __future__ import annotations

import html
import logging
import re
import threading
import time
import uuid
from typing import Any

import httpx

from core.db.connection import connect
from core.errors import ConflictError, IntegrationError, NotFoundError
from core.integrations.navidrome import NavidromeClient
from core.library import catalog
from core.library.connections import load_connection

CACHE_SECONDS = 6 * 3600
MIN_BIOGRAPHY_WORDS = 8
_CACHE_LIMIT = 1024
_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_lock = threading.Lock()

logger = logging.getLogger(__name__)

_LINK = re.compile(r"<a\b[^>]*>.*?</a>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


def clean_biography(text: object) -> str | None:
    """Plain text of an agent's biography, without its "Read more on Last.fm" link.

    Last.fm wikis are user-edited and some are junk (": D"), so a text of fewer than
    ``MIN_BIOGRAPHY_WORDS`` words is no biography.
    """
    if not isinstance(text, str):
        return None
    plain = html.unescape(_TAG.sub("", _LINK.sub("", text)))
    plain = re.sub(r"[ \t]+", " ", plain)
    plain = re.sub(r"\s*\n\s*", "\n", plain).strip()
    return plain if len(re.findall(r"\w+", plain)) >= MIN_BIOGRAPHY_WORDS else None


def _fetch(credentials: tuple[str, str, str], artist_id: str, name: str) -> dict[str, Any]:
    with NavidromeClient(*credentials) as client:
        info = client.artist_info(artist_id, count=20)
        top = client.top_songs(name, count=10)
    return {
        "biography": clean_biography(info.get("biography")),
        "source_url": info.get("lastFmUrl") or None,
        "similar": [
            str(item.get("name")) for item in info.get("similarArtist") or [] if item.get("name")
        ],
        "top_song_ids": [str(song["id"]) for song in top if song.get("id")],
    }


def artist_info(user: dict[str, Any], name: str) -> dict[str, Any]:
    """The artist's photo, biography, similar artists and popular songs, as the user has them.

    ``similar`` holds the user's artists (as the artists page lists them) in Navidrome's order;
    ``popular`` the ids of the user's songs in chart order.
    """
    user_id = uuid.UUID(str(user["id"]))
    with connect() as connection:
        found, _ = catalog.artists(connection, user_id, names=[name], limit=1)
    if not found:
        raise NotFoundError("Artist not found")
    artist = found[0]
    artist_id = artist.get("artist_id")
    connection_id = user.get("navidrome_connection_id")
    if not artist_id or not connection_id:
        return {**_empty(artist), "image": None}
    key = (str(connection_id), str(artist_id))
    with _lock:
        cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        fetched = cached[1]
    else:
        credentials = load_connection(str(connection_id), user_id)
        if credentials is None:
            raise ConflictError("Connect Navidrome to see artist details")
        try:
            fetched = _fetch(credentials, str(artist_id), artist["name"])
        except (httpx.HTTPError, RuntimeError) as error:
            logger.warning("Navidrome artist info failed for %s: %s", artist["name"], error)
            raise IntegrationError("Navidrome could not describe this artist") from error
        with _lock:
            if len(_cache) >= _CACHE_LIMIT:
                _cache.pop(next(iter(_cache)))
            _cache[key] = (time.monotonic(), fetched)
    with connect() as connection:
        similar, _ = (
            catalog.artists(
                connection, user_id, names=fetched["similar"], limit=len(fetched["similar"]) or 1
            )
            if fetched["similar"]
            else ([], 0)
        )
        songs = catalog.songs_by_source(connection, user_id, fetched["top_song_ids"])
    order = {similar_name: index for index, similar_name in enumerate(fetched["similar"])}
    return {
        "name": artist["name"],
        "artist_id": artist_id,
        "image": f"ar-{artist_id}",
        "biography": fetched["biography"],
        "source_url": fetched["source_url"],
        "similar": sorted(
            (row for row in similar if row["name"] != artist["name"]),
            key=lambda row: order.get(row["name"], len(order)),
        ),
        "popular": [songs[i] for i in fetched["top_song_ids"] if i in songs],
    }


def _empty(artist: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": artist["name"],
        "artist_id": artist.get("artist_id"),
        "biography": None,
        "source_url": None,
        "similar": [],
        "popular": [],
    }
