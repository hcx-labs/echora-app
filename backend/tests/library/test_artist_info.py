"""Artist details from Navidrome, linked to the user's library."""

import contextlib
import uuid

import httpx
import pytest

from backend.library import artist_info as info
from core.errors import IntegrationError, NotFoundError

USER = {"id": str(uuid.uuid4()), "navidrome_connection_id": str(uuid.uuid4())}
SONG = str(uuid.uuid4())


def test_biography_loses_html_and_the_read_more_link():
    raw = (
        "Porter Robinson is an American DJ &amp; producer.\n\n  He started at 12. "
        '<a target="_blank" href="https://www.last.fm/music/Porter+Robinson">Read more on Last.fm</a>'
    )
    assert info.clean_biography(raw) == (
        "Porter Robinson is an American DJ & producer.\nHe started at 12."
    )
    assert info.clean_biography(" <a href='x'>Read more</a> ") is None
    assert info.clean_biography(None) is None
    assert info.clean_biography(": D ") is None


@pytest.fixture
def library(monkeypatch):
    info._cache.clear()
    artists = {
        "Porter Robinson": {"name": "Porter Robinson", "artist_id": "ar1", "tracks": 3},
        "Madeon": {"name": "Madeon", "artist_id": "ar2", "tracks": 2},
        "Zedd": {"name": "Zedd", "artist_id": "ar3", "tracks": 1},
    }

    def catalog_artists(connection, user_id, *, names, limit):
        return [artists[name] for name in names if name in artists], 0

    monkeypatch.setattr(info, "connect", contextlib.nullcontext)
    monkeypatch.setattr(info.catalog, "artists", catalog_artists)
    monkeypatch.setattr(
        info.catalog, "songs_by_source", lambda connection, user_id, ids: {"nd-2": SONG}
    )
    monkeypatch.setattr(info, "load_connection", lambda connection_id, user_id: ("u", "n", "p"))
    calls = []

    def fetch(credentials, artist_id, name):
        calls.append(artist_id)
        return {
            "biography": "Bio.",
            "source_url": "https://www.last.fm/music/Porter+Robinson",
            "similar": ["Zedd", "Not In Library", "Madeon"],
            "top_song_ids": ["nd-1", "nd-2"],
        }

    monkeypatch.setattr(info, "_fetch", fetch)
    return calls


def test_details_keep_only_what_the_user_has_in_navidromes_order(library):
    details = info.artist_info(USER, "Porter Robinson")
    assert details["image"] == "ar-ar1"
    assert details["biography"] == "Bio."
    assert [artist["name"] for artist in details["similar"]] == ["Zedd", "Madeon"]
    assert details["popular"] == [SONG]


def test_details_are_fetched_once_per_artist(library):
    info.artist_info(USER, "Porter Robinson")
    info.artist_info(USER, "Porter Robinson")
    assert library == ["ar1"]


def test_unknown_artist_is_not_found(library):
    with pytest.raises(NotFoundError):
        info.artist_info(USER, "Nobody")


def test_without_navidrome_there_are_no_details(library):
    details = info.artist_info({**USER, "navidrome_connection_id": None}, "Madeon")
    assert details["image"] is None and details["similar"] == [] and library == []


def test_navidrome_failure_is_an_integration_error(library, monkeypatch):
    def fail(credentials, artist_id, name):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(info, "_fetch", fail)
    with pytest.raises(IntegrationError):
        info.artist_info(USER, "Madeon")


def test_endpoint_serves_full_song_rows(client, monkeypatch):
    import backend.api.v1.library.artist_info as endpoint

    monkeypatch.setattr(
        endpoint,
        "artist_info",
        lambda user, name: {
            "name": name,
            "artist_id": "ar1",
            "image": "ar-ar1",
            "biography": "Bio.",
            "source_url": None,
            "similar": [{"name": "Madeon", "artist_id": "ar2", "tracks": 2, "albums": 1}],
            "popular": [SONG],
        },
    )
    monkeypatch.setattr(endpoint, "connect", contextlib.nullcontext)
    monkeypatch.setattr(
        endpoint,
        "hydrate",
        lambda connection, user_id, ids: [
            {"id": i, "title": "T", "embedding_runs": 1} for i in ids
        ],
    )
    body = client.get("/api/v1/library/artists/info?artist=Porter%20Robinson").json()
    assert body["image"] == "ar-ar1"
    assert body["similar"][0]["name"] == "Madeon"
    assert body["popular"][0]["id"] == SONG
