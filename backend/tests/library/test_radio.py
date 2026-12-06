"""Mixes and radio queues, without embeddings: what listening alone decides."""

import contextlib
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest

from backend.library import radio

TODAY = date(2026, 12, 6)
NOW = datetime(2026, 12, 6, tzinfo=UTC)


def song(artists, plays=0, played_days=None, added_days=400):
    return {
        "id": uuid.uuid4(),
        "artist": " • ".join(artists),
        "artist_names": artists,
        "album_id": None,
        "play_count": plays,
        "played_at": NOW - timedelta(days=played_days) if played_days is not None else None,
        "date_added": NOW - timedelta(days=added_days),
    }


class NoCorpus:
    corpus = None

    def __init__(self, user):
        pass

    def index(self, track_id):
        return None


@pytest.fixture
def listening(monkeypatch):
    songs = []
    monkeypatch.setattr(radio, "connect", contextlib.nullcontext)
    monkeypatch.setattr(radio.catalog, "listening", lambda db, user_id: songs)
    monkeypatch.setattr(radio, "Ranker", NoCorpus)
    return songs


USER = {"id": uuid.UUID(int=1), "navidrome_connection_id": None}


def test_mixes_follow_favourite_artists_and_skip_collaborator_duplicates(listening):
    listening += [song(["Aria"], plays=9, played_days=40) for _ in range(8)]
    listening += [song(["Aria", "Bo"], plays=1, played_days=2) for _ in range(5)]
    listening += [song(["Cy"], plays=2, played_days=1) for _ in range(6)]
    listening += [song(["Dee"], added_days=3) for _ in range(9)]
    mixes = radio.mixes(USER, today=TODAY)
    kinds = [mix["kind"] for mix in mixes]
    titles = [mix["title"] for mix in mixes if mix["kind"] == "artist"]
    # Bo's songs are all Aria's too: one mix covers both.
    assert titles == ["Aria Mix", "Cy Mix"]
    aria = mixes[0]
    assert aria["description"].startswith("Aria, Bo")
    assert len(aria["track_ids"]) == 10  # a third of the mix length at most, without neighbours
    assert "discovery" not in kinds  # needs embeddings
    forgotten = next(mix for mix in mixes if mix["kind"] == "forgotten")
    assert len(forgotten["track_ids"]) == 8
    fresh = next(mix for mix in mixes if mix["kind"] == "fresh")
    assert len(fresh["track_ids"]) == 9
    assert radio.mixes(USER, today=TODAY) == mixes  # the same all day


def test_without_plays_mixes_start_from_the_biggest_catalogues(listening):
    listening += [song(["Aria"]) for _ in range(12)]
    listening += [song(["Cy"]) for _ in range(3)]
    assert [mix["title"] for mix in radio.mixes(USER, today=TODAY)] == ["Aria Mix"]


def test_interleave_spaces_the_artist_between_related_songs():
    assert radio._interleave(["a1", "a2"], ["r1", "r2", "r3", "r4", "r5"]) == [
        "a1",
        "r1",
        "r2",
        "a2",
        "r3",
        "r4",
        "r5",
    ]


def test_artist_radio_needs_the_artist(listening):
    listening.append(song(["Aria"]))
    with pytest.raises(radio.NotFoundError):
        radio.artist_radio(USER, "Nobody")
    assert len(radio.artist_radio(USER, "Aria")) == 1


def test_track_radio_needs_analysis(listening):
    with pytest.raises(radio.ConflictError):
        radio.track_radio(USER, uuid.uuid4())


@pytest.mark.parametrize("query", ["", "?artist=Aria&track_id=" + str(uuid.UUID(int=2))])
def test_radio_takes_one_seed(client, query):
    assert client.get(f"/api/v1/library/radio{query}").status_code == 422


SONG_ROW = {
    "id": uuid.UUID(int=7),
    "title": "First",
    "artist": "Aria • Bo",
    "album": "Night",
    "year": 2020,
    "duration_seconds": 180.0,
    "genres": ["pop"],
    "ingested_at": NOW,
    "lyrics_status": "available",
    "date_added": NOW,
    "embedding_runs": 1,
    "source_id": "song-1",
    "album_id": "al-night",
    "cover_art": "c1",
    "album_artist": "Aria",
    "artist_id": "a1",
    "artists": [{"id": "a1", "name": "Aria"}, {"id": "b1", "name": "Bo"}],
    "track_number": 1,
    "disc_number": 1,
    "play_count": 3,
    "played_at": NOW,
}


def test_mixes_and_radio_serve_full_song_rows(client, monkeypatch):
    import backend.api.v1.library.radio as endpoint

    monkeypatch.setattr(endpoint, "connect", contextlib.nullcontext)
    monkeypatch.setattr(endpoint, "hydrate", lambda db, user_id, ids: [SONG_ROW])
    monkeypatch.setattr(
        endpoint.radio,
        "mixes",
        lambda user: [
            {
                "id": "fresh",
                "kind": "fresh",
                "title": "Fresh Finds",
                "description": "New",
                "track_ids": [str(SONG_ROW["id"])],
            }
        ],
    )
    monkeypatch.setattr(endpoint.radio, "track_radio", lambda user, track_id, count: ["x"])
    body = client.get("/api/v1/library/mixes").json()
    assert body["mixes"][0]["tracks"][0]["artists"][1]["name"] == "Bo"
    body = client.get(f"/api/v1/library/radio?track_id={uuid.UUID(int=7)}").json()
    assert body["tracks"][0]["track_number"] == 1
