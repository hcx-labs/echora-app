"""PostgreSQL coverage of albums, artists and the song page's album and artist reading."""

from uuid import uuid4

from psycopg.types.json import Jsonb

from core.library import browse, catalog


def setup(db):
    db.execute("""CREATE TABLE tracks(id uuid PRIMARY KEY, title text NOT NULL, artist text,
            album text, year int, duration_seconds float NOT NULL, genres text[] DEFAULT '{}',
            ingested_at timestamptz DEFAULT now());
        CREATE TABLE track_sources(id serial PRIMARY KEY, library_id uuid, track_id uuid,
            source_type text, external_id text, source_data jsonb);
        CREATE TABLE user_track_links(user_id uuid, library_id uuid, track_id uuid,
            external_id text);
        CREATE TABLE lyrics(track_id uuid, availability_status text);
        CREATE TABLE current_embeddings(track_id uuid, run_id uuid, embedding_type text);""")


def add(db, user, library, title, artist, album, data, *, visible=True, genres=()):
    track = uuid4()
    db.execute(
        "INSERT INTO tracks(id,title,artist,album,year,duration_seconds,genres)"
        " VALUES (%s,%s,%s,%s,2020,180,%s)",
        (track, title, artist, album, list(genres)),
    )
    external = f"song-{track.hex[:8]}"
    db.execute(
        "INSERT INTO track_sources(library_id,track_id,source_type,external_id,source_data)"
        " VALUES (%s,%s,'subsonic',%s,%s)",
        (library, track, external, Jsonb(data)),
    )
    if visible:
        db.execute(
            "INSERT INTO user_track_links VALUES (%s,%s,%s,%s)", (user, library, track, external)
        )
    return track


def library(db):
    user, other, source = uuid4(), uuid4(), uuid4()
    duet = [{"id": "a1", "name": "Aria"}, {"id": "b1", "name": "Bo"}]
    songs = {
        "second": add(
            db,
            user,
            source,
            "Second",
            "Aria",
            "Night",
            {
                "albumId": "al-night",
                "track": 2,
                "discNumber": 1,
                "coverArt": "c2",
                "artists": [duet[0]],
                "playCount": 3,
                "created": "2026-01-02T00:00:00Z",
                "played": "2026-02-01T00:00:00Z",
                "displayAlbumArtist": "Aria",
            },
            genres=["pop"],
        ),
        "first": add(
            db,
            user,
            source,
            "First",
            "Aria • Bo",
            "Night",
            {
                "albumId": "al-night",
                "track": 1,
                "discNumber": 1,
                "coverArt": "c1",
                "artists": duet,
                "playCount": 1,
                "created": "2026-01-01T00:00:00Z",
                "displayAlbumArtist": "Aria",
            },
            genres=["synth"],
        ),
        "bonus": add(
            db,
            user,
            source,
            "Bonus",
            "Aria",
            "Night",
            {
                "albumId": "al-night",
                "track": 1,
                "discNumber": 2,
                "artists": [duet[0]],
                "created": "2026-01-01T00:00:00Z",
            },
        ),
        "loose": add(
            db, user, source, "Loose", "Cy", "Untagged", {"created": "2026-03-01T00:00:00Z"}
        ),
        "hidden": add(
            db,
            other,
            source,
            "Hidden",
            "Aria",
            "Night",
            {"albumId": "al-night", "track": 3},
        ),
    }
    return user, songs


def test_albums_group_songs_and_keep_running_order(database):
    with database() as db:
        setup(db)
        user, songs = library(db)
        albums, total = catalog.albums(db, user, sort="name")
        assert total == 2
        night = next(album for album in albums if album["id"] == "al-night")
        assert night["name"] == "Night"
        assert night["artist"] == "Aria"
        assert night["tracks"] == 3
        assert night["cover_art"] == "c1"
        assert night["play_count"] == 4
        loose = next(album for album in albums if album["id"] == "name:untagged")
        assert loose["tracks"] == 1

        assert catalog.albums(db, user, min_tracks=2)[1] == 1
        assert [album["id"] for album in catalog.albums(db, user, played_only=True)[0]] == [
            "al-night"
        ]
        assert catalog.albums(db, user, artist="Bo")[1] == 1
        detail = catalog.album(db, user, "al-night")
        assert detail["genres"] == ["pop", "synth"]
        assert catalog.album(db, user, "name:untagged")["name"] == "Untagged"
        assert catalog.album(db, user, "al-missing") is None

        rows, count = browse.track_page(
            db, user, limit=10, offset=0, album_id="al-night", sort_by="album_order"
        )
        assert count == 3
        assert [row["title"] for row in rows] == ["First", "Second", "Bonus"]
        assert rows[0]["artists"] == [{"id": "a1", "name": "Aria"}, {"id": "b1", "name": "Bo"}]
        assert (rows[1]["track_number"], rows[1]["play_count"]) == (2, 3)


def test_artists_are_every_credited_artist(database):
    with database() as db:
        setup(db)
        user, songs = library(db)
        artists, total = catalog.artists(db, user, sort="tracks")
        assert total == 3
        assert [(a["name"], a["tracks"], a["albums"]) for a in artists] == [
            ("Aria", 3, 1),
            ("Bo", 1, 1),
            ("Cy", 1, 1),
        ]
        assert catalog.artists(db, user, sort="plays")[0][0]["play_count"] == 4
        assert catalog.artists(db, user, names=["Bo"])[1] == 1

        rows, count = browse.track_page(db, user, limit=10, offset=0, artist="Bo")
        assert count == 1
        assert rows[0]["title"] == "First"
        rows, _ = browse.track_page(
            db, user, limit=10, offset=0, sort_by="play_count", sort_direction="desc"
        )
        assert rows[0]["title"] == "Second"
        rows, _ = browse.track_page(
            db, user, limit=10, offset=0, track_ids=[songs["loose"], songs["hidden"]]
        )
        assert [row["title"] for row in rows] == ["Loose"]


def test_navidrome_song_ids_map_to_the_users_songs_only(database):
    with database() as db:
        setup(db)
        user, songs = library(db)
        external = {
            name: db.execute(
                "SELECT external_id FROM track_sources WHERE track_id=%s", (track,)
            ).fetchone()["external_id"]
            for name, track in songs.items()
        }
        found = catalog.songs_by_source(
            db, user, [external["first"], external["hidden"], "song-missing"]
        )
        assert found == {external["first"]: str(songs["first"])}
        assert catalog.songs_by_source(db, user, []) == {}
