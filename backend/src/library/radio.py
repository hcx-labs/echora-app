"""Radio and mixes for the web app: queues of the user's songs ranked by what Echora heard.

Ranking reuses the plugin's corpus (``backend.search.plugin``): every song the user sees in their
Navidrome library with its MuQ, MERT and lyrics vectors, kept warm per user and library, and the
user's ranking profile (the plugin settings' music/lyrics weights and songs per artist).

- A track radio starts with its seed and follows the nearest songs.
- An artist radio interleaves the artist's songs with the songs nearest to them.
- Mixes are built daily from listening: one per favourite artist, a discovery mix of unplayed songs
  near the most played ones, forgotten favourites and fresh additions. The day seeds every random
  choice, so a mix stays the same all day and changes the next.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

import backend.search.plugin as ranking
from backend.settings.plugin_integration import RankingProfile, profile_from
from core.db.connection import connect
from core.errors import ConflictError, NotFoundError
from core.library import catalog
from core.plugin import store as plugin_store

RADIO_LENGTH = 50
MIX_LENGTH = 30
ARTIST_MIXES = 6
FORGOTTEN_AFTER = timedelta(days=30)
FRESH_WITHIN = timedelta(days=45)


class Ranker:
    """The user's corpus and ranking profile, or neither when nothing is analyzed yet."""

    def __init__(self, user: dict[str, Any]):
        with connect() as db:
            url = plugin_store.owned_connection_url(
                db, user.get("navidrome_connection_id"), user["id"]
            )
            self.profile: RankingProfile = profile_from(plugin_store.integration(db, user["id"]))
        self.corpus: ranking.Corpus | None = None
        if url:
            try:
                corpus = ranking.load_corpus({"user_id": user["id"], "url": url})
            except NotFoundError:
                corpus = None
            if corpus is not None and corpus.rows:
                self.corpus = corpus
        self._index: dict[str, int] | None = None
        self._matrix: tuple[np.ndarray, np.ndarray] | None = None

    def index(self, track_id: uuid.UUID | str) -> int | None:
        if self.corpus is None:
            return None
        if self._index is None:
            self._index = {}
            for position, row in enumerate(self.corpus.rows):
                self._index.setdefault(str(row["id"]), position)
        return self._index.get(str(track_id))

    def matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """The blended unit vectors of every song and which songs have one."""
        assert self.corpus is not None
        if self._matrix is None:
            self._matrix = ranking.blended_matrix(self.corpus, self.profile)
        return self._matrix

    def ids(self, indices: Iterable[int]) -> list[str]:
        assert self.corpus is not None
        return [str(self.corpus.rows[index]["id"]) for index in indices]

    def diverse(
        self, scores: np.ndarray, count: int, *, seed: int | None = None, per_artist: int = 0
    ) -> list[int]:
        profile = self.profile
        if per_artist:
            profile = profile.model_copy(update={"max_per_artist": per_artist})
        return ranking.diverse_indices(self.corpus, scores, count, profile, seed=seed)

    def near(self, seeds: list[int], exclude: set[int] | None = None) -> np.ndarray:
        """Each song's closeness to a seed set: the mean of its three best seed similarities."""
        matrix, valid = self.matrix()
        seeds = [index for index in seeds if valid[index]]
        if not seeds:
            return np.full(len(valid), -np.inf)
        similarities = matrix @ matrix[seeds].T
        best = np.sort(similarities, axis=1)[:, -min(3, len(seeds)) :].mean(axis=1)
        scores = np.where(valid, best, -np.inf)
        for index in exclude or ():
            scores[index] = -np.inf
        return scores


def _unanalyzed() -> ConflictError:
    return ConflictError("Radio needs analyzed songs: sync your library to analyze it first")


def track_radio(user: dict[str, Any], track_id: uuid.UUID, count: int = RADIO_LENGTH) -> list[str]:
    """The seed song followed by the songs nearest to it, a few per artist."""
    ranker = Ranker(user)
    seed = ranker.index(track_id)
    if ranker.corpus is None or seed is None:
        raise _unanalyzed()
    scores = ranking.similarity_scores(ranker.corpus, seed, ranker.profile)
    if not np.isfinite(scores[seed]):
        raise ConflictError("This song lacks the analysis radio needs")
    following = ranker.diverse(scores, count - 1, seed=seed, per_artist=3)
    return [str(track_id), *ranker.ids(following)]


def _interleave(own: list[str], others: list[str], every: int = 3) -> list[str]:
    """One of the artist's songs, then ``every - 1`` related ones, while both last."""
    result, own, others = [], list(own), list(others)
    while own or others:
        if own:
            result.append(own.pop(0))
        for _ in range(every - 1):
            if others:
                result.append(others.pop(0))
    return result


def _artist_queue(
    ranker: Ranker, artist_tracks: list[str], count: int, rng: random.Random
) -> list[str]:
    own = list(artist_tracks)
    rng.shuffle(own)
    own = own[: max(count // 3, 1)]
    seeds = [index for track in artist_tracks if (index := ranker.index(track)) is not None]
    if ranker.corpus is None or not seeds:
        return own[:count]
    scores = ranker.near(seeds, exclude=set(seeds))
    related = ranker.ids(ranker.diverse(scores, count - len(own), per_artist=2))
    return _interleave(own, related)[:count]


def artist_radio(
    user: dict[str, Any], artist: str, count: int = RADIO_LENGTH, *, day: date | None = None
) -> list[str]:
    """The artist's songs interleaved with the songs nearest to them."""
    with connect() as db:
        songs = [row for row in catalog.listening(db, user["id"]) if artist in row["artist_names"]]
    if not songs:
        raise NotFoundError("No songs by this artist in your library")
    ranker = Ranker(user)
    rng = random.Random(f"{artist}:{(day or datetime.now(UTC).date()).isoformat()}:{user['id']}")
    return _artist_queue(ranker, [str(row["id"]) for row in songs], count, rng)


def mixes(user: dict[str, Any], *, today: date | None = None) -> list[dict[str, Any]]:
    """Today's mixes: favourite artists, discovery, forgotten favourites and fresh additions.

    Each is ``id``, ``kind``, ``title``, ``description``, ``seed`` and ``track_ids``.
    """
    today = today or datetime.now(UTC).date()
    with connect() as db:
        songs = catalog.listening(db, user["id"])
    if not songs:
        return []
    ranker = Ranker(user)

    def rng(name: str) -> random.Random:
        return random.Random(f"{name}:{today.isoformat()}:{user['id']}")

    result: list[dict[str, Any]] = []
    plays: dict[str, int] = {}
    tracks_by: dict[str, list[str]] = {}
    for row in songs:
        for name in dict.fromkeys(row["artist_names"] or []):
            if not name:
                continue
            plays[name] = plays.get(name, 0) + row["play_count"]
            tracks_by.setdefault(name, []).append(str(row["id"]))

    # Favourite artists: today's pick from the most played (most songs before any plays),
    # weighted toward the top.
    if any(plays.values()):
        ranked = sorted(
            (name for name in plays if plays[name]), key=lambda name: (-plays[name], name)
        )
    else:
        ranked = sorted(tracks_by, key=lambda name: (-len(tracks_by[name]), name))
    candidates = ranked[: ARTIST_MIXES * 3]
    picker, chosen = rng("artists"), []
    pool = list(candidates)
    while pool and len(chosen) < ARTIST_MIXES:
        weights = [1 / (position + 1) for position in range(len(pool))]
        name = pool.pop(picker.choices(range(len(pool)), weights)[0])
        # Close collaborators would make the same mix twice.
        if not any(_overlap(tracks_by[name], tracks_by[other]) >= 0.5 for other in chosen):
            chosen.append(name)
    chosen.sort(key=candidates.index)
    for name in chosen:
        queue = _artist_queue(ranker, tracks_by[name], MIX_LENGTH, rng(f"artist:{name}"))
        if len(queue) < 5:
            continue
        others = _also_in(queue, songs, name)
        result.append(
            {
                "id": f"artist:{name}",
                "kind": "artist",
                "title": f"{name} Mix",
                "description": ", ".join([name, *others][:3]) + (" and more" if others else ""),
                "seed": name,
                "track_ids": queue,
            }
        )

    played = sorted(
        (row for row in songs if row["play_count"]),
        key=lambda row: (-row["play_count"], str(row["id"])),
    )

    # Discovery: never played, near what is played most.
    if ranker.corpus is not None and played:
        seeds = [index for row in played[:25] if (index := ranker.index(row["id"])) is not None]
        heard = {
            index
            for row in songs
            if row["play_count"] and (index := ranker.index(row["id"])) is not None
        }
        if seeds:
            scores = ranker.near(seeds, exclude=heard)
            # Today's jitter keeps the discovery mix moving through the near neighbours.
            jitter = np.random.default_rng(rng("discovery").getrandbits(32)).random(len(scores))
            picks = ranker.ids(ranker.diverse(scores + 0.04 * jitter, MIX_LENGTH, per_artist=2))
            if len(picks) >= 10:
                result.append(
                    {
                        "id": "discovery",
                        "kind": "discovery",
                        "title": "Discovery Mix",
                        "description": "Songs you haven't played yet, close to your favourites.",
                        "track_ids": picks,
                    }
                )

    # Forgotten favourites: played often, not for a month.
    now = datetime.combine(today, datetime.min.time(), UTC)
    forgotten = [
        str(row["id"])
        for row in played
        if row["play_count"] >= 2 and row["played_at"] and row["played_at"] < now - FORGOTTEN_AFTER
    ][: MIX_LENGTH * 2]
    if len(forgotten) >= 8:
        rng("forgotten").shuffle(forgotten)
        result.append(
            {
                "id": "forgotten",
                "kind": "forgotten",
                "title": "Forgotten Favourites",
                "description": "Songs you loved that you haven't played in a while.",
                "track_ids": forgotten[:MIX_LENGTH],
            }
        )

    # Fresh additions: added lately and not played yet.
    fresh = sorted(
        (
            row
            for row in songs
            if not row["play_count"]
            and row["date_added"]
            and row["date_added"] >= now - FRESH_WITHIN
        ),
        key=lambda row: row["date_added"],
        reverse=True,
    )
    if len(fresh) >= 8:
        result.append(
            {
                "id": "fresh",
                "kind": "fresh",
                "title": "Fresh Finds",
                "description": "Recently added and still unplayed.",
                "track_ids": [str(row["id"]) for row in fresh[:MIX_LENGTH]],
            }
        )
    return result


def _overlap(left: list[str], right: list[str]) -> float:
    """How much of the smaller song set the other shares."""
    smaller = min(len(left), len(right))
    return len(set(left) & set(right)) / smaller if smaller else 0.0


def _also_in(queue: list[str], songs: list[dict[str, Any]], seed: str) -> list[str]:
    """Other artists of the mix, most frequent first, for its description."""
    by_id = {str(row["id"]): row for row in songs}
    counts: dict[str, int] = {}
    for track in queue:
        for name in (by_id.get(track) or {}).get("artist_names") or []:
            if name and name != seed:
                counts[name] = counts.get(name, 0) + 1
    return sorted(counts, key=lambda name: (-counts[name], name))[:4]
