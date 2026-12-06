"""``GET /library/radio`` and ``GET /library/mixes``."""

from __future__ import annotations

import uuid

from fastapi import Depends

from backend.api.deps import SessionUser, current_user
from backend.api.endpoint import Endpoint
from backend.api.v1.library._catalog_models import Mixes, Queue, hydrate
from backend.library import radio
from core.db.connection import connect
from core.errors import InvalidQueryError


class Radio(Endpoint):
    """A queue that starts from one song (``track_id``) or one artist (``artist``)."""

    method = "GET"
    path = "/radio"
    response = Queue

    def handle(
        self,
        track_id: uuid.UUID | None = None,
        artist: str = "",
        count: int = radio.RADIO_LENGTH,
        user: SessionUser = Depends(current_user),
    ) -> dict:
        if (track_id is None) == (not artist):
            raise InvalidQueryError("Start a radio from one song or one artist")
        count = min(max(count, 5), 100)
        ids = (
            radio.track_radio(user, track_id, count)
            if track_id is not None
            else radio.artist_radio(user, artist, count)
        )
        with connect() as connection:
            return {"tracks": hydrate(connection, user["id"], ids)}


class MixesEndpoint(Endpoint):
    """Today's mixes from the user's listening."""

    method = "GET"
    path = "/mixes"
    response = Mixes

    def handle(self, user: SessionUser = Depends(current_user)) -> dict:
        mixes = radio.mixes(user)
        with connect() as connection:
            songs = {
                str(row["id"]): row
                for row in hydrate(
                    connection, user["id"], [i for mix in mixes for i in mix["track_ids"]]
                )
            }
        return {
            "mixes": [
                {
                    **{key: value for key, value in mix.items() if key != "track_ids"},
                    "tracks": [songs[i] for i in mix["track_ids"] if i in songs],
                }
                for mix in mixes
            ]
        }
