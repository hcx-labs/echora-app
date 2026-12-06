"""One spelling per lyrics language, in code and in the migration that rewrites stored rows."""

import json

import pytest
from psycopg.types.json import Jsonb

from core.lyrics.language_codes import normalize_language
from core.testing import apply_migrations


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("en", "en"),
        ("EN", "en"),
        ("eng", "en"),
        ("jpn", "ja"),
        ("kor", "ko"),
        ("fre", "fr"),
        ("fra", "fr"),
        ("jp", "ja"),
        ("kr", "ko"),
        ("cn", "zh"),
        ("cmn", "zh"),
        ("__label__ceb", "ceb"),
        ("__label__en", "en"),
        ("kok", "kok"),
        ("pt-BR", "pt"),
        ("Japanese", "ja"),
        (" urd ", "ur"),
        ("xxx", None),
        ("und", None),
        ("zxx", None),
        ("", None),
        (None, None),
        ("e1", None),
        ("english-ish", None),
    ],
)
def test_normalize_language(code, expected):
    assert normalize_language(code) == expected


def test_regions_are_kept_on_request():
    assert normalize_language("pt_BR", keep_region=True) == "pt-br"
    assert normalize_language("por-BR", keep_region=True) == "pt-br"
    assert normalize_language("zh-Hant", keep_region=True) == "zh-hant"


def test_migration_folds_stored_codes_and_distributions(database):
    with database() as db:
        db.execute(
            """CREATE TABLE lyrics (track_id int PRIMARY KEY, language text,
                                    provenance jsonb NOT NULL DEFAULT '{}')"""
        )
        rows = [
            (
                1,
                "jpn",
                {
                    "languages": {
                        "languages": {"ja": 0.6, "jp": 0.3, "eng": 0.1},
                        "primary_language": "jpn",
                        "coverage": 1.0,
                    }
                },
            ),
            (2, "kr", {}),
            (3, "en", {"languages": {"languages": {"en": 1.0}, "primary_language": "en"}}),
            (4, "xxx", {"languages": {"languages": {}, "primary_language": None}}),
            (5, None, {"manual": True}),
        ]
        for track_id, language, provenance in rows:
            db.execute(
                "INSERT INTO lyrics VALUES (%s,%s,%s)", (track_id, language, Jsonb(provenance))
            )
        apply_migrations(db, "0068_language_codes")
        stored = {
            row["track_id"]: row
            for row in db.execute("SELECT * FROM lyrics ORDER BY track_id").fetchall()
        }
    assert [stored[key]["language"] for key in range(1, 6)] == ["ja", "ko", "en", None, None]
    first = stored[1]["provenance"]["languages"]
    assert first["primary_language"] == "ja"
    assert first["coverage"] == 1.0
    assert first["languages"] == pytest.approx({"ja": 0.9, "en": 0.1})
    assert stored[3]["provenance"] == rows[2][2]
    assert stored[4]["provenance"] == rows[3][2]
    assert json.dumps(stored[5]["provenance"]) == '{"manual": true}'
