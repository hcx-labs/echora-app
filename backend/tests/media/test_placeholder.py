"""Telling "no image" placeholders from artist photos."""

import io

from PIL import Image, ImageDraw

from backend.media.placeholder import is_placeholder


def encode(image, kind="JPEG"):
    buffer = io.BytesIO()
    image.save(buffer, kind)
    return buffer.getvalue()


def test_flat_grey_placeholders_are_recognised():
    star = Image.new("RGB", (300, 300), (236, 236, 236))
    ImageDraw.Draw(star).polygon(
        [
            (150, 40),
            (180, 120),
            (260, 120),
            (195, 170),
            (220, 250),
            (150, 200),
            (80, 250),
            (105, 170),
            (40, 120),
            (120, 120),
        ],
        fill=(250, 250, 250),
    )
    silhouette = Image.new("RGB", (300, 300), (226, 226, 230))
    ImageDraw.Draw(silhouette).ellipse((110, 60, 190, 140), fill=(205, 205, 210))
    assert is_placeholder(encode(star, "WEBP"))
    assert is_placeholder(encode(silhouette))


def test_photos_are_not_placeholders():
    black_and_white = Image.linear_gradient("L").resize((300, 300))
    ImageDraw.Draw(black_and_white).ellipse((90, 40, 210, 160), fill=20)
    bright = Image.new("RGB", (300, 300), (230, 220, 210))
    ImageDraw.Draw(bright).rectangle((60, 60, 240, 240), fill=(200, 60, 40))
    assert not is_placeholder(encode(black_and_white.convert("RGB")))
    assert not is_placeholder(encode(bright))


def test_unreadable_bytes_are_not_placeholders():
    assert not is_placeholder(b"not an image")
