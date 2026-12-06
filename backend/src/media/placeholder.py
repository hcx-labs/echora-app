"""Recognising "no image" placeholders that Navidrome serves as an artist's photo."""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError

# Placeholders (Last.fm's grey star, Navidrome's silhouette) are flat grey: a brightness spread
# under 10 and almost no colour. Photos, black-and-white ones included, spread over 30.
MAX_SPREAD = 15
MAX_COLOUR = 24


def is_placeholder(content: bytes) -> bool:
    """Whether an image is a flat grey "no image" placeholder rather than a photo."""
    try:
        with Image.open(io.BytesIO(content)) as opened:
            image = opened.convert("RGB").resize((32, 32))
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    red, green, blue = image.split()
    brightest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    darkest = ImageChops.darker(ImageChops.darker(red, green), blue)
    colour = ImageChops.subtract(brightest, darkest).getextrema()[1]
    spread = ImageStat.Stat(image.convert("L")).stddev[0]
    return spread < MAX_SPREAD and colour < MAX_COLOUR
