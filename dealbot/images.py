"""Download a listing photo ourselves and return it as a base64 JPEG data URL.

Used only as a fallback: in the first real run, DeepInfra could not download the photos of 2 of 20
listings (both posted the previous day), so those listings lost their photo-based condition signal.
Fetching the image locally and sending it inline sidesteps the provider's downloader. Photos are
shrunk to at most `max_side` pixels, which also keeps the token count down.
"""
from __future__ import annotations

import base64
import io
import logging
import urllib.request

log = logging.getLogger(__name__)

MAX_BYTES = 8_000_000
USER_AGENT = "dealbot/0.1 (university project; one-off image fetch for analysis)"


def fetch_image_data_url(url: str, *, max_side: int = 1024, timeout: float = 10.0) -> str | None:
    """Returns a data URL, or None if the image cannot be fetched or decoded."""
    try:
        from PIL import Image

        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return None
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception as exc:  # network, HTTP, decode: all mean "no photo", never a crash
        log.info("could not fetch image %s: %s: %s", url, type(exc).__name__, exc)
        return None
