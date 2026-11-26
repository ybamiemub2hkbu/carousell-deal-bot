"""VLM feature extraction: listing (text + photos) -> validated feature object.

Never raises. If every attempt fails, returns an empty feature object with ok=False so the
caller can skip the listing instead of crashing the whole run. Token usage is tracked so
spend can be measured instead of guessed.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

from .categories import get_category
from .config import settings
from .images import fetch_image_data_url
from .models import Listing
from .prefilter import prefilter

log = logging.getLogger(__name__)

MAX_IMAGES = 3
MAX_DESCRIPTION_CHARS = 1500
MAX_ATTRIBUTES = 15
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


@dataclass
class Extraction:
    features: Any            # instance of the category's feature schema
    ok: bool
    used_images: bool = False
    error: str | None = None
    prompt_tokens: int = 0      # summed over all attempts, failed ones included (they cost money too)
    completion_tokens: int = 0
    image_mode: str | None = None   # "url" (provider downloads), "data" (we downloaded), None (text only)
    prefiltered: str | None = None  # reason, if the title pre-filter settled it without calling the VLM


def make_client() -> Any:
    if not settings.deepinfra_key:
        raise RuntimeError("DeepInfra key not found: put DEEPINFRA_TOKEN=... in keys/.env "
                           "(check with: python -m scripts.check_setup)")
    from openai import OpenAI  # lazy import; DeepInfra exposes an OpenAI-compatible endpoint

    return OpenAI(api_key=settings.deepinfra_key, base_url=settings.vlm_base_url)


def parse_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply (tolerates <think> blocks and ``` fences)."""
    text = _FENCE_RE.sub("", _THINK_RE.sub("", text or ""))
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")
    return obj


def build_messages(listing: Listing, system_prompt: str, use_images: bool,
                   image_urls: list[str] | None = None) -> list[dict[str, Any]]:
    price = f"HK${listing.price_hkd:,.0f}" if listing.price_hkd else "unknown"
    details = "; ".join(f"{k}: {v}" for k, v in list(listing.attributes.items())[:MAX_ATTRIBUTES])
    text = (
        f"Title: {listing.title}\n"
        f"Asking price: {price}\n"
        f"Carousell condition label: {listing.condition_label or 'n/a'}\n"
        f"Seller-filled item details: {details or 'n/a'}\n"
        f"Description:\n{listing.description[:MAX_DESCRIPTION_CHARS] or '(none)'}"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if use_images:
        for url in (image_urls if image_urls is not None else listing.image_urls)[:MAX_IMAGES]:
            content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]


def _usage(reply: Any) -> tuple[int, int]:
    usage = getattr(reply, "usage", None)
    return (int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0))


def _is_image_problem(message: str) -> bool:
    lowered = message.lower()
    return "image" in lowered or "download" in lowered


def extract_features(listing: Listing, *, category: str = "laptop", client: Any = None,
                     model: str | None = None,
                     image_fetcher: Callable[[str], str | None] = fetch_image_data_url) -> Extraction:
    cat = get_category(category)

    hit = prefilter(listing.title)
    if hit:  # settled by the title alone: no VLM call, no cost
        return Extraction(features=cat.feature_schema(listing_type=hit.listing_type), ok=True, prefiltered=hit.reason)

    client = client or make_client()
    model = model or settings.vlm_model

    # (image_mode, json_mode): richest request first, then degrade. "data" is only tried when the
    # provider could not download the photos itself.
    plan = [("url", True), ("data", True)] if listing.image_urls else []
    plan += [(None, True), (None, False)]

    last_error: str | None = None
    image_download_failed = False
    total_in = total_out = 0
    for image_mode, json_mode in plan:
        if image_mode == "data" and not image_download_failed:
            continue
        try:
            image_urls = None
            if image_mode == "data":
                fetched = (image_fetcher(url) for url in listing.image_urls[:MAX_IMAGES])
                image_urls = [u for u in fetched if u]
                if not image_urls:
                    continue
            kwargs: dict[str, Any] = dict(
                model=model,
                messages=build_messages(listing, cat.system_prompt, image_mode is not None, image_urls),
                temperature=0,
                max_tokens=settings.vlm_max_tokens,
            )
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            reply = client.chat.completions.create(**kwargs)
            used_in, used_out = _usage(reply)
            total_in, total_out = total_in + used_in, total_out + used_out
            data = parse_json_object(reply.choices[0].message.content)
            return Extraction(features=cat.feature_schema.model_validate(data), ok=True,
                              used_images=image_mode is not None, image_mode=image_mode,
                              prompt_tokens=total_in, completion_tokens=total_out)
        except Exception as exc:  # deliberate: network, API, JSON and validation errors all degrade
            last_error = f"{type(exc).__name__}: {exc}"
            if image_mode == "url" and _is_image_problem(last_error):
                image_download_failed = True
            log.warning("extraction attempt (images=%s, json=%s) failed for %s: %s",
                        image_mode, json_mode, listing.listing_id, last_error)
    return Extraction(features=cat.feature_schema(), ok=False, error=last_error,
                      prompt_tokens=total_in, completion_tokens=total_out)
