from types import SimpleNamespace

from dealbot.extractor import MAX_IMAGES, extract_features, parse_json_object
from dealbot.models import Listing


def fake_client(*replies):
    """Each reply is a string (model output) or an Exception (API failure)."""
    queue, calls = list(replies), []

    def create(**kwargs):
        calls.append(kwargs)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def listing(n_images=2):
    return Listing("1", "MacBook Air M2", 6500.0, description="16GB 512GB 99新",
                   image_urls=[f"https://img/{i}.jpg" for i in range(n_images)])


def image_parts(call):
    return [p for p in call["messages"][1]["content"] if p["type"] == "image_url"]


def test_parse_json_object_tolerates_think_and_fences():
    text = '<think>hmm {not json}</think>\n```json\n{"ram_gb": 16}\n```'
    assert parse_json_object(text) == {"ram_gb": 16}


def test_happy_path_sends_images_and_validates():
    client, calls = fake_client('{"listing_type": "laptop", "ram_gb": "16GB", "storage_gb": 512}')
    result = extract_features(listing(), client=client, model="m")
    assert result.ok and result.used_images
    assert result.features.ram_gb == 16 and result.features.listing_type == "laptop"
    assert len(image_parts(calls[0])) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_image_count_is_capped():
    client, calls = fake_client('{"listing_type": "laptop"}')
    extract_features(listing(n_images=8), client=client, model="m")
    assert len(image_parts(calls[0])) == MAX_IMAGES


def test_falls_back_to_text_only_when_image_request_fails():
    client, calls = fake_client(RuntimeError("cannot fetch image"), '{"listing_type": "laptop"}')
    result = extract_features(listing(), client=client, model="m", image_fetcher=lambda url: None)
    assert result.ok and not result.used_images
    assert len(calls) == 2 and image_parts(calls[1]) == []


def test_total_failure_returns_empty_features_instead_of_raising():
    client, calls = fake_client("garbage", "still garbage", "nope")
    result = extract_features(listing(), client=client, model="m")
    assert not result.ok and result.error
    assert result.features.listing_type == "other"
    assert len(calls) == 3


def test_token_usage_is_summed_across_attempts_including_failures():
    usage = lambda p, c: SimpleNamespace(prompt_tokens=p, completion_tokens=c)
    queue = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="garbage"))], usage=usage(1000, 50)),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"listing_type": "laptop"}'))],
                        usage=usage(400, 30)),
    ]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: queue.pop(0))))
    result = extract_features(listing(), client=client, model="m")
    assert result.ok
    assert (result.prompt_tokens, result.completion_tokens) == (1400, 80)


def test_seller_attributes_are_sent_to_the_model():
    client, calls = fake_client('{"listing_type": "laptop"}')
    item = Listing("1", "t", 5000.0, attributes={"Storage": "512GB", "RAM": "16GB"})
    extract_features(item, client=client, model="m")
    text = calls[0]["messages"][1]["content"][0]["text"]
    assert "Storage: 512GB" in text and "RAM: 16GB" in text


DOWNLOAD_ERROR = RuntimeError("Error code: 400 - Failed to download one or more images.")


def test_provider_download_failure_retries_with_locally_fetched_photos():
    client, calls = fake_client(DOWNLOAD_ERROR, '{"listing_type": "laptop", "ram_gb": 8}')
    result = extract_features(listing(), client=client, model="m",
                              image_fetcher=lambda url: "data:image/jpeg;base64,AAAA")
    assert result.ok and result.used_images and result.image_mode == "data"
    sent = [p["image_url"]["url"] for p in image_parts(calls[1])]
    assert sent == ["data:image/jpeg;base64,AAAA"] * 2


def test_bad_json_does_not_trigger_the_download_fallback():
    fetched = []
    client, calls = fake_client("garbage", '{"listing_type": "laptop"}')
    result = extract_features(listing(), client=client, model="m",
                              image_fetcher=lambda url: fetched.append(url) or "data:image/jpeg;base64,AAAA")
    assert result.ok and result.image_mode is None
    assert fetched == [] and len(calls) == 2


def test_unfetchable_photos_fall_through_to_text_only():
    client, calls = fake_client(DOWNLOAD_ERROR, '{"listing_type": "laptop"}')
    result = extract_features(listing(), client=client, model="m", image_fetcher=lambda url: None)
    assert result.ok and result.image_mode is None and image_parts(calls[1]) == []


def test_buyback_ads_are_settled_without_calling_the_model():
    client, calls = fake_client()   # any call would raise IndexError
    item = Listing("1", "高價回收二手 APPLE 系列 iPad Pro 12.9｜iPhone Pro Max", 8888.0, image_urls=["https://x/1.jpg"])
    result = extract_features(item, client=client, model="m")
    assert result.ok and result.prefiltered and result.features.listing_type == "wanted"
    assert calls == [] and result.prompt_tokens == 0
