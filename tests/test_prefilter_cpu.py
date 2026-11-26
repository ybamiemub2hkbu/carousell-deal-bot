import json
from pathlib import Path

import pytest

from dealbot.cpu import derive_cpu, parse_vendor_gen
from dealbot.prefilter import prefilter

REAL = json.loads((Path(__file__).parent / "fixtures" / "real_titles.json").read_text(encoding="utf-8"))


def test_prefilter_matches_the_real_first_pull_exactly():
    """The 4 ads I found by reading the data are caught, and none of the 16 real laptops is."""
    caught = {r["id"] for r in REAL if prefilter(r["title"])}
    assert caught == {r["id"] for r in REAL if not r["is_laptop"]}


@pytest.mark.parametrize("title", [
    "MacBook Air M2 13 吋 有收據 原裝盒", "ThinkPad X1 Carbon 只收現金", "MacBook Pro 2021 連 iPad Pro 一齊賣",
    "Apple MacBook Air 13 M1 8GB 256GB",
])
def test_prefilter_leaves_ordinary_listings_alone(title):
    assert prefilter(title) is None


def test_prefilter_labels():
    assert prefilter("只收壞機 macbook pro air / imac / iPad").listing_type == "wanted"
    assert prefilter("維修 iPad pro Macbook 擴容").listing_type == "other"
    assert prefilter("MacBook + iPad + iPhone + iMac clearance").listing_type == "bundle"


@pytest.mark.parametrize("text,expected", [
    ("Apple M2", ("apple", 2)), ("MacBook Air 13吋 M1 8GB 256GB", ("apple", 1)), ("M5 MacBook Air", ("apple", 5)),
    ("Macbook Air M4, 16GB", ("apple", 4)), ("鋁M2晶片", ("apple", 2)),
    ("觀塘廣場M樓M32舖", (None, None)),                     # a shop number, not a chip
    ("Intel Core i5-8250U", ("intel", 8)), ("i7-1260P", ("intel", 12)), ("Core i5-1135G7", ("intel", 11)),
    ("i7-12700H", ("intel", 12)), ("i5 10th gen", ("intel", 10)),
    ("2019 i5 8GB", ("intel", None)),                       # "2019" must not be read as a model number
    ("Ryzen 7 5800H", ("amd", 5)), ("Ryzen 5 7640U", ("amd", 7)),
    ("some laptop", (None, None)),
    ("Apple MacBook Air 13-inch 2019 i5 ( 16+1TB)", ("intel", None)),   # "Apple MacBook" is not "Apple M-chip"
    ("Apple MacBook Air 銀色手提電腦", (None, None)),
    ("Apple silicon laptop", ("apple", None)),
])
def test_parse_vendor_gen(text, expected):
    assert parse_vendor_gen(text) == expected


def test_derive_cpu_prefers_vlm_then_title_then_description():
    assert derive_cpu("Apple M2", "apple_m_base", "MacBook Air M1 title") == ("apple", 2)
    assert derive_cpu("Apple silicon", "apple_m_base", "MacBook Air M4 16GB") == ("apple", 4)
    assert derive_cpu(None, None, "no chip here", "upgraded from M3") == ("apple", 3)
    assert derive_cpu(None, "apple_m_base", "nothing") == ("apple", None)
    assert derive_cpu(None, None, "nothing at all") == (None, None)


def test_derive_cpu_ignores_a_generation_from_the_wrong_vendor():
    # tier says Intel; the title's "M2" belongs to some other device in the same title
    assert derive_cpu("Intel Core i5", "intel_i5", "MacBook Air 2019 i5 (iPad M2 not included)") == ("intel", None)


@pytest.mark.parametrize("text,year", [("MacBook Air 13 2020 M1", 2020), ("Apple MacBook Air 13-inch 2019 i5", 2019),
                                       ("MacBook Air 2025 M4", 2025), ("MacBook 12345", None), ("no year", None),
                                       ("16GB 2400 MHz", None)])
def test_year_from_text(text, year):
    from dealbot.cpu import year_from_text
    assert year_from_text(text) == year
