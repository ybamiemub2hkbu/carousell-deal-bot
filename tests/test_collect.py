from scripts.collect import unique_path


def test_a_paid_pull_is_never_overwritten(tmp_path):
    target = tmp_path / "listings_x_recent_20261125.jsonl"
    assert unique_path(target) == target
    target.write_text("paid for")
    second = unique_path(target)
    assert second.name == "listings_x_recent_20261125_2.jsonl"
    second.write_text("also paid for")
    assert unique_path(target).name == "listings_x_recent_20261125_3.jsonl"
