from dealbot import config


def test_parse_env_file_handles_real_world_formatting(tmp_path):
    f = tmp_path / ".env"
    f.write_bytes(b'\xef\xbb\xbf# comment\r\nAPIFY_TOKEN=apify_api_abc\r\nexport X="quoted value"\r\n'
                  b"Y='single'\r\nEMPTY=\r\nnot a line\r\n  SPACED = padded  \r\n")
    assert config.parse_env_file(f) == {
        "APIFY_TOKEN": "apify_api_abc", "X": "quoted value", "Y": "single", "EMPTY": "", "SPACED": "padded"}


def test_first_file_wins_and_real_env_is_never_overwritten(tmp_path, monkeypatch):
    a, b = tmp_path / "a.env", tmp_path / "b.env"
    a.write_text("ONE=from_a\nEMPTY_IN_A=\nTHREE=from_a\n")
    b.write_text("ONE=from_b\nEMPTY_IN_A=from_b\nTWO=from_b\n")
    for name in ("ONE", "TWO", "THREE", "EMPTY_IN_A"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THREE", "from_real_env")
    loaded = config.load_env_files((a, b, tmp_path / "missing.env"))
    import os
    assert loaded == [a, b]
    assert (os.environ["ONE"], os.environ["TWO"], os.environ["THREE"]) == ("from_a", "from_b", "from_real_env")
    assert os.environ["EMPTY_IN_A"] == "from_b"          # an empty value must not block a later real one
    for name in ("ONE", "TWO", "EMPTY_IN_A"):
        monkeypatch.delenv(name, raising=False)


def test_deepinfra_key_accepts_both_variable_names(monkeypatch):
    monkeypatch.delenv("DEEPINFRA_TOKEN", raising=False)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    assert config.Settings().deepinfra_key == ""
    monkeypatch.setenv("DEEPINFRA_API_KEY", "old_name")
    assert config.Settings().deepinfra_key == "old_name"
    monkeypatch.setenv("DEEPINFRA_TOKEN", "new_name")
    assert config.Settings().deepinfra_key == "new_name"   # DEEPINFRA_TOKEN has priority
