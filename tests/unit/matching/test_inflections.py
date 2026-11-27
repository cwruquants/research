import pytest

from research import config
from research.matching.direct import MatchingAgent
from research.matching.inflections import ensure_generated, expand, stored_hash
from research.matching.word_lists import read_keywords


def test_expand_adds_plurals_and_verb_forms_after_the_list():
    out = expand(["strategy", "manage"])
    assert out[:2] == ["strategy", "manage"]
    assert set(out[2:]) == {"strategies", "manages", "managed", "managing"}


def test_expand_keeps_inflected_words_as_written():
    # going back to the base form would bring back words a list dropped ("project")
    assert expand(["projected", "risks"]) == ["projected", "risks"]


def test_expand_leaves_out_comparatives_phrases_and_never_add():
    assert set(expand(["secure"], never_add=["secured"])) == {"secure", "secures", "securing"}
    assert expand(["trade war"]) == ["trade war"]


def test_expand_needs_an_entry_for_unknown_words():
    with pytest.raises(ValueError, match="hedger"):
        expand(["hedger"])
    assert expand(["hedger"], unknown_words={"hedger": "noun"}) == ["hedger", "hedgers"]
    assert expand(["parlous"], unknown_words={"parlous": "keep"}) == ["parlous"]
    # a listed form of an unknown word needs no entry of its own
    out = expand(["rebalance", "rebalancing"], unknown_words={"rebalance": "verb"})
    assert out[:2] == ["rebalance", "rebalancing"] and set(out[2:]) == {"rebalances", "rebalanced"}
    with pytest.raises(ValueError, match="'noun', 'verb' or 'keep'"):
        expand(["hedger"], unknown_words={"hedger": "adjective"})


def test_ensure_generated_builds_reuses_and_refuses_changes_to_registered_sets(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "GENERATED_WORD_SETS_DIR", tmp_path / "generated")
    base = tmp_path / "words.csv"
    base.write_text("strategy\n", encoding="utf-8")
    ks = config.KeywordSet(name="demo", file=base, inflect=True)
    out = ks.generated_file

    ensure_generated(ks, registered=False)
    assert read_keywords(out) == ["strategy", "strategies"]
    assert MatchingAgent(**ks.matching_options()).keywords_list == ["strategy", "strategies"]
    first_hash = stored_hash(out)

    out.write_text(out.read_text(encoding="utf-8") + "hand edit\n", encoding="utf-8")
    ensure_generated(ks, registered=True)  # same inputs: file is reused
    assert read_keywords(out)[-1] == "hand edit"

    base.write_text("strategy\nperil\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already in keyword_sets"):
        ensure_generated(ks, registered=True)

    ensure_generated(ks, registered=False)
    assert read_keywords(out) == ["strategy", "peril", "strategies", "perils"]
    assert stored_hash(out) != first_hash
    assert "2 added: peril, perils; 1 removed: hand edit" in capsys.readouterr().out


def test_ensure_generated_ignores_sets_without_inflect(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GENERATED_WORD_SETS_DIR", tmp_path / "generated")
    ensure_generated(config.KeywordSet(name="plain", file=tmp_path / "missing.csv"), registered=True)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("name", [n for n, ks in config.keyword_sets().items() if ks.inflect])
def test_committed_generated_lists_are_current(name):
    """Rebuilding from scratch gives the committed file: catches LemmInflect upgrades and code changes."""
    ks = config.keyword_sets()[name]
    assert stored_hash(ks.generated_file) is not None, f"run backfill or ensure_generated for {name}"
    rebuilt = expand(read_keywords(ks.file), ks.never_add, ks.unknown_words)
    assert read_keywords(ks.generated_file) == rebuilt
    assert ks.matching_options()["keywords_path"] == str(ks.generated_file)
