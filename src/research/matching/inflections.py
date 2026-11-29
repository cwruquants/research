"""Add the plural and verb forms of a keyword list's single words, for direct matching.

Direct matching is exact, so a list with "strategy" never counts "strategies". A keyword set
with `inflect = true` in config/keyword_sets.toml is matched against an expanded copy of its
list, data/word_sets/generated/<set>.csv, which this module builds and keeps current:

- Each single word that LemmInflect knows as a base form gets its plural and verb forms
  (NNS, VBZ, VBD, VBN, VBG). Comparatives and superlatives (securer) are left out.
- A word that is already an inflected form (risks, hedging) is kept as it is and not expanded:
  going back to its base form would bring back words a list dropped on purpose ("project"
  from "projected").
- Words LemmInflect has never seen need an entry in the set's `unknown_words`: "noun" or
  "verb" to inflect them by its spelling rules, or "keep" to match them only as written
  (adjectives, and nouns with no plural such as "precariousness"). A listed word that is one
  of those generated forms ("rebalancing" from "rebalance") needs none. Any other is an error.
- Forms in the set's `never_add` are never added. Phrases are left alone; `normalize_phrases`
  already matches them across plurals.

The generated file starts with a comment line holding a hash of the base list and the
set's never_add and unknown_words. ensure_generated() rebuilds the file only when that hash
no longer matches, and refuses to change the words of a set already in the database.
tests/unit/matching/test_inflections.py rebuilds every generated file from scratch, so a
LemmInflect upgrade or a change to this module that moves a list fails the tests.
"""

import hashlib
import json
import os
import re
import tempfile
from typing import Iterable, List, Mapping, Sequence

from lemminflect import getAllInflections, getAllInflectionsOOV, getAllLemmas

from research.config import KeywordSet
from research.matching.word_lists import read_keywords

# Penn Treebank tags of the forms added: plural nouns and every verb form
KEPT_TAGS = frozenset({"NNS", "VBZ", "VBD", "VBN", "VBG"})
UNKNOWN_POS = {"noun": "NOUN", "verb": "VERB", "keep": None}
HASH_PREFIX = "# inputs-sha256: "
_WORD = re.compile(r"[a-z]+")


def _forms(by_tag: Mapping[str, Sequence[str]]) -> List[str]:
    return [
        form for tag, forms in by_tag.items() if tag in KEPT_TAGS for form in forms if _WORD.fullmatch(form)
    ]


def _rule_forms(unknown_words: Mapping[str, str]) -> dict[str, List[str]]:
    """Forms of the unknown words from LemmInflect's spelling rules ("keep": none)."""
    pos = {word.lower(): tag.lower() for word, tag in unknown_words.items()}
    bad = sorted(word for word, tag in pos.items() if tag not in UNKNOWN_POS)
    if bad:
        raise ValueError(f"unknown_words must say 'noun', 'verb' or 'keep': {', '.join(bad)}")
    return {
        word: _forms(getAllInflectionsOOV(word, UNKNOWN_POS[tag])) if UNKNOWN_POS[tag] else []
        for word, tag in pos.items()
    }


def expand(
    keywords: Sequence[str], never_add: Iterable[str] = (), unknown_words: Mapping[str, str] = {}
) -> List[str]:
    """
    The keywords in their order, then the forms added, in the order first found.
    Raises ValueError naming any single word LemmInflect does not know that is neither in
    unknown_words nor one of their forms.
    """
    rules = _rule_forms(unknown_words)
    by_rule = {form for forms in rules.values() for form in forms}
    words = [k.lower() for k in keywords if _WORD.fullmatch(k.lower())]  # not phrases
    missing = [
        w
        for w in words
        if w not in rules and w not in by_rule and not getAllInflections(w) and not getAllLemmas(w)
    ]
    if missing:
        raise ValueError(
            "LemmInflect does not know these words; give each an entry in the set's "
            f'unknown_words ("noun", "verb" or "keep"): {", ".join(missing)}'
        )
    # A word that is already inflected has no forms of its own, so it stays as written
    candidates = (f for w in words for f in (rules[w] if w in rules else _forms(getAllInflections(w))))
    blocked = {w.lower() for w in never_add} | {k.lower() for k in keywords}
    return list(keywords) + [f for f in dict.fromkeys(candidates) if f not in blocked]


def inputs_hash(ks: KeywordSet) -> str:
    """SHA-256 over what a set's generated list is built from."""
    digest = hashlib.sha256(ks.file.read_bytes())
    options = {"never_add": sorted(w.lower() for w in ks.never_add), "unknown_words": dict(ks.unknown_words)}
    digest.update(json.dumps(options, sort_keys=True).encode())
    return digest.hexdigest()


def stored_hash(path) -> str | None:
    """The inputs hash in a generated file's first line, or None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            first = f.readline().strip()
    except FileNotFoundError:
        return None
    return first.removeprefix(HASH_PREFIX) if first.startswith(HASH_PREFIX) else None


def _write(ks: KeywordSet, digest: str, keywords: Sequence[str]) -> None:
    """Write the file in one step (temp file, then rename), so a reader never sees half of it."""
    lines = [
        f"{HASH_PREFIX}{digest}",
        f"# Generated from {ks.file.name} by research.matching.inflections; do not edit.",
    ]
    path = ks.generated_file
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines + list(keywords)) + "\n")
    os.replace(tmp, path)


def ensure_generated(ks: KeywordSet, registered: bool) -> None:
    """
    Make sure an `inflect` set's generated list is current; a no-op for any other set.

    The file is reused while its stored hash matches the inputs. Otherwise the list is
    rebuilt and the words added and removed are printed. If the words change and the set is
    already in keyword_sets (registered), this stops instead: a set's words must stay the
    same once it has runs, so the new list needs a new set name.
    """
    if not ks.inflect:
        return
    digest = inputs_hash(ks)
    if stored_hash(ks.generated_file) == digest:
        return
    base = read_keywords(ks.file)
    new = expand(base, ks.never_add, ks.unknown_words)
    old = read_keywords(ks.generated_file) if ks.generated_file.exists() else []
    added = sorted({w.lower() for w in new} - {w.lower() for w in old})
    removed = sorted({w.lower() for w in old} - {w.lower() for w in new})
    if old and (added or removed):
        change = "; ".join(
            f"{len(words)} {label}: {', '.join(words)}"
            for label, words in (("added", added), ("removed", removed))
            if words
        )
        if registered:
            raise SystemExit(
                f"The word list of keyword set {ks.name!r} changed ({change}), but the set is already "
                "in keyword_sets. Its words must stay the same once it has runs: add the new list "
                "as a new set in config/keyword_sets.toml instead."
            )
        print(f"Rebuilt {ks.generated_file.name}: {change}")
    elif not old:
        print(f"Built {ks.generated_file.name}: {len(new)} keywords, {len(new) - len(base)} forms added")
    _write(ks, digest, new)
