"""
Backfill missing direct-match exposure runs into Postgres.

Finds every (document, keyword set) pair in the database that has no exposure_runs row,
locates each document's transcript by file name in the given sources (folders of XMLs
and/or zip archives, read in place), runs direct matching for all of that document's
missing keyword sets off a single load and tokenization, and writes the runs and their
keyword matches. Work is split across processes, each with its own DB connection; each
batch of documents is one transaction (runs via INSERT ... RETURNING, matches via COPY).

Re-running is safe: runs that already exist are skipped (ON CONFLICT DO NOTHING) and
their matches are not written again. So to redo the exposures with changed code or word
lists, add new keyword sets to config/keyword_sets.toml (for example risk_2026_11) and run
only those with --sets: every document is missing a run for a new set, and the old runs
stay for comparison. A set named in --sets that has no keyword_sets row yet is registered.

--from-db reads each call's latest published transcript from transcript_files, instead of
looking for its file name in --source folders and zips (where the same name can be several
revisions). Use it for the rerun.

Usage (from the repo root, DATABASE_URL set to a role that can insert into
exposure_runs and keyword_matches):

    uv run research backfill --source <EARNINGS_CALLS>/2015.zip \
        --source <EARNINGS_CALLS>/2017.zip --years 2015 2017 --workers 10
    uv run research backfill --from-db --sets risk_2026_11 activeness_2026_11 --workers 10

The keyword sets and their matching options come from config/keyword_sets.toml. A set
with `inflect = true` is matched against data/word_sets/generated/<set>.csv, which is
rebuilt here first if its base list or options changed (even on a dry run); a set already in
keyword_sets whose words would change stops the run (see research.matching.inflections).

Start with --dry-run to see how many documents were found without writing anything.
"""

import argparse
import csv
import io
import multiprocessing
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psycopg
from tqdm import tqdm

from research import config
from research.db.exposures import keyword_set_sizes, missing_runs, register_keyword_set, write_runs
from research.db.provenance import start_run, word_list
from research.db.transcript_files import latest_transcript_names, latest_xml
from research.matching.direct import MatchingAgent
from research.matching.inflections import ensure_generated
from research.transcripts._nltk import ensure_nltk_data
from research.transcripts.parse import load_document
from research.transcripts.sources import index_sources, open_transcript, resolve_location
from research.transcripts.tokenize import document_to_sentence, document_to_word

# ---- worker process state (set up once per process by _init_worker) ----
_conn: Optional[psycopg.Connection] = None
_agents: Dict[str, MatchingAgent] = {}


def _init_worker(database_url: str) -> None:
    global _conn, _agents
    _conn = psycopg.connect(database_url)
    _agents = {name: MatchingAgent(**ks.matching_options()) for name, ks in config.keyword_sets().items()}


def process_batch(
    batch: List[dict],
    run_timestamp: str,
    agents: Optional[Dict[str, MatchingAgent]] = None,
    conn=None,
    run_id: Optional[int] = None,
) -> dict:
    """Match one batch of documents and write it in a single transaction, stamped with run_id."""
    agents = _agents if agents is None else agents
    conn = _conn if conn is None else conn
    run_rows = []
    match_rows: Dict[Tuple[int, int], List[tuple]] = {}
    failures = []

    # One query for the batch's stored transcripts, in its own transaction: an open read
    # transaction would turn write_runs' transaction into a savepoint that never commits
    stored_names = [d["source_file"] for d in batch if d["location"][0] == "db"]
    with conn.transaction():
        stored = latest_xml(conn, stored_names)

    for doc in batch:
        try:
            if doc["location"][0] == "db":
                xml = stored.get(doc["source_file"])
                if xml is None:
                    failures.append((doc["document_id"], doc["source_file"], "no published transcript"))
                    continue
                document = load_document(io.BytesIO(xml.encode("utf-8")))
            else:
                with open_transcript(doc["location"]) as fh:
                    document = load_document(fh)
        except Exception as e:  # an unreadable file fails alone, not its whole batch
            failures.append(
                (doc["document_id"], doc["source_file"], f"parse failed: {type(e).__name__}: {e}")
            )
            continue
        if not document.text:
            failures.append(
                (doc["document_id"], doc["source_file"], "transcript has no presentation or Q&A text")
            )
            continue

        # Load and tokenize once for every keyword set this document needs
        start = time.time()
        words = document_to_word(document)
        sentences = document_to_sentence(document)
        shared_seconds = time.time() - start

        for keyword_set_id, name in doc["keyword_sets"]:
            results = agents[name].match_document(
                document, doc["source_file"], document_words=words, sentences=sentences
            )

            run_rows.append(
                (
                    doc["document_id"],
                    keyword_set_id,
                    "direct",
                    None,
                    results.runtime_seconds + shared_seconds,
                    results.total_keywords_searched,
                    results.total_keywords_with_matches,
                    results.total_direct_matches,
                    results.total_cosine_matches,
                    results.total_sentences_in_document,
                    results.total_sentences_with_match,
                    results.percent_sentences_with_match,
                    run_id,
                    run_timestamp,
                )
            )
            match_rows[(doc["document_id"], keyword_set_id)] = [
                (keyword, "direct", m.matched_text, m.context, m.position)
                for keyword, km in results.keyword_matches.items()
                for m in km.direct_matches
            ]

    runs_written, matches_written = write_runs(conn, run_rows, match_rows)
    return {
        "runs_written": runs_written,
        "runs_skipped": len(run_rows) - runs_written,
        "matches_written": matches_written,
        "failures": failures,
    }


def _load_missing(
    conn: psycopg.Connection, years: Optional[List[int]], names: Optional[List[str]] = None
) -> List[dict]:
    """
    Documents with at least one missing keyword-set run, with the sets each one needs.
    With names, only those sets; any of them with no keyword_sets row is registered.
    """
    sets = config.keyword_sets()
    if names:
        unknown = sorted(set(names) - set(sets))
        if unknown:
            raise SystemExit(f"not in config/keyword_sets.toml: {', '.join(unknown)}")
        sets = {name: sets[name] for name in names}
    db_sizes = keyword_set_sizes(conn, list(sets))
    for name, ks in sets.items():
        ensure_generated(ks, registered=name in db_sizes)
        local_count = len(MatchingAgent(**ks.matching_options()).keywords_list)
        if name not in db_sizes:
            if not names:
                raise SystemExit(f"keyword_sets has no row named {name!r}; name it in --sets to add it")
            register_keyword_set(conn, name, ks.file.name, local_count)
            print(f"Registered keyword set {name!r} ({ks.file.name}, {local_count} keywords)")
            db_sizes[name] = local_count
        if db_sizes[name] != local_count:
            raise SystemExit(
                f"{ks.file.name} has {local_count} keywords but keyword_sets.{name} "
                f"says {db_sizes[name]}; refusing to mix word lists"
            )
    return missing_runs(conn, list(sets), years)


def run_settings(names: Optional[List[str]], from_db: bool, sources, years) -> dict:
    """What a pipeline_runs row records about a backfill run."""
    sets = config.keyword_sets()
    chosen = names or list(sets)
    return {
        "source": "transcript_files_latest" if from_db else list(sources or []),
        "years": years,
        "keyword_sets": {
            name: {
                "list": word_list(sets[name].file),
                "inflected_list": word_list(sets[name].generated_file),
                "exclusions": word_list(sets[name].exclusions),
                "normalize_phrases": sets[name].normalize_phrases,
                "exclude_safe_harbor": sets[name].exclude_safe_harbor,
                "total_keywords": len(MatchingAgent(**sets[name].matching_options()).keywords_list),
            }
            for name in chosen
        },
    }


def _write_failures(failures: List[tuple], report_dir: str, suffix: str) -> None:
    if not failures:
        return
    report = Path(report_dir) / f"exposure_backfill_failures_{suffix}.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["document_id", "source_file", "reason"])
        writer.writerows(failures)
    print(f"{len(failures)} documents not backfilled; see {report}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source",
        action="append",
        help="Folder of transcript XMLs or a zip of them; repeat for several",
    )
    source.add_argument(
        "--from-db",
        action="store_true",
        help="Read each call's latest published transcript from transcript_files",
    )
    parser.add_argument(
        "--sets", nargs="+", help="Only these keyword sets (registered in keyword_sets if new)"
    )
    parser.add_argument(
        "--years", type=int, nargs="+", help="Only documents with these documents.year values"
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--batch-size", type=int, default=100, help="Documents per transaction")
    parser.add_argument("--limit", type=int, help="Process at most this many documents (for a trial run)")
    parser.add_argument("--dry-run", action="store_true", help="Report what would run; write nothing")
    parser.add_argument("--report-dir", default=str(config.RESULTS_DIR))
    args = parser.parse_args()

    database_url = config.database_url()
    with psycopg.connect(database_url) as conn:
        # A dry run rolls back, so a new --sets name is counted but not registered
        with conn.transaction(force_rollback=args.dry_run):
            missing = _load_missing(conn, args.years, args.sets)
            stored = (
                {name for name, _ in latest_transcript_names(conn, with_document=True)}
                if args.from_db
                else None
            )

    todo, not_found = [], []
    if args.from_db:
        for doc in missing:
            if doc["source_file"] in stored:
                todo.append({**doc, "location": ("db", doc["source_file"], None)})
            else:
                not_found.append((doc["document_id"], doc["source_file"], "no published transcript"))
    else:
        print(f"Indexing transcripts in {len(args.source)} source(s)...")
        index = index_sources(args.source)
        for doc in missing:
            candidates = index.get(doc["source_file"])
            if not candidates:
                not_found.append((doc["document_id"], doc["source_file"], "transcript not found in sources"))
                continue
            location, problem = resolve_location(doc, candidates)
            if location is None:
                not_found.append((doc["document_id"], doc["source_file"], problem))
            else:
                todo.append({**doc, "location": location})
    # Keep each archive's members together and in order so reads stay sequential
    todo.sort(key=lambda d: d["location"])
    if args.limit:
        todo = todo[: args.limit]

    pairs = sum(len(d["keyword_sets"]) for d in todo)
    print(
        f"{len(missing)} documents missing runs, {len(todo)} to process ({pairs} runs), "
        f"{len(not_found)} with no usable transcript in the sources"
    )
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.dry_run:
        _write_failures(not_found, args.report_dir, f"dryrun_{run_timestamp}")
        return

    with psycopg.connect(database_url) as conn:
        run_id = start_run(conn, "backfill", run_settings(args.sets, args.from_db, args.source, args.years))
    print(f"Recording this run as pipeline_runs id {run_id}")

    ensure_nltk_data(("punkt_tab",))  # before the workers, which would race to download it
    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    totals = defaultdict(int)
    failures = list(not_found)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(database_url,),
    ) as pool:
        futures = {
            pool.submit(process_batch, batch, run_timestamp, None, None, run_id): batch for batch in batches
        }
        with tqdm(total=len(todo), unit="doc") as progress:
            for future in as_completed(futures):
                batch = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # the batch's transaction was rolled back
                    failures.extend(
                        (d["document_id"], d["source_file"], f"batch failed: {e!r}") for d in batch
                    )
                else:
                    for key in ("runs_written", "runs_skipped", "matches_written"):
                        totals[key] += result[key]
                    failures.extend(result["failures"])
                progress.update(len(batch))

    print(
        f"Wrote {totals['runs_written']} runs and {totals['matches_written']} matches; "
        f"{totals['runs_skipped']} runs already existed"
    )
    _write_failures(failures, args.report_dir, run_timestamp)


if __name__ == "__main__":
    main()
