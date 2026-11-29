# The pipeline

Each step reads files or tables and writes files or tables. Steps run by hand, in this
order; nothing schedules them. Run any step with `uv run research <step> --help`.

```mermaid
flowchart LR
    xml[(Transcript XMLs<br/>data/private)] --> ingest
    xml --> backfill
    ingest[research ingest] --> docs[(companies<br/>documents)]
    docs --> backfill[research backfill]
    kw[config/keyword_sets.toml<br/>data/word_sets] --> backfill
    backfill --> exp[(exposure_runs<br/>keyword_matches)]
    docs -- db/queries/link_documents.sql --> linkA[research link route-a]
    lseg[(LSEG, CRSP stocknames)] --> linkA
    calls[(acquirer and host calls<br/>hand-picked list)] --> linkB
    linkB[research link route-b] --> linkA
    linkA -- db/loads/document_crsp_links.sql --> links[(document_crsp_links)]
    links -- db/queries/events.sql --> fetch[research returns fetch]
    wrds[(WRDS: CRSP, I/B/E/S)] --> fetch
    fetch --> compute[research returns compute]
    compute -- db/loads/document_event_returns.sql --> ret[(document_event_returns)]
    wrds --> mcap[research returns mcap] --> ret
    compute --> sue[research returns surprise] --> suecsv[earnings_surprise.csv]
```

| Step | Command | Reads | Writes | How the DB table was last filled |
|---|---|---|---|---|
| Store | `research transcripts load`, then `verify` | the vendor zips | `transcript_files` | `research transcripts load` on the six vendor zips (2002–2024), 2026-11-11; `verify` passed |
| Parse | `research ingest` | transcript XMLs | `companies`, `documents` | Oct 2026 migration from Supabase, plus fixes in `db/fixes/`; measures rerun from `transcript_files` 2026-11-15 (`pipeline_runs` 2); 2022–2024 calls added 2026-11-16 (run 3) |
| Match | `research backfill` | XMLs, `documents`, word lists | `exposure_runs`, `keyword_matches` | `research backfill`, 2026-10-17 (sets `risk`, `activeness`, before the Q&A parser fix); `risk_2026_11` and `activeness_2026_11` 2026-11-15 (run 1) and for the 2022–2024 calls 2026-11-16 (run 4) |
| Link | `research link route-b`, then `route-a` | route B: a list of calls on acquirer and broker-host company rows (see below); route A: the `db/queries/link_documents.sql` export, LSEG, CRSP stocknames | `proposed_links_all.csv` | loaded with `db/loads/document_crsp_links.sql`; 2022–2024 calls appended with `db/fixes/2026-11-16_links_and_returns_2022_2024.sql` |
| Returns | `research returns fetch`, `compute` | `db/queries/events.sql` export, WRDS | `event_returns.csv.gz` | loaded with `db/loads/document_event_returns.sql`; 2022–2024 calls appended with the same fix file |
| Size | `research returns mcap` | `event_returns.csv.gz`, WRDS | `mcap_pre.csv` | the same load script |
| Surprise | `research returns surprise` | `event_returns.csv.gz`, WRDS | `earnings_surprise.csv` | not in the DB |

Route B is only for company rows named after a later owner or a conference host,
whose calls are about other companies. Its `--calls` file (document_id, company_id,
company_name, call_date, event_title) was picked by hand on 2026-10-17, after the
company cleanup, and no saved query reproduces it. Do not pass it every document: route A
treats each document in `--route-b` as already linked and skips it.

## Database tables

| Table | Rows | One row per |
|---|---|---|
| `companies` | ~23k | company name and RIC as the vendor files it |
| `documents` | ~615k | transcript: metadata, word and sentence counts, readability, sentiment |
| `keyword_sets` | 4 | word list run against the corpus (`risk`, `activeness`, `risk_2026_11`, `activeness_2026_11`) |
| `exposure_runs` | ~2.2M | (document, keyword set): counts of matches and sentences |
| `keyword_matches` | ~88M | keyword hit, with the matched sentence; about 98% of the DB |
| `document_crsp_links` | ~413k | call linked to a CRSP security on the call date |
| `document_event_returns` | ~413k | linked call: day 0, window returns, market-model fit, `mcap_pre` |

| `transcript_files` | ~635k | raw vendor XML file revision, 2002–2024 (see below); 15 GB |
| `pipeline_runs` | one per run | `ingest` or `backfill` run: code, versions, model and word lists (see below) |

Two more tables, `company_cleanup_20261017` and `sentiment_recompute_20261017`, are audit
records of the October 2026 fixes in `db/fixes/`.

### `transcript_files`: the raw XMLs

A working copy of the vendor files, so recomputes and checks need no files on disk. The
zips stay the record of truth; the table can be rebuilt from them.

- **One row per file revision.** The vendor re-issues a call under the same file name
  with a later `lastUpdate` stamp: 17,481 calls have two or more revisions. Every
  revision is kept. A byte-identical second copy is not.
- **Everything the vendor sent is stored**, including stubs, files that are not
  well-formed XML, briefs (`story_type = 'brief'`, named `<id>_B.xml`) and the empty
  stubs that withdraw a call (`story_action = 'delete'`). Only macOS resource files,
  empty files and files that are not valid UTF-8 are left out.
- **What it holds:** 635,490 revisions of 617,821 file names. 459 are withdrawal stubs
  (440 calls exist only as a stub), 24 are briefs and 185 are marked Preliminary.
  109,908 calls in the view have no `documents` row yet: the 2022–2024 calls and about
  2,000 older ones that were never ingested.
- **`transcript_files_latest`** is the view to read: one row per call, the latest
  published transcript by `last_update` (ties go to the later year folder, then to the
  hash). `withdrawn_at` is set when the vendor pulled the call after that revision;
  nothing is excluded for it.
- **Append-only.** The pipeline and agent logins can insert and read. Only `postgres`
  can update or delete.
- **Name a revision by its `sha256`, not its `id`.** The hash is the same however the
  table is restored or rebuilt from the zips; the `id` is not guaranteed to be.
- **Backed up once per load**, not nightly (see `db/README.md`).
- `sha256` is the hash of the original file, and the stored text reproduces the file
  byte for byte. `research transcripts verify` checks both against the zips.

## Where the numbers come from

- `documents.num_words`, `num_sentences` and readability: the spoken text, that is every
  section except the participant lists (usually a Presentation and a Q&A) with speaker
  lines removed and the vendor's doubled escaping undone ("R&amp;amp;D" in the file is
  "R&D" in the text) (`research.pipelines.ingest.analyze_document`, text from
  `research.transcripts.parse.spoken_text`). Rows stored before 2026-11-11 used the whole
  XML body and are not recomputed yet (see [known_issues.md](known_issues.md)).
- `documents.sentiment`: a financial-news DistilRoBERTa model scores each sentence
  (+score positive, −score negative, 0 neutral), and the call's score is the mean over all
  its sentences. Stored rows from before the rerun scored the whole XML body and averaged
  the blocks between blank lines, so the header and participant lists carried most of the
  weight; the new scores are about five times as large and not comparable with them (see
  [known_issues.md](known_issues.md)).
- `lm_score`, `ml_score`: positive minus negative word counts over the call, from the
  repo's `LM_Positive.csv` / `LM_Negative.csv` and the Garcia ML unigram lists
  (`research.features.lexicon`). Words are matched exactly, with no stemming or stopword
  list. `ingest` always computes them; they need no model. Rows stored before the rerun
  used the older method described in [known_issues.md](known_issues.md).
  Both are sums, so they grow with call length. A transcript with no spoken text gets NULL
  for every score and readability measure, not 0.
- `lm_positive`, `lm_negative`, `ml_positive`, `ml_negative`: the two word counts behind
  each score (`lm_score = lm_positive - lm_negative`), so a flat call can be told from one
  with many positive and many negative words. NULL until the rerun writes the row.
- `event_type_id`, `event_type`: the vendor's event type from the file's `Event` tag
  (1, "Earnings Conference Call"). `ingest` fills them on every run, `--measures-only`
  included. NULL until the rerun writes the row.
- The Harvard IV-4 score (`hiv4_score`) is no longer computed (2026-11-11): it stemmed
  words, so in calls nearly half its hits were other words, and its general-English lists
  count words such as "cost" and "capital" as negative. Its columns are dropped at the
  rerun (`db/migrations/20261111_2000_drop_documents_hiv4.sql`).
- `lm_per_1000_words`, `ml_per_1000_words`: the two sums per
  1,000 words (`1000 * score / num_words`), the ones to compare across calls. They are
  virtual columns that Postgres computes on read; nothing writes them.
- `exposure_runs`, `keyword_matches`: the same spoken text
  (`research.transcripts.parse.load_document`), direct matching.
- Which run made a row: `documents.measures_run_id` (counts, readability, LM and ML),
  `documents.sentiment_run_id` (the transformer score) and `exposure_runs.pipeline_run_id`
  point at `pipeline_runs`. That row records the git commit and a hash of the code, the
  package versions, the sentiment model and its revision, and every word list with its
  SHA-256. All three are NULL for rows written before 2026-11-11; `pipeline_runs` is
  append-only.

## Rerunning a step

- New transcripts: `research ingest --from-db --years <years>` makes `documents` rows for
  calls in `transcript_files` that have none, then `research backfill` for every keyword set.
- Recomputing the text measures of existing calls: `research ingest --from-db
  --measures-only` (add `--sentiment` for the model scores). It reads the latest published
  revision and changes only the measure columns and the event type, never company, year,
  title, date or city.
- With sentiment on a GPU, add `--device 0 --workers 8`: worker processes read, parse and
  tokenize, and one process runs the transformer on the GPU in large batches (see
  [setup.md](setup.md) for the GPU environment). More processes each holding the model on
  one GPU, or `--threads`, do not speed sentiment up. A GPU run records its batching, so
  `--resume` never continues a CPU run with the GPU or the other way round.
- A run that was cut short: give the same command again with `--resume`. It continues the
  latest run made with the same code, package versions and options, writes under that
  run's id and skips the calls the run already wrote. If the code or an option changed
  there is no such run, and a new one starts from the beginning. `backfill` needs no
  flag: it only ever writes the runs that are missing.
- A new keyword set: add it to `config/keyword_sets.toml`, then `research backfill --sets
  <name>`, which registers its `keyword_sets` row. Don't change the options of a set that
  already has runs; add a new set. A set with `inflect = true` matches
  `data/word_sets/generated/<set>.csv`, its list plus plural and verb forms. Backfill
  rebuilds that file when the base list, `never_add` or `unknown_words` changed, and stops
  instead if the set already has runs; commit the rebuilt file.
- Redoing the exposures (new code or word lists): add versioned sets, such as
  `risk_2026_11`, and run `research backfill --from-db --sets risk_2026_11 ...`. Backfill
  never replaces an existing run, so the old sets stay until they are dropped, which is a
  DB change that needs approval.
- New links or returns: run the step, then the matching `db/loads/` script. Both load
  scripts expect empty tables; replacing rows is a DB change that needs approval.
