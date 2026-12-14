# Course experiment data protocol

Run `python scripts/prepare_data.py --dataset all` from the project directory.
For a quick software check, use `--dataset toy`; toy scores are not experiment results.

The transfer/share archive excludes datasets. `--dataset all` recreates both datasets
on the destination computer using their official HTTPS sources.

The `Grocery_and_Gourmet_Food` CSV files are upstream 5-core data. Missing train/dev/test
files are downloaded from the fixed ReChorus commit
`c164ec4303cc20ddcfbd1b57de366a481811d1e5`. Each source is checked against its known
SHA-256 before a temporary download becomes the final CSV. Existing files are checked
without being overwritten; a hash mismatch is an error, not an automatic replacement.
Downloaded files must match the original LF-byte hashes. Existing Git checkouts may
also match the known Windows CRLF-byte hashes; both exact forms are recorded.
Preparation writes a provenance manifest after validation.
Their split is per-user leave-one-out (last event for test, preceding event for validation).

MovieLens-1M is downloaded over HTTPS from GroupLens. The script reads only the exact
`ml-1m/ratings.dat` archive member without extracting paths. It follows the upstream
MovieLens notebook: positive ratings are at least 4, positive-count 5-core filtering is
iterated, calendar-day span cutoffs are `int(max_day * 0.8)` and `int(max_day * 0.9)`, and
heldout users/items absent from training are removed. These are time-span cutoffs, not
80/10/10 proportions of interaction counts. UTC day boundaries replace the notebook's
implicit host-local timezone so Windows and Linux produce the same output. The source
archive and ratings SHA-256, retained statistics, cutoffs, and ID maps are saved locally.
The original MovieLens usage conditions are preserved verbatim as `SOURCE_README.txt`.
Keep raw and derived data out of redistributed code archives; recipients obtain their
own copy through the preparation script. Both downloaders verify HTTPS certificates;
Windows can fall back to system curl's certificate store without disabling verification.

Each dataset's `manifest.json` records source hashes, split statistics, ID coverage, and
empty-history exclusions. Actual processed counts take precedence over old notebook
outputs. Source and course processing are distinct: sampled negatives and context fields
are not used by the course experiments.

CourseSeqReader reads only `user_id`, `item_id`, and `time`. IDs start at 1 and item IDs
are contiguous. Events are ordered by timestamp, split priority train/dev/test, and
original row position. Duplicate event triples remain separate events with distinct
positions. Chronological reversal between a user's splits is rejected. Histories contain
only preceding events; the first event has no history and is excluded with a recorded
count. Input sequences keep the latest `history_max` events and right-pad with zero.

Validation/test batches also carry the complete preceding history for full-catalog
candidate filtering. Only already observed items are filtered; the current target is
retained even when repeated. Future validation/test labels must not filter candidates.
Under MovieLens's global split, evaluation is rolling: earlier validation/test events
can enter later-event histories after they have occurred. All compared models share
these same examples, histories, catalog, and evaluation rules.
