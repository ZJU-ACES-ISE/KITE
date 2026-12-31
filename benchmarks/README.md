# Defects4J targets

| Project | Cases | Target methods |
| --- | ---: | ---: |
| Cli | 25 | 27 |
| Compress | 36 | 42 |
| Csv | 12 | 13 |
| JacksonDatabind | 67 | 86 |
| Jsoup | 62 | 73 |
| **Total** | **202** | **241** |

- [`defects4j.jsonl`](defects4j.jsonl) contains one target per line. Save a line as a JSON file for [`run.py generate --target`](../docs/usage.md#generate-tests).
- [`defects4j_records.jsonl`](defects4j_records.jsonl) maps each `instance_id` to the fixed and buggy revisions.
- [`manifest.json`](manifest.json) lists file checksums and row counts.

Run `python reproduce.py check` to validate the files and target IDs. Use `--instance` to select a case and `--method` to narrow it to a single `method_target_id` in a [batch run](../docs/reproduction.md#run-an-evaluation).
