# KITE knowledge base

Run `python run.py check` to verify the [checksums](manifest.json), row counts and links between the six JSONL files.

| File | Rows | Contents |
| --- | ---: | --- |
| [`sources.jsonl`](sources.jsonl) | 2,069 | Source records keyed by `instance_id` |
| [`mechanisms.jsonl`](mechanisms.jsonl) | 1,325 | Bug mechanisms keyed by `skill_id`, with `evidence_unit_ids` |
| [`ast_bug_units.jsonl`](ast_bug_units.jsonl) | 1,686 | Changes keyed by `unit_id` and linked to `source_instance_id` |
| [`enriched_units.jsonl`](enriched_units.jsonl) | 1,686 | Code context and representations for each unit |
| [`units_forest.jsonl`](units_forest.jsonl) | 1,686 | Structural forests linked to mechanisms by `skill_id` |
| [`unit_structure_index.jsonl`](unit_structure_index.jsonl) | 1,686 | Searchable signatures, locations and project metadata |

The four unit tables share the same `unit_id` values. `run.py recall` searches the structural index. For Defects4J, the default [KITE router](../agent/injector/skill_router.py) excludes units from the target project before ranking. A mechanism remains eligible if it has evidence from another project. Its stored summary stays unchanged.

## Rebuild the structural index

```sh
python units_library/build_unit_structure_index.py --units-forest knowledge_base/units_forest.jsonl --ast-bug-units knowledge_base/ast_bug_units.jsonl --enriched-units knowledge_base/enriched_units.jsonl --output-dir output/rebuilt
```

To construct a new library, the [build pipeline](../skill_library_v2/build_offline_skill_library.py) requires [configuration](../skill_library_v2/config.json), historical inputs, source checkouts, model access and review.

## Provenance

| Source dataset | Records | Retained units |
| --- | ---: | ---: |
| `bugsjar` | 1,082 | 1,175 |
| `defects4j` | 549 | 29 |
| `gitbug-java` | 199 | 184 |
| `ghrb` | 133 | 196 |
| `bears` | 106 | 102 |
| **Total** | **2,069** | **1,686** |

Join `source_instance_id` to `sources.jsonl` on `instance_id` for the upstream project and available revisions. Source fragments remain subject to their upstream project terms.
