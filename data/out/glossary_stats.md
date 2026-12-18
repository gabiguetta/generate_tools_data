# Glossary data statistics

| Metric | v1_glossary_train.polished.jsonl | v2_glossary_train.polished.jsonl |
|---|---|---|
| Rows | 4000 | 4000 |
| User turns with ≥2 tool steps | 6.6% | 35.5% |
| User turns with ≥3 tool steps | 0.0% | 7.7% |
| Rows with a call argument taken from an earlier tool result | 0.0% | 14.7% |
| Empty results followed by another call | 0.0% | 64.2% |
| Search responses with ≥2 results | 0.0% | 69.0% |
| Gold result at rank ≠ 1 | n/a | 40.2% |
| Info questions with no call under required search | n/a | 0 / 1524 |
| Internal-term questions with no call | n/a | 0 / 3022 |
| Abstentions with a relevant result never read | n/a | 0 / 557 |
| Paired system-prompt samples (pairs) | n/a | 308 |
| Max identical trajectory count | 19 | 8 |
| Max rows looking up one term | 120 (لجنة الثلاثاء) | 60 (لجنة الثلاثاء) |
| Tool calls valid against their schema | 100.0% | 100.0% |
| Answers with a number not in the tool results or user text | 0 / 3622 | 0 / 3174 |
| Rows polished / missing the flag | 3811 / 189 | 3806 / 0 |

## Subsets

| | v1_glossary_train.polished.jsonl | v2_glossary_train.polished.jsonl |
|---|---|---|
| chain | 0 (0.0%) | 302 (7.5%) |
| exact_reform | 0 (0.0%) | 272 (6.8%) |
| general_search | 0 (0.0%) | 616 (15.4%) |
| hit_single | 866 (21.6%) | 545 (13.6%) |
| internal_hit | 465 (11.6%) | 250 (6.2%) |
| list_domain | 193 (4.8%) | 133 (3.3%) |
| miss | 502 (12.6%) | 464 (11.6%) |
| multi_turn | 499 (12.5%) | 336 (8.4%) |
| no_call | 378 (9.4%) | 362 (9.1%) |
| parallel | 479 (12.0%) | 323 (8.1%) |
| retry | 298 (7.5%) | 144 (3.6%) |
| translate | 320 (8.0%) | 253 (6.3%) |

## Language of the first user message

| | v1_glossary_train.polished.jsonl | v2_glossary_train.polished.jsonl |
|---|---|---|
| ar | 1707 (42.7%) | 1599 (40.0%) |
| en | 426 (10.7%) | 522 (13.1%) |
| he | 1867 (46.7%) | 1879 (47.0%) |

## Behaviours (rows)

| | v1_glossary_train.polished.jsonl | v2_glossary_train.polished.jsonl |
|---|---|---|
| abstain_after_retry | 0 (0.0%) | 401 (10.0%) |
| chain | 0 (0.0%) | 302 (7.5%) |
| fetch | 0 (0.0%) | 393 (9.8%) |
| labelled_fallback | 0 (0.0%) | 156 (3.9%) |
| rank_gt1 | 0 (0.0%) | 617 (15.4%) |
| search_first | 0 (0.0%) | 308 (7.7%) |
| self_reformulate | 0 (0.0%) | 886 (22.1%) |
| suggestion_retry | 0 (0.0%) | 144 (3.6%) |

## Policy × question type

**v2_glossary_train.polished.jsonl**

| policy | general | internal | no_call |
|---|---|---|---|
| optional | 308 | 1806 | 208 |
| required | 308 | 1216 | 154 |

