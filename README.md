# Tool-use SFT data for Qwen3 (Hermes format)

On the air-gapped machine, start with `AIRGAP_README.md`: what every file is for and the steps to train, add your dictionary and evaluate.

## Outputs (`data/out/`)

| File | Rows | What |
|---|---|---|
| `toucan_sft_qwen.jsonl` | 117,631 | Toucan-1.5M `SFT` subset, converted. 1,656 rows dropped (see `.stats.json`). |
| `toucan_sft_qwen.rebalanced.jsonl` | 86,227 | The same, rebalanced for search-first behaviour: no-call rows cut from 34% to 10%, and 15,727 tool-calling rows given a "use the tools before answering" system prompt. **Train on this one.** |
| `glossary_train.jsonl` | 4,000 | Synthetic Hebrew/Arabic/English glossary, internal-dictionary and knowledge-base tool use (generator v2, see below). |
| `glossary_train.polished.jsonl` | 4,000 | Same rows; 3,806 answers rewritten by gpt-6-luna and checked, the rest kept as templates (`"polished": false`). **Train on this one.** |
| `glossary_eval.jsonl` | 300 | Same generator, with held-out entries, articles and tool names. Don't train on it. |
| `glossary_stats.md` | | `scripts/glossary_stats.py` report: the previous glossary set next to the new one. |

Row format (all files):

```json
{"id": "...", "source": "toucan-sft", "subset": "multi-turn",
 "tools": "[{\"type\": \"function\", \"function\": {...}}]",
 "messages": [
   {"role": "user", "content": "..."},
   {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "...", "arguments": "{\"city\": \"Haifa\"}"}}]},
   {"role": "tool", "content": "..."},
   {"role": "assistant", "content": "..."}]}
```

`tools` and `arguments` are JSON strings on purpose. HF `datasets` would otherwise force all
tool schemas into one Arrow schema, which rounds floats (checked: 196 of 4,286 sampled rows changed).
Qwen's template takes string `arguments` as they are. Parse `tools` before rendering:

```python
text = tok.apply_chat_template(row["messages"], tools=json.loads(row["tools"]), tokenize=False)
```

Use `--native` on either script to get plain objects instead.

## Scripts

- `scripts/convert_toucan.py IN_DIR OUT.jsonl`: Toucan SFT parquet to the format above. Drops rows whose
  call has malformed JSON arguments (880), calls a tool not in its list (764), contains template tags
  in its text (10), or doesn't end with an answer (2).
- `scripts/rebalance_toucan.py IN.jsonl OUT.jsonl [--no-call-frac 0.10] [--search-prompt-frac 0.2]`:
  downsamples Toucan's no-call rows and adds search-first system prompts (selection by a hash of the
  row id, so it is order-independent). Standard library only.
- `glossary/gen_glossary.py --out-dir DIR [--glossary FILE] [--n 4000] [--distractors toucan_sft_qwen.jsonl] [--config cfg.json]`:
  standard library only. Run it on the air-gapped machine with your real dictionary in the
  `seed_glossary.json` format. Every proportion is in `DEFAULT_CONFIG` and can be overridden with
  `--config`; the effective config is written to `glossary_config.json`. Entries listed in `EVAL_IDS` or
  marked `"eval": true` in the glossary file are held out of training. The tools themselves live in
  `glossary/glossary_tools.py` and the general-knowledge articles in `glossary/kb_facts.py`; the eval
  registry uses the same code, so training rows and live eval tools return identical results.
- `scripts/glossary_stats.py FILE [FILE2 ...] [--out report.md]`: multi-step share, arguments taken from
  tool results, empty results followed by another call, ranked-result share, gold rank, no-call under
  the required policy, abstentions with an unread relevant result, duplicate trajectories, term
  repetition, schema validity, policy × question-type crosstab and behaviour shares.
- `scripts/polish.py review|rewrite --model M [--base-url URL]`: standard library only, any OpenAI-compatible
  endpoint. `review` sends every template phrasing and glossary entry to an LLM editor (`data/out/review_luna.json`
  holds the gpt-6-luna review; 10 of its 18 findings were applied). `rewrite` rewrites only the final
  assistant answers, then checks each row by rules (same language, no new numbers, no tool mentions)
  and by a judge call. Rows that fail keep the template answers. On the air-gapped machine, point
  `--base-url` at the local vLLM server running Qwen3-32B.
- `scripts/render_check.py DATA.jsonl tokenizer_config.json`: renders rows with the Qwen3 template
  (jinja2 only) and checks the call/result counts and that no `\u` escaping appears inside calls.
  All glossary rows pass, and Toucan passes apart from one row whose text contains a literal `\u`.

## Execution-based eval (`eval/`)

`eval/harness.py` runs the model in an agent loop: it sends the question and tools, executes each
returned call against the real tool, feeds the result back, and scores every user turn. Standard library
plus optional `jsonschema`.

```
vllm serve CKPT --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
python eval/harness.py --tasks data/out/glossary_eval.jsonl --registry eval/registry_glossary.py \
    --model CKPT --base-url http://localhost:8000/v1 --out-dir eval/runs/CKPT [--judge-model M --judge-base-url URL]
```

- **Your tools:** write a registry module with `resolve(spec) -> callable | None` that calls the real
  tool (HTTP, MCP, DB). `registry_glossary.py` is the example; set `GLOSSARY_PATH` to your dictionary.
- **Tasks:** training-format rows are converted automatically, or write
  `{"id", "subset", "tools", "system", "turns": [{"user", "expected_steps", "reference_answer"}]}`.
  Expected calls carry a role (from `meta.call_roles` in training rows): `gold` must be made with the
  same required arguments; `search` (a free-text knowledge-base query) only needs the tool called;
  `probe` (a search that found nothing, e.g. a variant spelling before the canonical one) is optional.
  A turn whose calls are all probes is a miss: it passes when the first lookup matches and the model
  searched at least as many times as the reference before answering.
- **Judge:** sees the system prompt. Under a "search first / answer only from tools" prompt, any
  general explanation of a term that wasn't found is wrong; otherwise the labelled fallback applies.
- **Steps:** `--max-steps` (default 10) model calls per user turn; a 3-hop chain with snippet fetches needs 7.
- **Scores per turn:** called, call left as text (`<tool_call>` not parsed by the server), right tool,
  arguments valid against the schema, required arguments match, ran without error, correctly no call,
  answer language, and (with `--judge-model`) answer correctness. `task_success` requires all of them
  on every turn. Results are broken down by subset in `report.json`; every message is in `transcripts.jsonl`.
- **Reproducibility:** tool results are cached by (tool, arguments). Record once (`--tool-mode live`),
  then compare checkpoints with `--tool-mode replay`.
- **Check the setup first:** `--model reference` replays the expected answers and must score 1.0
  (it does on all 12 subsets of `glossary_eval.jsonl`, and all 512 live tool results match the stored ones).
- Hosted OpenAI models need `--temperature none --extra-body '{"reasoning_effort": "none"}'`, and reject
  tool names containing characters outside `[A-Za-z0-9_-]` (a few Toucan distractors).

## lm_eval-format runs (`eval/lm_format.py`)

lm_eval can't run multi-turn tool calling, so `eval/lm_format.py` runs these tasks itself but takes
lm_eval's flags and task YAMLs and writes lm_eval's files. Checked against a real lm_eval 0.4.13 run:
identical top-level, task, group and sample keys, and lm_eval's own `make_table` and file finders
read the output.

```
python eval/lm_format.py --model local-chat-completions \
    --model_args model=CKPT,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8 \
    --tasks glossary_tools --output_path results --log_samples \
    [--apply_chat_template path/to/tokenizer_config.json] [--judge_args model=M,base_url=URL] [--limit N]
```

- **Output:** `results/<model>/results_<date>.json` and `samples_<task>_<date>.jsonl`, the same
  folder your lm_eval runs for that model write to. `merge A.json B.json -o C.json` combines two results files into one.
- **Tasks:** YAMLs in `eval/tasks/glossary_tools/`: a `glossary_tools` group with one subtask per
  scenario, built from a shared `_default_template_yaml`. `--tasks list` shows them. To add your own
  tools, copy the folder, point `data_files` at your task file and `tool_registry` at your registry.
- **Samples:** one conversation per doc, one `gen_args_N` per model call. `arg_0` is the prompt
  (the chat-template text with `--apply_chat_template PATH`, otherwise the messages as JSON),
  `resps` are the replies in Hermes form, and `target` is the expected calls and reference answer per turn.
- **Metrics:** `task_success`, `call_parsed`, `right_tool`, `args_valid`, `args_match`, `exec_ok`,
  `no_call_correct`, `answer_lang`, plus `answer_judge` when `--judge_args` is given.
- **From Python:** `simple_evaluate(...)` returns lm_eval's results dict (with `samples`), and
  `save_results(...)` writes it. The dict can also go to lm_eval's own `EvaluationTracker`.
- **Checking the setup:** `--model reference` replays the gold answers and must score 1.0.

## Glossary scenarios

Each row offers 0–4 distractor tools (some sampled from Toucan's real MCP tools). Tool names,
argument names and language-code style vary, so the model reads the schema instead of memorizing one tool.

Each row has a **policy**. `required` rows (40%) carry a system prompt that demands searching before
any information question and answering only from tool results; `optional` rows carry one of the old
"use tools when needed" prompts or none. Glossary and internal-term questions always search under
both policies. `meta` records the policy, the question type, the behaviours shown, the role of every
call and the rank of each gold result.

Internal dictionaries return **ranked lists** of 3–5 entries (gold at rank 1 about half the time;
distractors share words with the query, e.g. other forms or committees). Half of them are
**exact-match** (stated in the tool description): a variant such as "המסלול הצהוב", "טופס-22" or
"مسار أصفر" returns nothing, and the model retries with the dictionary form. About 30% of searches return
**snippets with ids**, so the model has to fetch the right entry, often not the first, before answering.

| Scenario | Teaches |
|---|---|
| `hit_single`, `internal_hit` | Copy the term verbatim (including `"` in acronyms like מנכ"ל); choose the term and answer languages; send internal jargon to the internal dictionary when both tools are offered; pick the right entry from a ranked list and fetch it when only snippets come back. |
| `exact_reform` | An exact-match dictionary returns nothing for the user's form; rephrase to the dictionary form without being told how. |
| `chain` | A definition names another entry (a committee, a form, a phone line); extract it and look it up, 2–3 hops, with a short note of what was found and what is missing before each follow-up call. The extracted term never appears in the question. |
| `general_search` | A general-knowledge question (capitals, currencies, calendar facts) in two rows with the same tools: the `required` row searches the knowledge base and answers from the result (fetching the article when the snippet doesn't answer); the `optional` row answers directly. |
| `parallel` | Several lookups in one turn; a missing one gets a rephrased lookup of its own. |
| `miss` | One or two self-made rephrasings, then "not found". Under `required`, no explanation at all. Under `optional`, the labelled fallback: say the term isn't in the glossary first; for a term with an established general meaning (`GENERAL_MEANING`) then give a general explanation explicitly marked as not from the glossary; for an internal-sounding term (form numbers, code names, committees), don't guess. |
| `retry` | Read the tool's `suggestions` and call again with the suggested term. |
| `translate` | Find the equivalent term in another language. |
| `multi_turn` | A second term, a request to explain in another language (new call), or a thank-you (no call). |
| `no_call` | Tools are offered but the question doesn't need them, under either policy: greetings, arithmetic, sorting, translating or rewriting text the user gave. |
| `list_domain` | Use a different tool from the same family. |

The seed glossary has 34 internal entries (25 new: procedures, committees, forms and phone lines in
Hebrew and Arabic, cross-referenced by `refs`, with `chain_questions` for the chain scenario).
gpt-6-luna reviewed the new strings and entries (`data/out/review_luna_v2.json`); the fixes were applied.
`glossary/kb_facts.py` holds 24 countries and a leap-year article; 4 countries are eval-only.

## Mixing advice

- Train on `toucan_sft_qwen.rebalanced.jsonl` plus `glossary_train.polished.jsonl` (about 4.5% of the
  tool rows). Going much higher risks teaching the template phrasing of the unpolished rows.
- No term is looked up in more than 60 rows (`max_rows_per_term`; draws over the cap are skipped,
  which leaves every other row unchanged). With only 34 internal entries the cap trims internal-heavy
  scenarios (chains 511 → 302 rows; a cap of 40 would leave 197). More internal entries with `refs`
  let you lower it without losing chains.
- Replace or extend the seed glossary with real internal entries before generating the final set,
  and hold some of them out for evaluation.
- General Hebrew and Arabic instruction data is still needed separately (slide 16). This set only
  covers tool use.
