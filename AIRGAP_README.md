# Using this folder on the air-gapped machine

This folder holds tool-use SFT data for Qwen3-32B in Qwen's own message format, the code that
generated it, and an evaluation that actually runs the tools. `README.md` has the full technical
details. This file says what each file is for and what to do with it here.

Nothing here needs internet access. The only secret was the OpenAI key file (`.openai_key`),
which was not copied and isn't needed. Every script that calls a model takes `--base-url`, so point
it at a local vLLM server.

## Files not in the git repository

GitHub rejects files over 100 MB, so the Toucan files aren't in the repository. Copy them from the
machine that built them, or rebuild them on a machine with internet access:

- `data/out/toucan_sft_qwen.rebalanced.jsonl` (1.1 GB): **needed for training.**
- `data/out/toucan_sft_qwen.jsonl` (1.3 GB) and `data/raw/toucan/*.parquet`: only for rebuilding.

To rebuild: download the three `SFT/train-0000N-of-00003.parquet` files of the Hugging Face dataset
`Agent-Ark/Toucan-1.5M` into `data/raw/toucan/`, then run
`python scripts/convert_toucan.py data/raw/toucan data/out/toucan_sft_qwen.jsonl` and
`python scripts/rebalance_toucan.py data/out/toucan_sft_qwen.jsonl data/out/toucan_sft_qwen.rebalanced.jsonl`.
The defaults reproduce the same 86,227 rows.

`tools.html` (the slide deck) and the API key file are also left out.

## Python requirements

| Script | Needs |
|---|---|
| `glossary/*.py`, `scripts/polish.py`, `scripts/rebalance_toucan.py`, `scripts/glossary_stats.py`, `eval/harness.py` | Standard library only (`jsonschema` optional for the eval) |
| `scripts/render_check.py` | `jinja2` |
| `eval/lm_format.py` | `pyyaml` (comes with lm_eval), `jinja2` with `--apply_chat_template` |
| `scripts/convert_toucan.py` | `pyarrow` (only to rebuild Toucan from the parquet files) |

## Every file, and what to do with it

### Training data (`data/out/`)

| File | What it is | Do |
|---|---|---|
| `toucan_sft_qwen.rebalanced.jsonl` (86,227 rows) | Toucan tool-use conversations, English, real MCP tools. Rows that answer without calling a tool were cut to 10%, and some rows got a "use the tools first" system prompt. | **Train on it.** |
| `glossary_train.polished.jsonl` (4,000 rows) | Synthetic Hebrew/Arabic/English glossary, internal-dictionary and knowledge-base tool use. Final answers were rewritten by an LLM and checked; 194 rows kept template answers (`"polished": false`). | **Train on it**, or replace it with your own regenerated version (see below). |
| `toucan_sft_qwen.jsonl` (117,631 rows) | Toucan before rebalancing. | Don't train on it. Use it only to rebalance again with other settings. |
| `glossary_train.jsonl` | The same 4,000 glossary rows before polishing. | Don't train on it (duplicates the polished file). It's only the input to `polish.py`. |
| `glossary_train.polished.jsonl.cache.jsonl` | Polishing cache, keyed by row id and content. | Leave it next to the polished file; `polish.py` reuses rows that didn't change. |

### Eval data (`data/out/`)

| File | What it is | Do |
|---|---|---|
| `glossary_eval.jsonl` (300 rows) | Glossary tasks built from held-out entries, articles and tool names. | **Evaluate on it, never train on it.** |
| `glossary_config.json` | The generator settings used for the data, including the ranking of tool results. | Set `GLOSSARY_CONFIG` to it if you ever change the ranking settings. |

### Reports (read only)

| File | What it is |
|---|---|
| `data/out/glossary_stats.md` | Behaviour statistics of the glossary set (multi-step share, empty results followed by another call, and so on). |
| `data/out/*.stats.json` | Rows kept and dropped by the Toucan conversion and rebalancing. |
| `data/out/review_luna.json`, `review_luna_v2.json` | Language reviews of the Hebrew and Arabic templates and glossary; the fixes are already applied. |
| `eval/runs/` | Example eval outputs: a reference replay (scores 1.0) and a gpt-6-luna baseline. Useful to see the output format; not needed to run anything. |

### Code

| Path | What it does |
|---|---|
| `glossary/seed_glossary.json` | The glossary the data was generated from: 58 entries, 34 of them made-up internal terms. |
| `glossary/gen_glossary.py` | Turns a glossary file into training and eval conversations. Calls no model. |
| `glossary/glossary_tools.py`, `glossary/kb_facts.py` | The tool implementations and knowledge-base articles. Shared by the generator and the eval, so both return identical tool results. |
| `scripts/polish.py` | Rewrites final answers with an LLM and checks them (optional). |
| `scripts/render_check.py` | Renders rows with a chat template and checks the tool-call structure. |
| `scripts/glossary_stats.py` | Produces the statistics report. |
| `scripts/rebalance_toucan.py`, `scripts/convert_toucan.py` | Rebuild the Toucan files (already done). |
| `eval/harness.py`, `eval/registry_glossary.py` | Execution-based eval: runs the model, executes its tool calls, scores each turn. |
| `eval/lm_format.py`, `eval/tasks/glossary_tools/` | The same eval with lm_eval's flags, task YAMLs and output files. |

### Other

| Path | What it is | Do |
|---|---|---|
| `data/raw/toucan/*.parquet` | The original Toucan download. | Keep only if you want to rebuild Toucan. |
| `data/raw/qwen3_template/tokenizer_config.json` | Stock Qwen3 chat template. | Only for `render_check.py`; you can point it at your own template instead. |
| `tools.html` | The slide deck the project follows (not in the git repository). | Reference. |
| `.claude/settings.json` | Claude Code permissions used while building this (very permissive). | Review before using Claude Code here, or delete. |

## Task 1: train with the data as it is

1. Use `toucan_sft_qwen.rebalanced.jsonl` and `glossary_train.polished.jsonl`.
2. In each row, `tools` and each call's `arguments` are JSON strings. Parse `tools` before
   rendering:
   ```python
   text = tok.apply_chat_template(row["messages"], tools=json.loads(row["tools"]), tokenize=False)
   ```
3. With your own chat template, check that it prints string `arguments` as they are. A template
   that always applies `| tojson` encodes them twice. Either fix the template or parse `arguments`
   into objects first. To check, render a few rows:
   ```
   python scripts/render_check.py data/out/glossary_train.polished.jsonl YOUR/tokenizer_config.json --show 2
   ```
4. Add your general Hebrew and Arabic instruction data (no tools) separately; this folder covers
   tool use only.

## Task 2: add your internal dictionary

1. Copy `glossary/seed_glossary.json` to a new file and append your entries in the same format:
   ```json
   {"id": "int-my-term", "domain": "hr", "internal": true,
    "term": {"he": "..."}, "variants": {"he": ["...", "..."]},
    "definition": {"he": "..."},
    "refs": ["int-other-term"],
    "chain_questions": {"he": ["..."]},
    "eval": true}
   ```
   - `variants`: forms users really type (with ה or ال, without gershayim, numbers in words, hyphens).
   - `refs` and `chain_questions` (optional): when a definition names another entry, put that
     entry's term in quotes exactly as written, list its id in `refs`, and give questions that need
     both entries but don't name the second one.
   - `"eval": true` holds the entry out of training. Hold out roughly 10–20% of your entries.
   - Keep the seed entries: they supply the general and cross-language cases.
2. Generate into a new folder, so the original outputs stay:
   ```
   python glossary/gen_glossary.py --glossary my_glossary.json --out-dir data/out_internal \
       --distractors data/out/toucan_sft_qwen.rebalanced.jsonl [--n 6000]
   ```
   No term appears in more than 60 rows, so with many more entries you can raise `--n`.
3. Optionally polish the answers with a local model. Serve it with the reasoning parser so the
   thinking text doesn't reach the script:
   ```
   vllm serve Qwen/Qwen3-32B --served-model-name qwen3-32b --reasoning-parser qwen3
   python scripts/polish.py rewrite --model qwen3-32b --base-url http://localhost:8000/v1 \
       --inp data/out_internal/glossary_train.jsonl --out data/out_internal/glossary_train.polished.jsonl
   ```
   Rows that fail the checks keep their template answers. Skipping this step is fine.
4. Check the result:
   ```
   python scripts/render_check.py data/out_internal/glossary_train.polished.jsonl data/raw/qwen3_template/tokenizer_config.json --check 100000
   python scripts/glossary_stats.py data/out_internal/glossary_train.polished.jsonl --out data/out_internal/stats.md
   ```
5. Train on `toucan_sft_qwen.rebalanced.jsonl` plus the new polished file. **Replace** the old
   glossary file rather than adding both, and keep the glossary set at roughly 3–6% of the tool rows.

## Task 3: evaluate

1. Serve the checkpoint with tool parsing:
   ```
   vllm serve CKPT --served-model-name ckpt --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
   ```
2. Check the setup once; it must score 1.0:
   ```
   python eval/harness.py --tasks data/out/glossary_eval.jsonl --registry eval/registry_glossary.py \
       --model reference --out-dir eval/runs/reference_check
   ```
3. Run the model. Optionally add a judge (for example the stock Qwen3-32B):
   ```
   python eval/harness.py --tasks data/out/glossary_eval.jsonl --registry eval/registry_glossary.py \
       --model ckpt --base-url http://localhost:8000/v1 --out-dir eval/runs/ckpt \
       [--judge-model qwen3-32b --judge-base-url http://localhost:8001/v1]
   ```
   Results are in `eval/runs/ckpt/report.json`, every conversation in `transcripts.jsonl`.
   Run the stock Qwen3-32B the same way as the reference ceiling.
4. To get lm_eval-style files instead (`results_*.json` and `samples_*.jsonl`):
   ```
   python eval/lm_format.py --model local-chat-completions \
       --model_args model=ckpt,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8 \
       --tasks glossary_tools --output_path results --log_samples
   ```
5. With your internal dictionary (Task 2): pass `--tasks data/out_internal/glossary_eval.jsonl`,
   set `GLOSSARY_PATH=my_glossary.json` so the tools answer from your dictionary, and pass
   `--cache eval/tool_cache_internal.jsonl`. Tool results are cached by tool name and arguments
   (default `eval/tool_cache.jsonl`), so a cache built with one glossary must not be reused with
   another. For lm_format, copy `eval/tasks/glossary_tools/` and point its `data_files` at the new
   eval file.
6. To evaluate your real internal tools, write a registry module like `eval/registry_glossary.py`
   whose `resolve(spec)` returns a function that calls the real tool, and write tasks in the same
   row format (`README.md`, "Execution-based eval").

Keep BFCL v4 for general tool-calling skill; this eval covers the glossary tools.
