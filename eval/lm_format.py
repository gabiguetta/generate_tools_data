"""Run the multi-turn tool-use tasks and write the results in lm_eval's format.

lm_eval cannot run tasks where the model calls tools over several turns, so these tasks run here,
with the same CLI flags, task YAML layout and output files as lm_eval 0.4.x:

  python eval/lm_format.py --model local-chat-completions \
      --model_args model=CKPT,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8 \
      --tasks glossary_tools --include_path eval/tasks --output_path results --log_samples

writes, next to your lm_eval runs for the same model:

  results/<model_name_sanitized>/results_<date>.json              (lm_eval EvalResults)
  results/<model_name_sanitized>/samples_<task>_<date>.jsonl      (one SampleResult per doc)

Matches lm_eval 0.4.13 (checked against a real lm_eval run): the same top-level keys,
"metric,filter" metric keys, "N/A" stderr below two samples, group entries with sample_count,
task_hashes, file names and directory layout. Differences, all deliberate:
  * One doc is one conversation. Each model call is one request, so a sample has gen_args_0..N:
    arg_0 is the conversation sent (the chat-template text with --apply_chat_template PATH,
    otherwise the messages as JSON, like lm_eval's chat-completions models), arg_1 the generation
    kwargs (plus the tools when they are not already in the rendered prompt).
  * resps are the model's replies written in Hermes form (<think>, text, <tool_call> blocks).
  * target is JSON: per user turn, the expected tool-call steps and the reference answer.
  * Group scores weight each subtask by the number of docs that have the metric, not by the task's
    doc count (lm_eval's known over-weighting when a metric is absent from some docs).

Models: local-chat-completions / openai-chat-completions (model, base_url, num_concurrent,
max_retries; key from $OPENAI_API_KEY or api_key_file=PATH), or "reference", which replays the
gold answers and must score 1.0 on every metric.
Python API: simple_evaluate(...) returns the EvalResults dict (with "samples"); save_results(...)
writes it. Both are usable from a system that drives lm_eval, or pass the dict to lm_eval's own
EvaluationTracker. `python eval/lm_format.py merge A.json B.json -o C.json` folds one results file
into another, for a single results file per model.
"""
import argparse
import argparse as _ap
import concurrent.futures as cf
import copy
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402

FILTER = "none"


def hash_string(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sanitize_model_name(name):
    return re.sub(r"[\"<>:/|\\?*\[\]]+", "__", name)


def parse_args_string(s):
    """lm_eval's simple_parse_args_string: 'a=1,b=x' -> {'a': 1, 'b': 'x'}."""
    out = {}
    for part in [p for p in (s or "").split(",") if p.strip()]:
        k, _, v = part.partition("=")
        v = v.strip()
        if v.lower() in ("true", "false"):
            out[k.strip()] = v.lower() == "true"
            continue
        for cast in (int, float):
            try:
                out[k.strip()] = cast(v)
                break
            except ValueError:
                pass
        else:
            out[k.strip()] = v
    return out


# ---------------------------------------------------------------- task YAMLs

def _load_yaml(path):
    import yaml  # PyYAML ships with lm_eval's dependencies

    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("!function", lambda loader, node: f"!function {loader.construct_scalar(node)}")
    cfg = yaml.load(open(path, encoding="utf-8"), Loader=Loader) or {}
    if "include" in cfg:
        base = _load_yaml(os.path.join(os.path.dirname(path), cfg.pop("include")))
        base.update(cfg)
        cfg = base
    return cfg


def discover(include_paths):
    tasks, groups = {}, {}
    for root in include_paths:
        for d, _, files in os.walk(root):
            for f in sorted(files):
                if not f.endswith(".yaml"):
                    continue
                path = os.path.join(d, f)
                cfg = _load_yaml(path)
                if "group" in cfg and isinstance(cfg.get("task"), list):
                    groups[cfg["group"]] = (cfg, path)
                elif "task" in cfg and cfg.get("output_type") == "multi_turn_tool_use":
                    tasks[cfg["task"]] = (cfg, path)
    return tasks, groups


def load_docs(cfg, path):
    if cfg.get("dataset_path") != "json":
        raise ValueError(f"{cfg['task']}: only dataset_path: json is supported")
    files = cfg["dataset_kwargs"]["data_files"][cfg.get("test_split", "test")]
    files = files if isinstance(files, list) else [files]
    docs = []
    for f in files:
        f = f if os.path.isabs(f) else os.path.normpath(os.path.join(os.path.dirname(path), f))
        docs += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    flt = cfg.get("process_docs_filter") or {}
    return [d for d in docs if all(d.get(k) == v for k, v in flt.items())]


def dump_config(cfg, path):
    c = copy.deepcopy(cfg)
    dk = c["dataset_kwargs"]["data_files"]
    for split, f in dk.items():
        fs = f if isinstance(f, list) else [f]
        fs = [x if os.path.isabs(x) else os.path.normpath(os.path.join(os.path.dirname(path), x)) for x in fs]
        dk[split] = fs if isinstance(f, list) else fs[0]
    if c.get("tool_registry") and not os.path.isabs(c["tool_registry"]):
        c["tool_registry"] = os.path.normpath(os.path.join(os.path.dirname(path), c["tool_registry"]))
    c.setdefault("num_fewshot", 0)
    c.setdefault("repeats", 1)
    c.setdefault("metadata", {})["config_source"] = os.path.relpath(path)
    return c


# ---------------------------------------------------------------- models

def make_model_factory(model, model_args, body_kwargs):
    if model == "reference":
        return harness.ReferenceModel, 8
    if model not in ("local-chat-completions", "openai-chat-completions"):
        raise ValueError(f"unsupported --model {model}")
    base = model_args.get("base_url") or "https://api.openai.com/v1"
    base = re.sub(r"/chat/completions/?$", "", str(base))
    ns = _ap.Namespace(base_url=base, model=model_args["model"], temperature=None,
                       key_file=model_args.get("api_key_file"), extra_body=json.dumps(body_kwargs))
    shared = harness.Model(ns)
    return (lambda task: shared), int(model_args.get("num_concurrent", 1))


def make_judge(judge_args):
    if not judge_args:
        return None
    j = parse_args_string(judge_args)
    base = re.sub(r"/chat/completions/?$", "", str(j.get("base_url", "https://api.openai.com/v1")))
    extra = {k: v for k, v in j.items() if k not in ("model", "base_url", "api_key_file")}
    return harness.Model(_ap.Namespace(base_url=base, model=j["model"], temperature=None,
                                       key_file=j.get("api_key_file"), extra_body=json.dumps(extra)))


def load_chat_template(path):
    """A tokenizer_config.json (its chat_template) or a .jinja file -> (template source, render fn)."""
    if not path:
        return None, None
    src = (json.load(open(path, encoding="utf-8"))["chat_template"] if path.endswith(".json")
           else open(path, encoding="utf-8").read())
    if isinstance(src, list):  # tokenizer_config.json may hold named templates
        src = next(t["template"] for t in src if t.get("name") in ("default", "tool_use"))
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    # Same tojson as transformers: no ASCII escaping, so Hebrew and Arabic stay readable.
    env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string(src)
    return src, lambda messages, tools: tpl.render(messages=messages, tools=tools, add_generation_prompt=True)


# ---------------------------------------------------------------- one doc -> SampleResult

def reply_text(reply):
    """The model's reply in Hermes form, as it would have generated it."""
    parts = []
    reasoning = reply.get("reasoning_content") or reply.get("reasoning")
    if reasoning:
        parts.append(f"<think>\n{reasoning}\n</think>")
    if reply.get("content"):
        parts.append(reply["content"])
    for tc in reply.get("tool_calls") or []:
        args = tc["function"].get("arguments")
        try:
            args = harness.as_obj(args)
        except (json.JSONDecodeError, TypeError):
            pass
        parts.append("<tool_call>\n" + json.dumps({"name": tc["function"]["name"], "arguments": args},
                                                  ensure_ascii=False) + "\n</tool_call>")
    return "\n".join(parts)


def doc_metrics(out_turns, judged):
    call_t = [t["score"] for t in out_turns if t["score"]["expect_call"]]
    nocall_t = [t["score"] for t in out_turns if not t["score"]["expect_call"]]
    mean = lambda xs: float(sum(map(bool, xs)) / len(xs))  # noqa: E731
    m = {}
    if call_t:
        m["call_parsed"] = mean([s["called"] and not s["text_call"] for s in call_t])
        m["right_tool"] = mean([s["right_tool"] for s in call_t])
        m["args_valid"] = mean([s["args_valid"] for s in call_t])
        m["args_match"] = mean([s["calls_match"] for s in call_t])
        m["exec_ok"] = mean([s["exec_ok"] for s in call_t])
    if nocall_t:
        m["no_call_correct"] = mean([s["no_call_ok"] for s in nocall_t])
    scores = [t["score"] for t in out_turns]
    m["answer_lang"] = mean([s["lang_ok"] for s in scores])
    if judged:
        m["answer_judge"] = mean([s.get("judge") for s in scores])
    ok = all((s["calls_match"] and s["right_tool"] and s["exec_ok"] if s["expect_call"] else s["no_call_ok"])
             and s["answered"] and s["lang_ok"] and s.get("judge", True) for s in scores)
    m["task_success"] = float(ok)
    order = ["task_success", "call_parsed", "right_tool", "args_valid", "args_match", "exec_ok",
             "no_call_correct", "answer_lang", "answer_judge"]
    return {k: m[k] for k in order if k in m}


def build_sample(doc_id, doc, task, res, gen_kwargs, render):
    arguments = []
    for r in res["requests"]:
        if render:
            arguments.append([render(r["messages"], task["tools"]), dict(gen_kwargs)])
        else:
            arguments.append([json.dumps(r["messages"], ensure_ascii=False),
                              {**gen_kwargs, "tools": task["tools"], "tool_choice": "auto"}])
    resps = [[reply_text(r["reply"])] for r in res["requests"]]
    target = json.dumps([{"user": t["user"], "expected_steps": t["expected_steps"],
                          "reference_answer": t["reference_answer"]} for t in task["turns"]], ensure_ascii=False)
    metrics = doc_metrics(res["turns"], any("judge" in t["score"] for t in res["turns"]))
    return {
        "doc_id": doc_id, "doc": doc, "target": target,
        "arguments": arguments,  # list per request, as lm_eval keeps it in memory; turned into gen_args_N when saved
        "resps": resps, "filtered_resps": [x[0] for x in resps], "filter": FILTER,
        "metrics": list(metrics),
        "doc_hash": hash_string(json.dumps(doc, indent=2, ensure_ascii=False)),
        "prompt_hash": hash_string(arguments[0][0] if arguments else ""),
        "target_hash": hash_string(target),
        **metrics,
    }


# ---------------------------------------------------------------- aggregation (lm_eval formulas)

def mean_stderr(xs):
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))


def task_entry(name, alias, samples):
    raw = {}
    for s in samples:
        for k in s["metrics"]:
            raw.setdefault(k, []).append(s[k])
    entry = {"name": name, "alias": alias, "sample_len": max([len(v) for v in raw.values()] or [0])}
    for k, xs in raw.items():
        entry[f"{k},{FILTER}"] = sum(xs) / len(xs)
        entry[f"{k}_stderr,{FILTER}"] = mean_stderr(xs) if len(xs) > 1 else "N/A"
    return entry, {k: len(v) for k, v in raw.items()}


def group_entry(name, gcfg, subtasks, task_results, counts):
    entry = {"alias": gcfg.get("group_alias", name), "name": name,
             "sample_len": sum(task_results[t]["sample_len"] for t in subtasks)}
    sample_count = {}
    for agg in gcfg.get("aggregate_metric_list", []):
        m = agg["metric"]
        key = f"{m},{FILTER}"
        have = [t for t in subtasks if key in task_results[t]]
        if not have:
            continue
        sizes = [counts[t][m] if agg.get("weight_by_size", True) else 1 for t in have]
        n = [counts[t][m] for t in have]
        entry[key] = sum(task_results[t][key] * w for t, w in zip(have, sizes)) / sum(sizes)
        ses = [task_results[t][f"{m}_stderr,{FILTER}"] for t in have]
        if "N/A" in ses or sum(n) - len(n) <= 0:
            entry[f"{m}_stderr,{FILTER}"] = "N/A"
        else:  # lm_eval's pooled_sample_stderr
            var = sum((k - 1) * se ** 2 * k for k, se in zip(n, ses)) / (sum(n) - len(n))
            entry[f"{m}_stderr,{FILTER}"] = math.sqrt(var / sum(n))
        sample_count[key] = sum(n)
    entry["sample_count"] = sample_count
    return entry


# ---------------------------------------------------------------- evaluate

def simple_evaluate(model, model_args, tasks, include_path=None, limit=None, gen_kwargs=None,
                    system_instruction=None, apply_chat_template=None, judge_args=None,
                    tool_mode="cached", tool_cache=None, log_samples=True, verbose=True):
    """Like lm_eval.simple_evaluate, for multi_turn_tool_use tasks. Returns an EvalResults dict."""
    start = time.perf_counter()
    date = time.time()
    margs = parse_args_string(model_args) if isinstance(model_args, str) else dict(model_args or {})
    task_index, group_index = discover(include_path or [os.path.join(HERE, "tasks")])
    names = tasks.split(",") if isinstance(tasks, str) else list(tasks)
    req_groups = [n for n in names if n in group_index]
    req_tasks = []
    for n in names:
        subs = group_index[n][0]["task"] if n in group_index else [n]
        for t in subs:
            if t not in task_index:
                raise ValueError(f"unknown task {t}; known: {sorted(task_index) + sorted(group_index)}")
            if t not in req_tasks:
                req_tasks.append(t)

    cli_gen = parse_args_string(gen_kwargs) if isinstance(gen_kwargs, str) else dict(gen_kwargs or {})
    template_src, render = load_chat_template(apply_chat_template if isinstance(apply_chat_template, str) else None)
    judge = make_judge(judge_args)
    tool_cache = tool_cache or os.path.join(HERE, "tool_cache.jsonl")
    runners, out = {}, {k: {} for k in ("results", "configs", "versions", "n-shot", "higher_is_better", "n-samples", "samples")}
    counts = {}
    for tname in req_tasks:
        cfg, path = task_index[tname]
        dcfg = dump_config(cfg, path)
        gk = {**cfg.get("generation_kwargs", {}), **cli_gen}
        max_steps = int(gk.pop("max_steps_per_turn", 10))
        factory, workers = make_model_factory(model, margs, gk)
        reg = dcfg["tool_registry"]
        runners.setdefault(reg, harness.ToolRunner(reg, tool_cache, tool_mode))
        docs = load_docs(cfg, path)
        n = len(docs) if limit is None else (int(limit) if limit >= 1 else int(len(docs) * limit))
        docs = docs[:n]
        ns = _ap.Namespace(max_steps=max_steps)

        def one(i_doc):
            i, doc = i_doc
            task = harness.from_training_row(doc) if "messages" in doc else dict(doc, tools=harness.as_obj(doc["tools"]))
            try:
                res = harness.run_task(task, factory, runners[reg], ns, system_instruction)
                if judge:
                    for ref, o in zip(task["turns"], res["turns"]):
                        o["score"]["judge"], o["score"]["judge_reason"] = harness.judge_turn(judge, ref, o)
            except Exception as e:  # e.g. the server rejects a request: skip the doc, n-samples shows it
                print(f"{tname} doc {i} skipped: {str(e)[:300]}", file=sys.stderr)
                return None
            return build_sample(i, doc, task, res, gk, render)

        with cf.ThreadPoolExecutor(workers) as ex:
            samples = sorted([s for s in ex.map(one, enumerate(docs)) if s], key=lambda s: s["doc_id"])
        entry, counts[tname] = task_entry(tname, cfg.get("task_alias", tname), samples)
        out["results"][tname] = entry
        out["configs"][tname] = dcfg
        out["versions"][tname] = cfg.get("metadata", {}).get("version")
        out["n-shot"][tname] = cfg.get("num_fewshot", 0)
        out["higher_is_better"][tname] = {m["metric"]: m.get("higher_is_better", True) for m in cfg.get("metric_list", [])}
        out["n-samples"][tname] = {"original": len(load_docs(cfg, path)), "effective": len(samples)}
        out["samples"][tname] = samples
        if verbose:
            print(f"{tname}: {len(samples)} docs, task_success={entry.get('task_success,none')}", file=sys.stderr)

    groups, group_subtasks = {}, {}
    for g in req_groups:
        gcfg, _ = group_index[g]
        subs = [t for t in gcfg["task"] if t in out["results"]]
        groups[g] = group_entry(g, gcfg, subs, out["results"], counts)
        group_subtasks[g] = subs
        out["results"][g] = groups[g]
        out["versions"][g] = str(gcfg.get("metadata", {}).get("version"))
        out["n-shot"][g] = 0
        out["higher_is_better"][g] = {k: v for t in subs for k, v in out["higher_is_better"][t].items()}

    model_name = next((str(margs[k]) for k in ("peft", "delta", "pretrained", "model", "path", "engine") if k in margs),
                      model)
    try:
        git_hash = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                  cwd=HERE).stdout.strip() or None
    except OSError:
        git_hash = None

    def version_of(pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "N/A"

    results = {
        "results": out["results"],
        **({"groups": groups} if groups else {}),
        "group_subtasks": group_subtasks,
        "configs": dict(sorted(out["configs"].items())),
        "versions": dict(sorted(out["versions"].items())),
        "n-shot": dict(sorted(out["n-shot"].items())),
        "higher_is_better": dict(sorted(out["higher_is_better"].items())),
        "n-samples": out["n-samples"],
        "config": {"model": model, "model_args": re.sub(r"api_key_file=[^,]*", "api_key_file=***", model_args)
                   if isinstance(model_args, str) else model_args, "batch_size": 1, "batch_sizes": [], "device": None,
                   "use_cache": None, "limit": limit, "bootstrap_iters": 100000, "gen_kwargs": cli_gen or None,
                   "random_seed": 0, "numpy_seed": 1234, "torch_seed": 1234, "fewshot_seed": 1234,
                   "tool_mode": tool_mode, "judge_args": judge_args and re.sub(r"api_key_file=[^,]*", "api_key_file=***", judge_args)},
        "git_hash": git_hash,
        "date": date,
        "pretty_env_info": "N/A (multi-turn tool-use runner, eval/lm_format.py)",
        "transformers_version": version_of("transformers"),
        "lm_eval_version": version_of("lm_eval"),
        "upper_git_hash": None,
        "task_hashes": {t: hash_string("".join(s["doc_hash"] + s["prompt_hash"] + s["target_hash"] for s in ss))
                        for t, ss in out["samples"].items()} if log_samples else {},
        "model_source": model,
        "model_name": model_name,
        "model_name_sanitized": sanitize_model_name(model_name),
        "system_instruction": system_instruction,
        "system_instruction_sha": hash_string(system_instruction) if system_instruction else None,
        "fewshot_as_multiturn": None,
        "chat_template": template_src,
        "chat_template_sha": hash_string(template_src) if template_src else None,
        "total_evaluation_time_seconds": str(time.perf_counter() - start),
    }
    if log_samples:
        results["samples"] = out["samples"]
    return results


# ---------------------------------------------------------------- saving (EvaluationTracker layout)

def _sanitize_list(x):
    return [_sanitize_list(i) for i in x] if isinstance(x, list) else str(x)


def save_results(results, output_path, log_samples=True):
    """Writes results_<date>.json and samples_<task>_<date>.jsonl exactly where lm_eval would."""
    results = dict(results)
    samples = results.pop("samples", None)
    date_id = datetime.datetime.now().isoformat().replace(":", "-")
    if output_path.endswith(".json"):
        res_path = output_path[:-5] + f"_{date_id}.json"
        sdir = os.path.dirname(output_path) or "."
    else:
        sdir = os.path.join(output_path, results["model_name_sanitized"])
        res_path = os.path.join(sdir, f"results_{date_id}.json")
    os.makedirs(sdir, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    paths = [res_path]
    if log_samples and samples:
        for task, ss in samples.items():
            p = os.path.join(sdir, f"samples_{task}_{date_id}.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                for s in ss:
                    s = dict(s)
                    s["arguments"] = {f"gen_args_{i}": {f"arg_{j}": a for j, a in enumerate(arg)}
                                      for i, arg in enumerate(s["arguments"])}
                    s["resps"], s["filtered_resps"] = _sanitize_list(s["resps"]), _sanitize_list(s["filtered_resps"])
                    s["target"] = str(s["target"])
                    f.write(json.dumps(s, ensure_ascii=False, default=str) + "\n")
            paths.append(p)
    return paths


def merge_results(into, other):
    """Folds one results dict into another (task-keyed sections are unioned)."""
    merged = copy.deepcopy(into)
    for k in ("results", "groups", "group_subtasks", "configs", "versions", "n-shot", "higher_is_better",
              "n-samples", "task_hashes"):
        if k in other:
            merged.setdefault(k, {}).update(other[k])
    return merged


def make_table(results):
    rows = ["|Tasks|Version|Filter|n-shot|Metric| |Value| |Stderr|", "|-----|------:|------|-----:|------|---|----:|---|-----:|"]
    hib = results["higher_is_better"]
    order = [g for g in results.get("group_subtasks", {})]
    order += [t for t in results["results"] if t not in order]
    for name in order:
        r = results["results"][name]
        indent = " - " if any(name in v for v in results.get("group_subtasks", {}).values()) else ""
        first = True
        for key, v in r.items():
            if "," not in key or "_stderr," in key:
                continue
            m, flt = key.split(",")
            se = r.get(f"{m}_stderr,{flt}", "N/A")
            arrow = {True: "↑", False: "↓"}.get(hib.get(name, {}).get(m), " ")
            rows.append(f"|{indent + r['alias'] if first else ''}|{results['versions'].get(name, '') if first else ''}|"
                        f"{flt}|{results['n-shot'].get(name, 0) if first else ''}|{m}|{arrow}|{v:.4f}|±|"
                        f"{se if isinstance(se, str) else f'{se:.4f}'}|")
            first = False
    return "\n".join(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        ap = argparse.ArgumentParser(prog="lm_format.py merge")
        ap.add_argument("into")
        ap.add_argument("others", nargs="+")
        ap.add_argument("-o", "--output", required=True)
        a = ap.parse_args(sys.argv[2:])
        merged = json.load(open(a.into, encoding="utf-8"))
        for o in a.others:
            merged = merge_results(merged, json.load(open(o, encoding="utf-8")))
        json.dump(merged, open(a.output, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(a.output)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="local-chat-completions | openai-chat-completions | reference")
    ap.add_argument("--model_args", default="")
    ap.add_argument("--tasks", required=True, help="comma-separated tasks or groups, or 'list'")
    ap.add_argument("--include_path", action="append", help="directory of task YAMLs (default eval/tasks)")
    ap.add_argument("--output_path")
    ap.add_argument("--log_samples", action="store_true")
    ap.add_argument("--limit", type=float)
    ap.add_argument("--gen_kwargs", default="", help="e.g. temperature=0,max_tokens=1024")
    ap.add_argument("--system_instruction")
    ap.add_argument("--apply_chat_template", nargs="?", const=True, default=None,
                    help="optional PATH to a tokenizer_config.json or .jinja: samples then show the rendered prompt")
    ap.add_argument("--judge_args", help="model=M,base_url=URL[,api_key_file=PATH]: adds the answer_judge metric")
    ap.add_argument("--tool_mode", choices=["cached", "live", "replay"], default="cached")
    ap.add_argument("--tool_cache")
    a = ap.parse_args()
    if a.tasks == "list":
        t, g = discover(a.include_path or [os.path.join(HERE, "tasks")])
        print("\n".join([f"group  {n}" for n in sorted(g)] + [f"task   {n}" for n in sorted(t)]))
        return
    limit = None if a.limit is None else (int(a.limit) if a.limit >= 1 else a.limit)
    res = simple_evaluate(a.model, a.model_args, a.tasks, a.include_path, limit, a.gen_kwargs or None,
                          a.system_instruction, a.apply_chat_template, a.judge_args, a.tool_mode, a.tool_cache,
                          a.log_samples or bool(a.output_path))
    if a.output_path:
        for p in save_results(res, a.output_path, a.log_samples):
            print(p, file=sys.stderr)
    print(f"{a.model} ({a.model_args}), gen_kwargs: ({a.gen_kwargs or None}), limit: {limit}")
    print(make_table(res))


if __name__ == "__main__":
    main()
