"""Execution-based tool-use evaluation: the model calls tools, the harness really runs them.

  python harness.py --tasks TASKS.jsonl --registry registry_glossary.py --model MODEL \
                    [--base-url http://localhost:8000/v1] [--out-dir runs/NAME] [--judge-model M]

Serve the model under test with vLLM:
  vllm serve CKPT --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3

--model reference replays each task's expected calls and answers, which must score 100%: use it to
check the tasks, the registry and the scoring before evaluating a real model.

Tasks: one JSON object per line, either
  * a training-format row ({"tools", "messages"}, like glossary_eval.jsonl): converted automatically, or
  * {"id", "subset", "tools": [...], "system": optional str,
     "turns": [{"user": str, "expected_steps": [[{"name", "arguments"}, ...], ...], "reference_answer": str}]}
    expected_steps is a list of assistant steps, each a list of parallel calls; [] means no call.
    A call may carry "role": "gold" (default; must be made with these key arguments), "search" (a
    free-text query: only the tool must be called) or "probe" (a search that found nothing, such as a
    variant spelling before the canonical one: optional). Training rows give roles in meta.call_roles.
    A turn whose calls are all probes is a miss: it passes if the first call matches and the model
    searched at least as many times as the reference (it rephrased before giving up).

Tool results are cached by (tool, arguments) in --cache. --tool-mode cached (default) uses the cache
and runs the tool on a miss; live always runs it and refreshes the cache; replay never runs tools
and fails on a miss. Compare checkpoints in replay mode so every model sees the same tool outputs.

Writes OUT_DIR/transcripts.jsonl (every message, call and per-turn score) and OUT_DIR/report.json.
"""
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

try:
    import jsonschema
except ImportError:
    jsonschema = None

SCRIPT = {"he": re.compile(r"[֐-׿]"), "ar": re.compile(r"[؀-ۿ]"), "en": re.compile(r"[A-Za-z]")}


def dominant(text):
    counts = {k: len(p.findall(text or "")) for k, p in SCRIPT.items()}
    return max(counts, key=counts.get) if any(counts.values()) else None


def as_obj(x):
    return json.loads(x) if isinstance(x, str) else x


# ---------------------------------------------------------------- tasks

def from_training_row(row):
    """Split a training conversation into user turns with expected steps and the reference answer."""
    msgs = row["messages"]
    system = next((m["content"] for m in msgs if m["role"] == "system"), None)
    roles = iter((row.get("meta") or {}).get("call_roles") or [])
    turns = []
    for m in msgs:
        if m["role"] == "user":
            turns.append({"user": m["content"], "system": system, "expected_steps": [], "reference_answer": None,
                          "reference_results": []})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            turns[-1]["expected_steps"].append([{"name": c["function"]["name"], "arguments": as_obj(c["function"]["arguments"]),
                                                 "role": next(roles, "gold")} for c in m["tool_calls"]])
        elif m["role"] == "tool":
            turns[-1]["reference_results"].append(m["content"])
        elif m["role"] == "assistant":
            turns[-1]["reference_answer"] = m["content"]
    return {"id": row["id"], "subset": row.get("subset", ""), "tools": as_obj(row["tools"]), "system": system, "turns": turns}


def load_tasks(path, limit=0):
    tasks = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        t = from_training_row(row) if "messages" in row else dict(row, tools=as_obj(row["tools"]))
        tasks.append(t)
        if limit and len(tasks) >= limit:
            break
    return tasks


# ---------------------------------------------------------------- tools

class ToolRunner:
    def __init__(self, registry_path, cache_path, mode):
        spec = importlib.util.spec_from_file_location("registry", registry_path)
        self.registry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.registry)
        self.cache_path, self.mode = cache_path, mode
        self.cache, self.lock = {}, threading.Lock()
        if os.path.exists(cache_path):
            for line in open(cache_path, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["result"]

    @staticmethod
    def key(name, args):
        return hashlib.sha256(json.dumps([name, args], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def run(self, spec, args):
        """Returns (result_text, error_or_None)."""
        name = spec["name"]
        k = self.key(name, args)
        if self.mode != "live" and k in self.cache:
            return self.cache[k], None
        if self.mode == "replay":
            return json.dumps({"error": "no cached result"}), "replay_miss"
        fn = self.registry.resolve(spec)
        if fn is None:
            return json.dumps({"error": f"tool {name} is not available"}), "unavailable_tool"
        try:
            out = fn(args)
            text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
            err = None
        except Exception as e:  # a tool error is returned to the model, as a real server would
            text, err = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False), "tool_exception"
        if err is None:
            with self.lock:
                self.cache[k] = text
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": k, "tool": name, "args": args, "result": text}, ensure_ascii=False) + "\n")
        return text, err


def validate(args, schema):
    if jsonschema is not None:
        try:
            jsonschema.validate(args, schema)
            return None
        except jsonschema.ValidationError as e:
            return e.message[:200]
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return f"missing {missing}"
    for k, v in args.items():
        p = schema.get("properties", {}).get(k)
        if p is None and schema.get("additionalProperties") is False:
            return f"unexpected {k}"
        if p and "enum" in p and v not in p["enum"]:
            return f"{k} not in enum"
    return None


# ---------------------------------------------------------------- model

class Model:
    def __init__(self, a):
        self.base, self.model, self.temperature = a.base_url.rstrip("/"), a.model, a.temperature
        self.extra = json.loads(a.extra_body) if getattr(a, "extra_body", None) else {}
        key = os.environ.get("OPENAI_API_KEY", "")
        if a.key_file and os.path.exists(a.key_file):
            key = open(a.key_file, encoding="utf-8").read().strip()
        self.headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}

    def chat(self, messages, tools=None, response_format=None, retries=5):
        body = {"model": self.model, "messages": messages}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        if response_format:
            body["response_format"] = response_format
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body.update(self.extra)
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(), headers=self.headers)
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return json.load(r)["choices"][0]["message"]
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(3 * 2 ** attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}")
            except (urllib.error.URLError, TimeoutError):
                if attempt == retries - 1:
                    raise
                time.sleep(3 * 2 ** attempt)


class ReferenceModel:
    """Replays the task's expected steps and reference answer."""

    def __init__(self, task):
        self.queue = []
        for ti, turn in enumerate(task["turns"]):
            steps = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": f"ref{ti}_{si}_{ci}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                for ci, c in enumerate(step)]} for si, step in enumerate(turn["expected_steps"])]
            self.queue.append(steps + [{"role": "assistant", "content": turn["reference_answer"] or ""}])

    def chat(self, messages, tools=None, **_):
        turn = sum(m["role"] == "user" for m in messages) - 1
        return self.queue[turn].pop(0)


# ---------------------------------------------------------------- run one task

def run_task(task, model_factory, tools, a, system_instruction=None):
    """Runs every user turn of a task. Each model call is also kept in "requests" (the messages sent
    and the reply), which the lm_eval-format writer turns into per-request arguments and resps."""
    model = model_factory(task)
    specs = {t["function"]["name"]: t["function"] for t in task["tools"]}
    system = "\n\n".join(x for x in (system_instruction, task.get("system")) if x)
    msgs = [{"role": "system", "content": system}] if system else []
    out_turns, requests = [], []
    for turn in task["turns"]:
        msgs.append({"role": "user", "content": turn["user"]})
        calls, answer, steps, errors = [], None, 0, []
        while steps < a.max_steps:
            steps += 1
            sent = json.loads(json.dumps(msgs))
            reply = model.chat(msgs, tools=task["tools"])
            requests.append({"messages": sent, "reply": reply})
            tcs = reply.get("tool_calls") or []
            content = reply.get("content") or ""
            if not tcs:
                answer = content
                msgs.append({"role": "assistant", "content": content})
                break
            msgs.append({"role": "assistant", "content": content, "tool_calls": tcs})
            for tc in tcs:
                name = tc["function"]["name"]
                rec = {"name": name, "raw_arguments": tc["function"]["arguments"], "step": steps}
                try:
                    args = as_obj(tc["function"]["arguments"]) or {}
                    if not isinstance(args, dict):
                        raise ValueError("arguments are not an object")
                except (json.JSONDecodeError, ValueError) as e:
                    args, rec["arg_error"] = None, f"unparseable: {e}"
                rec["arguments"] = args
                spec = specs.get(name)
                if spec is None:
                    rec["arg_error"], result = "unknown tool", json.dumps({"error": f"unknown tool {name}"})
                elif args is None:
                    result = json.dumps({"error": "arguments are not valid JSON"})
                else:
                    rec["schema_error"] = validate(args, spec.get("parameters", {}))
                    result, err = tools.run(spec, args)
                    rec["exec_error"] = err
                    if err:
                        errors.append(err)
                rec["result"] = result
                calls.append(rec)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": result})
        out_turns.append({"user": turn["user"], "calls": calls, "answer": answer, "steps": steps,
                          "score": score_turn(turn, calls, answer, specs)})
    return {"id": task["id"], "subset": task.get("subset", ""), "turns": out_turns, "requests": requests}


# ---------------------------------------------------------------- scoring

def norm(v):
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def key_args(name, args, specs):
    """Only required arguments are compared, so optional ones (e.g. max_results) don't count."""
    req = specs.get(name, {}).get("parameters", {}).get("required")
    return norm({k: v for k, v in (args or {}).items() if req is None or k in req})


def score_turn(turn, calls, answer, specs):
    expected = [c for step in turn["expected_steps"] for c in step]
    s = {"expect_call": bool(expected), "answered": answer is not None}
    if not expected:
        s["no_call_ok"] = not calls
    else:
        s["called"] = bool(calls)
        s["text_call"] = bool(answer and "<tool_call>" in answer)  # a call the parser did not pick up
        names = {c["name"] for c in calls}
        s["right_tool"] = bool(calls) and names == {c["name"] for c in expected}
        s["args_valid"] = bool(calls) and all(not c.get("arg_error") and not c.get("schema_error") for c in calls)
        got = [(c["name"], key_args(c["name"], c["arguments"], specs)) for c in calls]
        gold = [c for c in expected if c.get("role", "gold") == "gold"]
        search = [c for c in expected if c.get("role") == "search"]
        if gold or search:
            s["calls_match"] = all((c["name"], key_args(c["name"], c["arguments"], specs)) in got for c in gold) and \
                all(c["name"] in names for c in search)
        else:  # a miss: same first lookup, and at least as many searches (rephrasings) as the reference
            first = expected[0]
            s["calls_match"] = bool(got) and got[0] == (first["name"], key_args(first["name"], first["arguments"], specs)) \
                and len(calls) >= len(expected)
        s["exec_ok"] = bool(calls) and not any(c.get("exec_error") for c in calls)
        s["n_calls"], s["n_expected"] = len(calls), len(expected)
    ref_lang = dominant(turn.get("reference_answer"))
    s["lang_ok"] = ref_lang is None or (answer is not None and dominant(answer) == ref_lang)
    return s


JUDGE = """You grade an assistant's final answer in a tool-use conversation. You get the system prompt
(may be empty), the user's question, the tool results the assistant received, a reference answer, and
the assistant's answer.
The answer is CORRECT if it answers every part of the question, contains no facts that contradict the
tool results, and is in the same language as the reference. Wording may differ freely from the
reference. If no tool was called because none was needed (greetings, arithmetic, rewriting or
translating text the user gave, or general knowledge when the system prompt does not require
searching), judge the answer on its own correctness against the reference.
When the tools found nothing for a term, the answer must first say clearly that it is not in the
glossary/dictionary. If the system prompt requires answering only from tool or search results, the
answer must then stop: any explanation from general knowledge makes it INCORRECT. Otherwise it may
give a general explanation only if that explanation is accurate and explicitly labelled as general /
not from the glossary, and only for a term with an established general meaning. For a term that looks
company-specific or internal (a form number, a code name, a committee, a colour-named track), any
guessed meaning makes the answer INCORRECT.
Return JSON: {"correct": true|false, "reason": "<short>"}."""


def judge_turn(judge, turn_ref, turn_out):
    if turn_out["answer"] is None:
        return False, "no answer"
    payload = {"system_prompt": turn_ref.get("system") or "", "question": turn_ref["user"],
               "tool_results": [c["result"] for c in turn_out["calls"]],
               "reference_answer": turn_ref.get("reference_answer"), "assistant_answer": turn_out["answer"]}
    msg = judge.chat([{"role": "system", "content": JUDGE},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                     response_format={"type": "json_object"})
    v = json.loads(msg["content"])
    return bool(v.get("correct")), v.get("reason", "")


# ---------------------------------------------------------------- report

def rate(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(map(bool, xs)) / len(xs), 4) if xs else None


def summarize(results):
    turns = [t["score"] for r in results for t in r["turns"]]
    call_t = [s for s in turns if s["expect_call"]]
    nocall_t = [s for s in turns if not s["expect_call"]]
    rep = {
        "tasks": len(results), "turns": len(turns), "call_turns": len(call_t), "no_call_turns": len(nocall_t),
        "called": rate([s["called"] for s in call_t]),
        "text_call_not_parsed": rate([s["text_call"] for s in call_t]),
        "right_tool": rate([s["right_tool"] for s in call_t]),
        "args_valid": rate([s["args_valid"] for s in call_t]),
        "calls_match": rate([s["calls_match"] for s in call_t]),
        "exec_ok": rate([s["exec_ok"] for s in call_t]),
        "no_call_ok": rate([s["no_call_ok"] for s in nocall_t]),
        "answered": rate([s["answered"] for s in turns]),
        "lang_ok": rate([s["lang_ok"] for s in turns]),
        "judge_correct": rate([s.get("judge") for s in turns]),
        "calls_per_call_turn": round(sum(s["n_calls"] for s in call_t) / max(len(call_t), 1), 3),
        "expected_calls_per_call_turn": round(sum(s["n_expected"] for s in call_t) / max(len(call_t), 1), 3),
    }

    def task_ok(r):
        return all((s["calls_match"] and s["right_tool"] and s["exec_ok"] if s["expect_call"] else s["no_call_ok"])
                   and s["answered"] and s["lang_ok"] and s.get("judge", True) for s in (t["score"] for t in r["turns"]))
    rep["task_success"] = rate([task_ok(r) for r in results])
    rep["by_subset"] = {}
    for sub in sorted({r["subset"] for r in results}):
        rs = [r for r in results if r["subset"] == sub]
        rep["by_subset"][sub] = {"tasks": len(rs), "task_success": rate([task_ok(r) for r in rs])}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--model", required=True, help="model name on the server, or 'reference'")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--key-file")
    ap.add_argument("--temperature", type=lambda v: None if v == "none" else float(v), default=0.0,
                    help="'none' to omit (some hosted models reject it)")
    ap.add_argument("--extra-body", help="JSON merged into each request, e.g. '{\"reasoning_effort\": \"none\"}'")
    ap.add_argument("--judge-model")
    ap.add_argument("--judge-base-url")
    ap.add_argument("--judge-key-file")
    ap.add_argument("--out-dir", default="runs/latest")
    ap.add_argument("--cache", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_cache.jsonl"))
    ap.add_argument("--tool-mode", choices=["cached", "live", "replay"], default="cached")
    ap.add_argument("--max-steps", type=int, default=10, help="model calls per user turn")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tasks = load_tasks(a.tasks, a.limit)
    tools = ToolRunner(a.registry, a.cache, a.tool_mode)
    if a.model == "reference":
        factory = ReferenceModel
    else:
        shared = Model(a)
        factory = lambda task: shared  # noqa: E731
    judge = None
    if a.judge_model:
        judge = Model(argparse.Namespace(base_url=a.judge_base_url or a.base_url, model=a.judge_model,
                                         temperature=None, key_file=a.judge_key_file or a.key_file))

    def one(task):
        res = run_task(task, factory, tools, a)
        if judge:
            for ref, out in zip(task["turns"], res["turns"]):
                out["score"]["judge"], out["score"]["judge_reason"] = judge_turn(judge, ref, out)
        return res

    os.makedirs(a.out_dir, exist_ok=True)
    results, failed = [], 0
    with cf.ThreadPoolExecutor(a.workers) as ex, open(os.path.join(a.out_dir, "transcripts.jsonl"), "w", encoding="utf-8") as f:
        futs = {ex.submit(one, t): t["id"] for t in tasks}
        for fut in cf.as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:
                failed += 1
                print(f"task {futs[fut]} failed: {str(e)[:300]}", flush=True)
                continue
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = summarize(results)
    rep.update(model=a.model, tasks_file=a.tasks, tool_mode=a.tool_mode, failed_tasks=failed)
    json.dump(rep, open(os.path.join(a.out_dir, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
