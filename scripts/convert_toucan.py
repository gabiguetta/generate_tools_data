"""Convert Toucan-1.5M SFT (ms-swift agent format) to the structure Qwen's chat template reads.

Input rows:  messages = JSON string with roles user / assistant / tool_call / tool_response,
             tools    = JSON string (list of OpenAI-style function specs).
Output rows: {"id", "source", "subset", "tools": [...], "messages": [...]} where
             assistant messages carry "tool_calls" and results use role "tool".

Usage: python convert_toucan.py IN_DIR OUT.jsonl [--native] [--limit N]
By default `tools` and each call's `arguments` are stored as JSON strings: HF `datasets` cannot
hold thousands of different tool schemas losslessly in one Arrow schema (it rounds floats).
Qwen's template accepts string arguments as-is; json.loads(row["tools"]) before apply_chat_template.
  --native      keep them as JSON objects/lists instead (fine for plain json.loads readers).
"""
import argparse
import ast
import collections
import glob
import json
import os
import sys

import pyarrow.parquet as pq


class Drop(Exception):
    pass


def parse_call(content, tool_names):
    try:
        d = ast.literal_eval(content)
    except Exception:
        raise Drop("tool_call_unparseable")
    name, args = d.get("name"), d.get("arguments")
    if name not in tool_names:
        raise Drop("tool_call_unknown_name")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            raise Drop("tool_call_bad_json_args")
    if not isinstance(args, dict):
        raise Drop("tool_call_args_not_object")
    return {"type": "function", "function": {"name": name, "arguments": args}}


def convert(raw_msgs, tools):
    tool_names = {t["function"]["name"] for t in tools}
    out = []
    pending = 0  # calls in the current assistant turn still awaiting a result
    for m in raw_msgs:
        role, content = m["role"], m.get("content") or ""
        if role == "user":
            if pending:
                raise Drop("user_before_tool_results")
            out.append({"role": "user", "content": content})
        elif role == "assistant":
            if pending:
                raise Drop("assistant_before_tool_results")
            if "<think>" in content or "<tool_call>" in content or "<tool_response>" in content:
                raise Drop("template_tags_in_content")
            if not content.strip():
                raise Drop("empty_assistant")
            if out and out[-1]["role"] == "assistant" and "tool_calls" not in out[-1]:
                raise Drop("consecutive_assistant")
            out.append({"role": "assistant", "content": content})
        elif role == "tool_call":
            call = parse_call(content, tool_names)
            # Calls right after assistant text (or another call) belong to that same turn.
            if out and out[-1]["role"] == "assistant":
                out[-1].setdefault("tool_calls", []).append(call)
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call]})
            pending += 1
        elif role == "tool_response":
            if pending == 0:
                raise Drop("tool_response_without_call")
            pending -= 1
            out.append({"role": "tool", "content": content})
        else:
            raise Drop(f"unknown_role_{role}")
    if pending:
        raise Drop("unanswered_tool_call")
    if not out or out[0]["role"] != "user":
        raise Drop("does_not_start_with_user")
    if out[-1]["role"] != "assistant" or "tool_calls" in out[-1]:
        raise Drop("does_not_end_with_answer")
    return out


def to_arrow_safe(row):
    row["tools"] = json.dumps(row["tools"], ensure_ascii=False)
    for m in row["messages"]:
        for c in m.get("tool_calls", []):
            c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out")
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    kept, dropped, subsets, shapes = 0, collections.Counter(), collections.Counter(), collections.Counter()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for path in sorted(glob.glob(os.path.join(a.in_dir, "*.parquet"))):
            for r in pq.read_table(path).to_pylist():
                if a.limit and kept >= a.limit:
                    break
                try:
                    tools = json.loads(r["tools"])
                    msgs = convert(json.loads(r["messages"]), tools)
                except Drop as e:
                    dropped[str(e)] += 1
                    continue
                n_calls = [len(m["tool_calls"]) for m in msgs if "tool_calls" in m]
                shapes["no_call" if not n_calls else "parallel" if max(n_calls) > 1 else
                       "multi_step" if len(n_calls) > 1 else "single_call"] += 1
                row = {"id": r["uuid"], "source": "toucan-sft", "subset": r["subset_name"],
                       "tools": tools, "messages": msgs}
                if not a.native:
                    row = to_arrow_safe(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                subsets[r["subset_name"]] += 1

    stats = {"kept": kept, "dropped": sum(dropped.values()), "drop_reasons": dict(dropped.most_common()),
             "subsets": dict(subsets), "shapes": dict(shapes)}
    with open(a.out + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    json.dump(stats, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
