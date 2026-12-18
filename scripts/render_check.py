"""Render converted rows with a Qwen chat template (jinja2 only, no transformers) and sanity-check them.

Usage: python render_check.py DATA.jsonl TOKENIZER_CONFIG.json [--show N] [--check N]
Checks every rendered row has one <tool_call> per structured call, one <tool_response> per tool
message, the tool list inside <tools>, and no non-ASCII escaped as \\uXXXX inside calls.
"""
import argparse
import json
import re

import jinja2


def load_template(path):
    tpl = json.load(open(path, encoding="utf-8"))["chat_template"]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    # Same tojson as transformers: no ASCII escaping.
    env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)
    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(tpl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("tokenizer_config")
    ap.add_argument("--show", type=int, default=1)
    ap.add_argument("--check", type=int, default=2000)
    a = ap.parse_args()
    tpl = load_template(a.tokenizer_config)
    bad = 0
    with open(a.data, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= a.check:
                break
            row = json.loads(line)
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            text = tpl.render(messages=row["messages"], tools=tools, add_generation_prompt=False)
            n_calls = sum(len(m.get("tool_calls", [])) for m in row["messages"])
            n_tool = sum(m["role"] == "tool" for m in row["messages"])
            problems = []
            body = text.split("<|im_end|>", 1)[1] if tools else text  # skip the tools system turn
            if body.count("<tool_call>") != n_calls:
                problems.append(f"tool_call blocks {body.count('<tool_call>')} != {n_calls}")
            if text.count("<tool_response>") != n_tool:
                problems.append(f"tool_response blocks {text.count('<tool_response>')} != {n_tool}")
            if tools and "<tools>" not in text:
                problems.append("no <tools>")
            for blk in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", body, re.S):
                if "\\u" in blk:
                    problems.append("escaped unicode in call")
                json.loads(blk)
            if problems:
                bad += 1
                print(row["id"], problems)
            if i < a.show:
                print(text[-3000:] if len(text) > 3000 else text)
                print("=" * 80)
    print(f"checked {min(i + 1, a.check)} rows, {bad} with problems")


if __name__ == "__main__":
    main()
