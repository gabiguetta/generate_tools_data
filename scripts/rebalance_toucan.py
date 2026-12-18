"""Rebalance converted Toucan rows (convert_toucan.py output) for search-first behaviour.

  python rebalance_toucan.py IN.jsonl OUT.jsonl [--no-call-frac 0.10] [--search-prompt-frac 0.2] [--seed 0]

Toucan has ~34% rows where tools are offered and the answer needs no call, and no system prompts at
all. That teaches "tools present, answer from memory". This script:
  --no-call-frac        downsamples no-call rows so they make up this share of the output (-1 keeps all);
  --search-prompt-frac  adds a "use the tools before answering" system prompt to this share of the rows
                        whose first assistant turn calls a tool (0 disables).
Selection is by a hash of the row id and the seed, so it doesn't depend on row order. Standard library
only. Writes OUT.jsonl and OUT.jsonl.stats.json.
"""
import argparse
import hashlib
import json
import sys

SEARCH_PROMPTS = [
    "Use the available tools to get information before answering; do not answer from memory when a tool can provide it.",
    "Always check with the tools first. Base your answer on what the tools return.",
    "You have access to tools. For any request that needs information or an action, call the appropriate tool before replying.",
    "Before answering, use the tools to look up or verify the information. Rely on tool results rather than your own knowledge.",
    "Answer using tool results. If a tool can answer the question, call it first.",
    "Do not guess. Use the provided tools to retrieve the facts you need, then answer.",
    "Tool use is required: gather information with the tools before you respond.",
    "First call the relevant tools, then answer based on their output.",
]


def unit(seed, rid, salt):
    """Deterministic number in [0, 1) for a row."""
    return int(hashlib.sha256(f"{seed}|{salt}|{rid}".encode()).hexdigest()[:12], 16) / 16 ** 12


def has_call(msgs):
    return any(m.get("tool_calls") for m in msgs)


def first_assistant_calls(msgs):
    first = next((m for m in msgs if m["role"] == "assistant"), None)
    return bool(first and first.get("tool_calls"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--no-call-frac", type=float, default=0.10)
    ap.add_argument("--search-prompt-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    n_call = n_nocall = 0
    with open(a.inp, encoding="utf-8") as f:
        for line in f:
            if has_call(json.loads(line)["messages"]):
                n_call += 1
            else:
                n_nocall += 1
    if a.no_call_frac < 0:
        keep_p = 1.0
    else:
        target = a.no_call_frac / (1 - a.no_call_frac) * n_call
        keep_p = min(1.0, target / max(n_nocall, 1))

    stats = {"in_rows": n_call + n_nocall, "in_no_call": n_nocall, "keep_no_call_prob": round(keep_p, 4),
             "out_rows": 0, "out_no_call": 0, "search_prompt_added": 0}
    with open(a.inp, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8", newline="\n") as out:
        for line in f:
            row = json.loads(line)
            msgs = row["messages"]
            if not has_call(msgs):
                if unit(a.seed, row["id"], "keep") >= keep_p:
                    continue
                stats["out_no_call"] += 1
            elif (first_assistant_calls(msgs) and msgs[0]["role"] != "system"
                  and unit(a.seed, row["id"], "prompt") < a.search_prompt_frac):
                prompt = SEARCH_PROMPTS[int(unit(a.seed, row["id"], "which") * len(SEARCH_PROMPTS))]
                row["messages"] = [{"role": "system", "content": prompt}] + msgs
                stats["search_prompt_added"] += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["out_rows"] += 1
    stats["out_no_call_share"] = round(stats["out_no_call"] / max(stats["out_rows"], 1), 4)
    json.dump(stats, open(a.out + ".stats.json", "w", encoding="utf-8"), indent=2)
    json.dump(stats, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
