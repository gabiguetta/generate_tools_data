"""Behaviour statistics for glossary tool-use data; compare files side by side. Standard library only.

  python glossary_stats.py FILE.jsonl [FILE2.jsonl ...] [--out report.md]

Works on any rows with tools/messages; metrics that need `meta` (policy, question type, gold ranks)
show n/a for files without it. "Empty" tool results: total 0, found false, or an empty results/terms
list, without suggestions. A call argument "comes from a tool result" when the value (a string of 3+ characters) appears in
an earlier tool response, outside its "suggestions" field and the response's echo of the query, and
not in any user message so far.
"""
import argparse
import collections
import json
import re
import sys

SCRIPT = {"he": re.compile(r"[֐-׿]"), "ar": re.compile(r"[؀-ۿ]"), "en": re.compile(r"[A-Za-z]")}
TERM_KEYS = {"term", "query", "word", "phrase"}
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def lang_of(text):
    c = {k: len(p.findall(text)) for k, p in SCRIPT.items()}
    return max(c, key=c.get) if any(c.values()) else "?"


def obj(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return x
    return x


def strings(x, skip=("suggestions", "query")):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if k not in skip:
                yield from strings(v, skip)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v, skip)


def is_empty(r):
    if not isinstance(r, dict):
        return False
    if r.get("suggestions"):
        return False  # the tool proposed a form: following it is retry, not self-rephrasing
    return r.get("total") == 0 or r.get("found") is False or r.get("results") == [] or r.get("terms") == []


def valid(args, schema):
    if not isinstance(args, dict):
        return False
    props = schema.get("properties", {})
    if any(k not in args for k in schema.get("required", [])):
        return False
    for k, v in args.items():
        p = props.get(k)
        if p is None:
            return False
        if "enum" in p and v not in p["enum"]:
            return False
        t = {"string": str, "integer": int, "number": (int, float), "boolean": bool}.get(p.get("type"))
        if t and not isinstance(v, t):
            return False
    return True


def analyse(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    s = collections.Counter()
    traj, term_rows, subsets, langs, crosstab, behav = (collections.Counter() for _ in range(6))
    ranks, pairs = [], collections.Counter()
    has_meta = all("meta" in r for r in rows)
    for r in rows:
        msgs = r["messages"]
        tools = {t["function"]["name"]: t["function"].get("parameters", {}) for t in obj(r["tools"])}
        meta = r.get("meta") or {}
        subsets[r.get("subset", "?")] += 1
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        langs[lang_of(first_user)] += 1
        traj[json.dumps(msgs, ensure_ascii=False, sort_keys=True)] += 1
        s["polished"] += r.get("polished") is True
        s["polished_missing"] += "polished" not in r
        if has_meta:
            crosstab[(meta.get("policy"), meta.get("question_type"))] += 1
            for b in meta.get("behaviors", []):
                behav[b] += 1
            ranks += meta.get("gold_ranks", [])
            if meta.get("pair_id"):
                pairs[meta["pair_id"]] += 1

        user_text, responses, n_calls_row, from_tool, terms = "", [], 0, False, set()
        steps = None
        queries, fetched, result_items = set(), set(), []
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                if steps is not None:
                    s["turns"] += 1
                    s["turns_2plus"] += steps >= 2
                    s["turns_3plus"] += steps >= 3
                steps = 0
                user_text += " " + m["content"]
                queries, fetched, result_items = set(), set(), []  # per turn: the abstention is the last turn
            elif m["role"] == "assistant" and m.get("tool_calls"):
                steps += 1
                for c in m["tool_calls"]:
                    n_calls_row += 1
                    s["calls"] += 1
                    name, args = c["function"]["name"], obj(c["function"]["arguments"])
                    s["calls_valid"] += name in tools and valid(args, tools[name])
                    for k, v in (args or {}).items():
                        if isinstance(v, str):
                            if k in TERM_KEYS:
                                terms.add(v)
                                queries.add(v)
                            if "id" in k:
                                fetched.add(v)
                            if len(v) >= 3 and v not in user_text and any(v in x for resp in responses for x in strings(resp)):
                                from_tool = True
            elif m["role"] == "tool":
                res = obj(m["content"])
                responses.append(res)
                if isinstance(res, dict) and isinstance(res.get("results"), list):
                    s["search_responses"] += 1
                    s["search_2plus"] += len(res["results"]) >= 2
                    result_items += res["results"]
                if is_empty(res):
                    s["empty"] += 1
                    nxt = next((x for x in msgs[i + 1:] if x["role"] != "tool"), None)
                    s["empty_then_call"] += bool(nxt and nxt["role"] == "assistant" and nxt.get("tool_calls"))
        if steps is not None:
            s["turns"] += 1
            s["turns_2plus"] += steps >= 2
            s["turns_3plus"] += steps >= 3
        s["rows_arg_from_tool"] += from_tool
        for t in terms:
            term_rows[t] += 1
        if has_meta:
            qt, pol = meta.get("question_type"), meta.get("policy")
            s["info_required"] += pol == "required" and qt in ("general", "internal")
            s["info_required_no_call"] += pol == "required" and qt in ("general", "internal") and n_calls_row == 0
            s["internal_q"] += qt == "internal"
            s["internal_no_call"] += qt == "internal" and n_calls_row == 0
            if "abstain_after_retry" in meta.get("behaviors", []) or "labelled_fallback" in meta.get("behaviors", []):
                s["abstentions"] += 1
                relevant = [it for it in result_items if isinstance(it, dict) and it.get("term") in queries]
                s["abstain_unread_relevant"] += any("id" not in it or it["id"] not in fetched for it in relevant)
        final = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""
        if n_calls_row and "labelled_fallback" not in meta.get("behaviors", []):
            context = user_text + " " + " ".join(m["content"] for m in msgs if m["role"] == "tool")
            s["answers_checked"] += 1
            s["answers_new_number"] += bool(set(NUM.findall(final)) - set(NUM.findall(context)))
    return {"path": path, "rows": len(rows), "s": s, "traj_max": max(traj.values()) if traj else 0,
            "term_max": term_rows.most_common(1)[0] if term_rows else ("", 0), "subsets": subsets, "langs": langs,
            "crosstab": crosstab, "behav": behav, "ranks": ranks, "pairs": sum(1 for v in pairs.values() if v >= 2),
            "has_meta": has_meta}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def report(results):
    names = [r["path"].replace("\\", "/").split("/")[-1] for r in results]
    out = ["# Glossary data statistics", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(results)]

    def row(label, f):
        out.append(f"| {label} | " + " | ".join(f(r) for r in results) + " |")

    S = lambda r: r["s"]  # noqa: E731
    row("Rows", lambda r: str(r["rows"]))
    row("User turns with ≥2 tool steps", lambda r: pct(S(r)["turns_2plus"], S(r)["turns"]))
    row("User turns with ≥3 tool steps", lambda r: pct(S(r)["turns_3plus"], S(r)["turns"]))
    row("Rows with a call argument taken from an earlier tool result", lambda r: pct(S(r)["rows_arg_from_tool"], r["rows"]))
    row("Empty results followed by another call", lambda r: pct(S(r)["empty_then_call"], S(r)["empty"]))
    row("Search responses with ≥2 results", lambda r: pct(S(r)["search_2plus"], S(r)["search_responses"]))
    row("Gold result at rank ≠ 1", lambda r: pct(sum(x != 1 for x in r["ranks"]), len(r["ranks"])) if r["has_meta"] else "n/a")
    row("Info questions with no call under required search", lambda r: f"{S(r)['info_required_no_call']} / {S(r)['info_required']}" if r["has_meta"] else "n/a")
    row("Internal-term questions with no call", lambda r: f"{S(r)['internal_no_call']} / {S(r)['internal_q']}" if r["has_meta"] else "n/a")
    row("Abstentions with a relevant result never read", lambda r: f"{S(r)['abstain_unread_relevant']} / {S(r)['abstentions']}" if r["has_meta"] else "n/a")
    row("Paired system-prompt samples (pairs)", lambda r: str(r["pairs"]) if r["has_meta"] else "n/a")
    row("Max identical trajectory count", lambda r: str(r["traj_max"]))
    row("Max rows looking up one term", lambda r: f"{r['term_max'][1]} ({r['term_max'][0]})")
    row("Tool calls valid against their schema", lambda r: pct(S(r)["calls_valid"], S(r)["calls"]))
    row("Answers with a number not in the tool results or user text", lambda r: f"{S(r)['answers_new_number']} / {S(r)['answers_checked']}")
    row("Rows polished / missing the flag", lambda r: f"{S(r)['polished']} / {S(r)['polished_missing']}")
    for title, key in [("Subsets", "subsets"), ("Language of the first user message", "langs"), ("Behaviours (rows)", "behav")]:
        out += ["", f"## {title}", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(results)]
        for k in sorted({k for r in results for k in r[key]}):
            out.append(f"| {k} | " + " | ".join(f"{r[key][k]} ({pct(r[key][k], r['rows'])})" for r in results) + " |")
    out += ["", "## Policy × question type", ""]
    for r, n in zip(results, names):
        if not r["has_meta"]:
            continue
        qts = sorted({q for _, q in r["crosstab"]})
        out += [f"**{n}**", "", "| policy | " + " | ".join(qts) + " |", "|---|" + "---|" * len(qts)]
        for pol in sorted({p for p, _ in r["crosstab"]}):
            out.append(f"| {pol} | " + " | ".join(str(r["crosstab"][(pol, q)]) for q in qts) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    text = report([analyse(p) for p in a.files])
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
