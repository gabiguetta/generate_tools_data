"""Review the glossary generator's phrasings and rewrite final answers with an LLM, through any
OpenAI-compatible endpoint (OpenAI here, vLLM on the air-gapped machine). Standard library only.

  python polish.py models
  python polish.py review  --model M --out review.json
  python polish.py rewrite --model M --inp glossary_train.jsonl --out glossary_train.polished.jsonl

Credentials: --key-file (default .openai_key at the repo root), else $OPENAI_API_KEY, else none
(fine for a local vLLM server). --base-url defaults to https://api.openai.com/v1.

rewrite only replaces assistant answers (messages without tool_calls); tool calls, tool results and
user turns stay as they are. Each rewritten row is checked by rules and by a judge call; a row that
fails keeps its original answers, so the output always has every input row. Reruns resume from
--out's sidecar cache.
"""
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- client

class Client:
    def __init__(self, base_url, key_file, model):
        self.base = base_url.rstrip("/")
        self.model = model
        key = os.environ.get("OPENAI_API_KEY", "")
        if key_file and os.path.exists(key_file):
            key = open(key_file, encoding="utf-8").read().strip()
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = "Bearer " + key

    def _req(self, path, body=None, timeout=300):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers=self.headers,
                                     method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def models(self):
        return sorted(m["id"] for m in self._req("/models")["data"])

    def chat_json(self, system, user, retries=5):
        body = {"model": self.model, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt in range(retries):
            try:
                out = self._req("/chat/completions", body)
                usage = out.get("usage", {})
                return json.loads(out["choices"][0]["message"]["content"]), usage
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(2 ** attempt * 3)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {msg}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt * 3)


# ---------------------------------------------------------------- review

REVIEW_SYSTEM = """You are a native-level editor of Modern Hebrew, Modern Standard Arabic and English.
You review strings used to generate training conversations for an assistant that looks up terms in a
company glossary. Placeholders in braces ({t} term, {d} domain, {lang} "in <language>" phrase,
{adj} definite language adjective such as "הערבי"/"العربي", {def} definition, {ts} list of quoted terms,
{x} a term, {c} a suggested term) are filled in later; check that each sentence stays grammatical
for every plausible filling. Report only real problems: grammar, agreement, unnatural or wrong word
choice, wrong meaning, register that is too odd for a workplace assistant, or a factual error in a
definition. Ignore style preferences. Hebrew addressed to the user in masculine singular is acceptable.
Return JSON: {"issues": [{"key": <key as given>, "original": <string>, "problem": <short English>,
"fix": <corrected string, placeholders kept>}]}. Return {"issues": []} if everything is fine."""


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_glossary", os.path.join(ROOT, "glossary", "gen_glossary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def template_strings(mod):
    """Every user/assistant phrasing in the generator, keyed NAME.lang[.i[.j]]."""
    out = {}
    for name, val in vars(mod).items():
        if not (name.isupper() and isinstance(val, dict) and set(val) <= {"he", "ar", "en"} and val):
            continue
        for lang, v in val.items():
            if isinstance(v, str):
                out[f"{name}.{lang}"] = (lang, v)
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    if isinstance(x, str):
                        out[f"{name}.{lang}.{i}"] = (lang, x)
                    elif isinstance(x, tuple):
                        for j, y in enumerate(x):
                            out[f"{name}.{lang}.{i}.{j}"] = (lang, y)
            elif isinstance(v, dict):  # nested per-language maps (IN_LANG, LANG_ADJ, DOMAIN_NAMES rows)
                for k2, y in v.items():
                    out[f"{name}.{lang}.{k2}"] = (lang, y)
    for name, val in vars(mod).items():  # DOMAIN_NAMES / INTERNAL_DESC style: {key: {lang: str}}
        if name.isupper() and isinstance(val, dict) and val and all(
                isinstance(v, dict) and set(v) <= {"he", "ar", "en"} for v in val.values()) and not set(val) <= {"he", "ar", "en"}:
            for k, row in val.items():
                for lang, y in row.items():
                    if isinstance(y, str):
                        out[f"{name}.{k}.{lang}"] = (lang, y)
    return out


def cmd_review(a, client):
    mod = load_generator()
    strings = template_strings(mod)
    glossary = json.load(open(a.glossary, encoding="utf-8"))
    batches = []
    for lang in ("he", "ar", "en"):
        items = {k: s for k, (l, s) in strings.items() if l == lang}
        batches.append((f"templates-{lang}", "Review these template strings:\n" + json.dumps(items, ensure_ascii=False, indent=1)))
    for lang in ("he", "ar"):
        items = {}
        for e in glossary:
            if lang in e["term"]:
                items[f"{e['id']}.term.{lang}"] = e["term"][lang]
                for i, v in enumerate(e.get("variants", {}).get(lang, [])):
                    items[f"{e['id']}.variant.{lang}.{i}"] = v
            if lang in e["definition"]:
                items[f"{e['id']}.definition.{lang}"] = e["definition"][lang]
        en = {e["id"]: {"term": e["term"].get("en"), "definition": e["definition"].get("en")} for e in glossary}
        batches.append((f"glossary-{lang}", "Review these glossary terms, spelling variants and definitions. "
                        "Variants are alternative forms a user might type (with article, plural, colloquial or "
                        "alternative spelling) and must refer to the same concept. Entries with ids starting "
                        "with 'int-' are fictional internal company terms: check language only, not facts. "
                        "English reference for meaning:\n" + json.dumps(en, ensure_ascii=False) +
                        "\n\nStrings to review:\n" + json.dumps(items, ensure_ascii=False, indent=1)))
    report, total = {}, {}
    with cf.ThreadPoolExecutor(len(batches)) as ex:
        futs = {ex.submit(client.chat_json, REVIEW_SYSTEM, text): name for name, text in batches}
        for f in cf.as_completed(futs):
            res, usage = f.result()
            report[futs[f]] = res.get("issues", [])
            for k, v in usage.items():
                if isinstance(v, int):
                    total[k] = total.get(k, 0) + v
    json.dump({"model": client.model, "usage": total, "issues": report},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{sum(len(v) for v in report.values())} issues -> {a.out}; usage {total}")


# ---------------------------------------------------------------- rewrite

REWRITE_SYSTEM = """You rewrite the assistant's final answers in training conversations for a workplace
assistant that looks up terms with glossary tools. The tool calls and tool results are fixed; you only
write the assistant's answer after them, one answer per ANSWER slot.

Rules:
- Write each answer in the same language as the draft answer for that slot (Hebrew, Arabic or English).
  The draft follows the user's request about language; keep that choice.
- Use only facts present in the user's messages, the tool results and the draft. You may paraphrase,
  shorten or translate faithfully; never add details, examples, numbers or claims that are not there.
- If a lookup found nothing, first say clearly that the term is not in the glossary/dictionary. If the
  draft then gives a general explanation labelled as not from the glossary, keep it, keep that label
  unmistakable, and add nothing to it. If the draft gives no general explanation, give none.
  You may suggest checking the spelling or asking the glossary owners.
- If the first form was not found and a suggested or rephrased form was looked up instead, you may say
  so briefly.
- If the system prompt requires answering only from tool/search results, use no outside knowledge at
  all: a term that was not found gets no explanation of any kind, even if the draft were to give one.
- When the user's question has several parts (for example, a definition that points to a second
  entry, and the user asks about that second entry too), answer each part directly from the tool
  results; the draft may only list the definitions. Keep every fact the answer needs.
- A general-knowledge answer that came from a search keeps exactly the fact the results give.
- Keep terms exactly as written (including quotes inside acronyms such as מנכ"ל), and keep any
  equivalent term in another language that the draft mentions.
- Answer the user's actual question naturally and concisely, as a helpful colleague would. Vary the
  wording; do not start every answer the same way. Light Markdown is fine for lists. Referring to the
  glossary or dictionary is fine; never mention tools, function names, arguments or JSON.
- Hebrew: prefer gender-neutral phrasing; if unavoidable, masculine singular is acceptable.
- A short reply to a thank-you or a non-glossary question stays short.

Return JSON: {"answers": [<string for ANSWER 1>, <string for ANSWER 2>, ...]} with exactly as many
strings as there are ANSWER slots."""

JUDGE_SYSTEM = """You check rewritten assistant answers in a glossary-assistant training conversation.
For each ANSWER slot you see the DRAFT (known correct) and the REWRITE. A rewrite FAILS if it:
(a) is in a different language than the draft, (b) states any fact not supported by the user's messages,
the tool results or the draft (faithful translation or paraphrase is allowed), (c) for a term the tool
did not find: does not say so clearly, explains it without the draft's explicit "not from the glossary"
label, or explains it when the draft gives no explanation; or says a found term was not found; or, when
the system prompt requires answers only from tool results, explains it at all, (g) leaves a part of the
user's question unanswered that the draft or the tool results answer, (d) drops an
equivalent term the draft gave, (e) mentions tools, function names, arguments or JSON, or (f) is
ungrammatical or clearly unnatural. These are allowed and are NOT failures: referring to the glossary
or dictionary, saying a form was not found and a suggested or rephrased term was used, suggesting to
check the spelling or to ask the glossary/dictionary owners, dropping the domain label the draft shows,
and answering a multi-part question directly instead of listing definitions as the draft does. Return JSON: {"ok": true|false, "problems": [<short English, with slot number>]}."""

SCRIPT = {"he": re.compile(r"[֐-׿]"), "ar": re.compile(r"[؀-ۿ]"), "en": re.compile(r"[A-Za-z]")}


def dominant(text):
    counts = {k: len(p.findall(text)) for k, p in SCRIPT.items()}
    return max(counts, key=counts.get) if any(counts.values()) else "en"


def render_for_prompt(msgs, answers=None, drafts=True):
    """Text view of a conversation where every final answer is an ANSWER slot."""
    lines, slot = [], 0
    for m in msgs:
        if m["role"] == "system":
            lines.append(f"[system] {m['content']}")
        elif m["role"] == "user":
            lines.append(f"[user] {m['content']}")
        elif m["role"] == "tool":
            lines.append(f"[tool result] {m['content']}")
        elif m.get("tool_calls"):
            calls = "; ".join(f"{c['function']['name']}({c['function']['arguments'] if isinstance(c['function']['arguments'], str) else json.dumps(c['function']['arguments'], ensure_ascii=False)})"
                              for c in m["tool_calls"])
            pre = f"{m['content']} " if m.get("content") else ""
            lines.append(f"[assistant] {pre}<calls {calls}>")
        else:
            slot += 1
            lines.append(f"[ANSWER {slot}] DRAFT: {m['content']}")
            if answers is not None:
                lines.append(f"[ANSWER {slot}] REWRITE: {answers[slot - 1]}")
    return "\n".join(lines), slot


def rule_check(row, answers):
    msgs = row["messages"]
    finals = [m for m in msgs if m["role"] == "assistant" and not m.get("tool_calls")]
    if len(answers) != len(finals):
        return ["wrong number of answers"]
    context = " ".join(m["content"] for m in msgs if m["role"] in ("user", "tool", "system"))
    problems = []
    for i, (old, new) in enumerate(zip(finals, answers), 1):
        if not isinstance(new, str) or not new.strip():
            problems.append(f"{i}: empty")
            continue
        if dominant(new) != dominant(old["content"]):
            problems.append(f"{i}: language {dominant(new)} != {dominant(old['content'])}")
        for n in set(re.findall(r"\d+(?:[.,]\d+)*", new)) - set(re.findall(r"\d+(?:[.,]\d+)*", context + old["content"])):
            problems.append(f"{i}: new number {n}")
        if re.search(r"<\/?(tool_call|tool_response|think)>|\bJSON\b|\btool\b", new, re.I):
            problems.append(f"{i}: template tag or tool mention")
        if len(new) > 3 * len(old["content"]) + 300:
            problems.append(f"{i}: too long")
    return problems


def row_hash(row):
    """Cache key part: a row whose conversation changed must be rewritten again."""
    return hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def process(row, client):
    text, n = render_for_prompt(row["messages"])
    res, u1 = client.chat_json(REWRITE_SYSTEM, f"Conversation ({n} ANSWER slots):\n{text}")
    answers = res.get("answers", [])
    usage = dict(u1)
    problems = rule_check(row, answers)
    verdict = None
    if not problems:
        jtext, _ = render_for_prompt(row["messages"], answers)
        verdict, u2 = client.chat_json(JUDGE_SYSTEM, jtext)
        for k, v in u2.items():
            if isinstance(v, int):
                usage[k] = usage.get(k, 0) + v
        if not verdict.get("ok"):
            problems = ["judge: " + p for p in verdict.get("problems", ["not ok"])]
    return {"id": row["id"], "hash": row_hash(row), "answers": answers, "ok": not problems, "problems": problems,
            "usage": usage}


def apply(row, rec):
    if not rec or not rec["ok"]:
        row["polished"] = False
        return row
    it = iter(rec["answers"])
    for m in row["messages"]:
        if m["role"] == "assistant" and not m.get("tool_calls"):
            m["content"] = next(it)
    row["polished"] = True
    return row


def cmd_rewrite(a, client):
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    cache_path = a.out + ".cache.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            r = json.loads(l)
            cache[r["id"]] = r
    cache = {r["id"]: cache[r["id"]] for r in rows if r["id"] in cache and cache[r["id"]].get("hash") == row_hash(r)}
    todo = [r for r in rows if r["id"] not in cache]
    print(f"{len(rows)} rows, {len(cache)} cached, {len(todo)} to do", flush=True)
    errors = 0
    with open(cache_path, "a", encoding="utf-8") as cf_out, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, r, client): r["id"] for r in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                rec = f.result()
            except Exception as e:
                errors += 1
                print(f"error {futs[f]}: {str(e)[:200]}", flush=True)
                continue
            cache[rec["id"]] = rec
            cf_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf_out.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    ok = 0
    usage = {}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            rec = cache.get(r["id"])
            ok += bool(rec and rec["ok"])
            f.write(json.dumps(apply(r, rec), ensure_ascii=False) + "\n")
    for rec in cache.values():
        for k, v in rec.get("usage", {}).items():
            if isinstance(v, int):
                usage[k] = usage.get(k, 0) + v
    fails = {}
    for rec in cache.values():
        for p in rec["problems"]:
            key = re.sub(r"^\d+: |^judge: ", "", p)[:60]
            fails[key] = fails.get(key, 0) + 1
    print(json.dumps({"rows": len(rows), "polished": ok, "kept_original": len(rows) - ok, "api_errors": errors,
                      "usage": usage, "top_problems": dict(sorted(fails.items(), key=lambda x: -x[1])[:15])},
                     ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "review", "rewrite"])
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--key-file", default=os.path.join(ROOT, ".openai_key"))
    ap.add_argument("--model")
    ap.add_argument("--glossary", default=os.path.join(ROOT, "glossary", "seed_glossary.json"))
    ap.add_argument("--inp")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    client = Client(a.base_url, a.key_file, a.model)
    if a.cmd == "models":
        print("\n".join(client.models()))
    elif a.cmd == "review":
        cmd_review(a, client)
    else:
        cmd_rewrite(a, client)


if __name__ == "__main__":
    main()
