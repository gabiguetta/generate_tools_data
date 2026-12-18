"""Glossary tool implementations shared by the generator (gen_glossary.py) and the eval registry
(eval/registry_glossary.py). A tool's behaviour depends only on its spec, its arguments and the
entry pool, so training rows and the eval's live tools return the same results. Standard library only.

Tools:
  Bilingual       general-terminology lookup (he/ar/en), one entry or {"found": false, "suggestions"}.
  InternalSearch  monolingual internal-dictionary search with a ranked result list. Two switches are
                  written into the tool description, so the model can read them and the registry can
                  rebuild the tool from its spec:
                    exact    - only the exact term matches; any other form returns no results.
                    snippets - results carry an id and a cut definition; FetchEntry returns the full one.
  FetchEntry      full internal entry by id.
  KBSearch        general-knowledge article search (kb_facts.py), ranked; snippets or full text.
  KBFetch         full article by id.
  ListTool        the glossary terms of a domain.
Ranking (number of results, gold position, distractors) is seeded by the tool name and the query,
so it is reproducible. RANKING holds the defaults; configure() overrides them.
"""
import hashlib
import random
import re

LANGS = ["he", "ar", "en"]
LANG_CODE_NAME = {"he": "Hebrew", "ar": "Arabic", "en": "English"}
NAME_TO_CODE = {v: k for k, v in LANG_CODE_NAME.items()}

BILINGUAL_NAMES = ["glossary_lookup", "lookup_term", "get_term_definition", "terminology-lookup_term",
                   "translate_term", "dictionary_define"]
INTERNAL_NAMES = ["internal_dictionary_search", "company_glossary_search", "search_internal_terms",
                  "kb-terms_lookup"]
FETCH_NAMES = ["get_glossary_entry", "fetch_entry", "read_glossary_entry", "get_term_entry"]
KB_SEARCH_NAMES = ["search_knowledge_base", "kb_search", "search_articles", "kb_article_search"]
KB_FETCH_NAMES = ["get_article", "fetch_article", "read_article", "open_article"]
LIST_NAMES = ["list_glossary_terms", "glossary_list_terms"]
# Names used only in the eval split, so it measures transfer to unseen tool names.
EVAL_TOOL_NAMES = {"dictionary_define", "kb-terms_lookup", "get_term_entry", "kb_article_search", "open_article"}

TERM_PARAM = ["term", "query", "word", "phrase"]
LANG_STYLES = [("source_lang", "target_lang", "code"), ("language", "explain_in", "code"),
               ("from_lang", "to_lang", "name")]

RANKING = {"n_results": [3, 5], "rank_weights": [50, 20, 15, 10, 5], "snippet_frac": 0.45}


def configure(**kw):
    RANKING.update({k: v for k, v in kw.items() if k in RANKING})


BILINGUAL_DESC = {
    "en": "Look up a professional term in the company glossary (Hebrew, Arabic, English). Returns the definition in the requested language and the term's equivalent in that language.",
    "he": "חיפוש מונח מקצועי במילון המונחים של החברה (עברית, ערבית, אנגלית). מחזיר את ההגדרה בשפה המבוקשת ואת המונח המקביל בשפה זו.",
    "ar": "البحث عن مصطلح مهني في قاموس مصطلحات الشركة (العبرية والعربية والإنجليزية). يعيد التعريف باللغة المطلوبة والمصطلح المقابل بتلك اللغة.",
}
INTERNAL_DESC = {
    "he": {"en": "Search the internal Hebrew dictionary of company-specific jargon, procedures and form names. Returns matching entries with definitions in Hebrew.",
           "he": "חיפוש במילון הפנימי של החברה: ז'רגון, נהלים ושמות טפסים. מחזיר רשומות תואמות עם הגדרות בעברית."},
    "ar": {"en": "Search the internal Arabic dictionary of company-specific jargon, procedures and form names. Returns matching entries with definitions in Arabic.",
           "ar": "البحث في القاموس الداخلي للشركة: المصطلحات الخاصة والإجراءات وأسماء النماذج. يعيد المدخلات المطابقة مع تعريفاتها بالعربية."},
}
MODE_NOTES = {
    "exact": {"en": " Exact match only: the query must be the entry's term as written in the dictionary.",
              "he": " התאמה מדויקת בלבד: השאילתה חייבת להיות המונח כפי שהוא כתוב במילון.",
              "ar": " مطابقة تامة فقط: يجب أن يكون الاستعلام هو المصطلح كما هو مكتوب في القاموس."},
    "snippets": {"en": " Results show a short snippet and an entry id; fetch the full entry by its id.",
                 "he": " התוצאות מציגות קטע קצר ומזהה רשומה; את הרשומה המלאה שולפים לפי המזהה.",
                 "ar": " تعرض النتائج مقتطفاً قصيراً ومعرّف المدخل؛ يُسترجع المدخل الكامل بواسطة معرّفه."},
}
FETCH_DESC = "Get the full internal dictionary entry for an entry id returned by the dictionary search."
KB_SEARCH_DESC = {
    False: "Search the general knowledge base (encyclopedia articles in Hebrew, Arabic and English). Returns ranked articles with their text.",
    True: "Search the general knowledge base (encyclopedia articles in Hebrew, Arabic and English). Returns ranked article titles with a short snippet and an article id; open an article by id for its full text.",
}
KB_FETCH_DESC = "Get the full text of a knowledge-base article by the article id returned by the search."
LIST_DESC = "List the glossary terms in a domain, in the requested language."


def fn(spec):
    return {"type": "function", "function": spec}


def opaque_id(prefix, key):
    return f"{prefix}-{hashlib.sha256(key.encode()).hexdigest()[:6]}"


def _rng(*parts):
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def script_lang(text):
    if re.search(r"[֐-׿]", text):
        return "he"
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    return "en"


def tokens(text):
    """Word set for lexical overlap: no quotes, hyphens or definite articles."""
    out = set()
    for w in re.split(r"[\s\-\"'״׳«»:,.()]+", text.lower()):
        if w.startswith("ال") and len(w) > 3:
            w = w[2:]
        elif w.startswith("ה") and len(w) > 3:
            w = w[1:]
        if w:
            out.add(w)
    return out


def cut(text):
    """A snippet: the first ~45% of a definition, cut at a word boundary."""
    n = max(12, int(len(text) * RANKING["snippet_frac"]))
    if n >= len(text):
        return text
    sp = text.rfind(" ", 0, n)
    return text[:sp if sp > 0 else n].rstrip(" ,،;:") + "…"


def rank(items, key, gold, query, name, max_results=None, related_only=False):
    """Ranked result list. `items` must be in a fixed order (sorted by id). Distractors share words
    with the query or the gold term first. Returns (list, 1-based gold position or None)."""
    r = _rng(name, query)
    lo, hi = RANKING["n_results"]
    n = r.randint(lo, hi)
    if max_results:
        n = max(1, min(n, int(max_results)))
    ref = tokens(query) | (tokens(key(gold)) if gold is not None else set())
    scored = [(-len(ref & tokens(key(x))), r.random(), i, x) for i, x in enumerate(items) if x is not gold]
    scored.sort(key=lambda t: t[:3])
    if related_only:
        scored = [t for t in scored if t[0] < 0]
    picks = [t[3] for t in scored[: n - (gold is not None)]]
    if gold is None:
        return picks, None
    w = RANKING["rank_weights"][: len(picks) + 1]
    pos = r.choices(range(1, len(w) + 1), weights=w)[0]
    picks.insert(pos - 1, gold)
    return picks, pos


# ---------------------------------------------------------------- general glossary

class Bilingual:
    def __init__(self, name, tparam, sparam, oparam, lstyle, desc_lang, pool):
        self.name, self.tparam, self.sparam, self.oparam, self.lstyle = name, tparam, sparam, oparam, lstyle
        self.desc_lang = desc_lang
        self.entries = [e for e in pool if not e["internal"]]

    @classmethod
    def random(cls, rng, names, pool):
        name = rng.choice(names)
        tparam = rng.choice(TERM_PARAM)
        sparam, oparam, lstyle = rng.choice(LANG_STYLES)
        return cls(name, tparam, sparam, oparam, lstyle, rng.choice(["en", "en", "he", "ar"]), pool)

    @classmethod
    def from_spec(cls, f, pool):
        props = f["parameters"]["properties"]
        tparam = next(k for k, v in props.items() if "enum" not in v)
        sparam, oparam = [k for k, v in props.items() if "enum" in v]
        lstyle = "name" if "Hebrew" in props[sparam]["enum"] else "code"
        return cls(f["name"], tparam, sparam, oparam, lstyle, "en", pool)

    @property
    def spec(self):
        vals = list(LANG_CODE_NAME.values()) if self.lstyle == "name" else LANGS
        return fn({"name": self.name, "description": BILINGUAL_DESC[self.desc_lang],
                   "parameters": {"type": "object", "properties": {
                       self.tparam: {"type": "string", "description": "The term exactly as written by the user"},
                       self.sparam: {"type": "string", "enum": vals, "description": "Language of the term"},
                       self.oparam: {"type": "string", "enum": vals, "description": "Language for the definition"},
                   }, "required": [self.tparam, self.sparam, self.oparam]}})

    def lang(self, code):
        return LANG_CODE_NAME[code] if self.lstyle == "name" else code

    def args(self, term, s, t):
        return {self.tparam: term, self.sparam: self.lang(s), self.oparam: self.lang(t)}

    def lookup(self, term, s, t):
        for e in self.entries:
            if e["term"].get(s) == term and t in e["definition"]:
                return {"found": True, "term": term, "domain": e["domain"],
                        "equivalent": e["term"].get(t), "definition": e["definition"][t]}, e
        sugg = [e["term"][s] for e in self.entries if term in e.get("variants", {}).get(s, [])]
        return {"found": False, "term": term, "suggestions": sugg}, None

    def call(self, args):
        return self.lookup(args[self.tparam], NAME_TO_CODE.get(args[self.sparam], args[self.sparam]),
                           NAME_TO_CODE.get(args[self.oparam], args[self.oparam]))[0]


# ---------------------------------------------------------------- internal dictionary

class InternalSearch:
    def __init__(self, name, lang, pool, exact, snippets, with_limit, desc_lang):
        self.name, self.lang, self.exact, self.snippets = name, lang, exact, snippets
        self.with_limit, self.desc_lang = with_limit, desc_lang
        self.entries = sorted([e for e in pool if e["internal"] and lang in e["term"] and lang in e["definition"]],
                              key=lambda e: e["id"])

    @classmethod
    def random(cls, rng, names, pool, lang, exact, snippets):
        return cls(rng.choice(names), lang, pool, exact, snippets, rng.random() < 0.5,
                   rng.choice(list(INTERNAL_DESC[lang])))

    @classmethod
    def from_spec(cls, f, pool):
        desc = f.get("description", "")
        lang = next((l for l in ("he", "ar") if any(desc.startswith(v) for v in INTERNAL_DESC[l].values())), None)
        if lang is None:
            return None
        desc_lang = next(k for k, v in INTERNAL_DESC[lang].items() if desc.startswith(v))
        return cls(f["name"], lang, pool, any(v in desc for v in MODE_NOTES["exact"].values()),
                   any(v in desc for v in MODE_NOTES["snippets"].values()),
                   "max_results" in f["parameters"]["properties"], desc_lang)

    @property
    def spec(self):
        props = {"query": {"type": "string", "description": "Term or phrase to search for"}}
        if self.with_limit:
            props["max_results"] = {"type": "integer", "description": "Maximum entries to return", "default": 5}
        desc = INTERNAL_DESC[self.lang][self.desc_lang]
        desc += MODE_NOTES["exact"][self.desc_lang] if self.exact else ""
        desc += MODE_NOTES["snippets"][self.desc_lang] if self.snippets else ""
        return fn({"name": self.name, "description": desc,
                   "parameters": {"type": "object", "properties": props, "required": ["query"]}})

    def args(self, query, rng):
        a = {"query": query}
        if self.with_limit and rng.random() < 0.4:
            a["max_results"] = rng.choice([3, 5])
        return a

    def entry_id(self, e):
        return opaque_id("GL", f"{e['id']}:{self.lang}")

    def search(self, args):
        """Returns (result, gold entry or None, gold position or None)."""
        q = args["query"]
        L = self.lang
        gold = next((e for e in self.entries if e["term"][L] == q), None)
        if gold is None and not self.exact:
            gold = next((e for e in self.entries if q in e.get("variants", {}).get(L, [])), None)
        if gold is None and self.exact:
            return {"query": q, "total": 0, "results": []}, None, None
        picks, pos = rank(self.entries, lambda e: e["term"][L], gold, q, self.name,
                          args.get("max_results"), related_only=gold is None)
        if self.snippets:
            res = [{"id": self.entry_id(e), "term": e["term"][L], "snippet": cut(e["definition"][L])} for e in picks]
        else:
            res = [{"term": e["term"][L], "definition": e["definition"][L]} for e in picks]
        return {"query": q, "total": len(res), "results": res}, gold, pos

    def call(self, args):
        return self.search(args)[0]


class FetchEntry:
    def __init__(self, name, param, pool):
        self.name, self.param = name, param
        self.by_id = {}
        for e in pool:
            if e["internal"]:
                for L in e["definition"]:
                    if L in e["term"] and L != "en":
                        self.by_id[opaque_id("GL", f"{e['id']}:{L}")] = (e, L)

    @classmethod
    def random(cls, rng, names, pool):
        return cls(rng.choice(names), rng.choice(["entry_id", "id"]), pool)

    @classmethod
    def from_spec(cls, f, pool):
        return cls(f["name"], next(iter(f["parameters"]["properties"])), pool)

    @property
    def spec(self):
        return fn({"name": self.name, "description": FETCH_DESC, "parameters": {"type": "object", "properties": {
            self.param: {"type": "string", "description": "Entry id from the search results"}}, "required": [self.param]}})

    def args(self, eid):
        return {self.param: eid}

    def call(self, args):
        hit = self.by_id.get(str(args.get(self.param, "")).strip())
        if not hit:
            return {"error": "no entry with this id"}
        e, L = hit
        return {"id": args[self.param].strip(), "term": e["term"][L], "definition": e["definition"][L]}


# ---------------------------------------------------------------- general knowledge base

class KBSearch:
    def __init__(self, name, articles, snippets, with_limit):
        self.name, self.snippets, self.with_limit = name, snippets, with_limit
        self.articles = sorted(articles, key=lambda a: a["id"])

    @classmethod
    def random(cls, rng, names, articles, snippets):
        return cls(rng.choice(names), articles, snippets, rng.random() < 0.5)

    @classmethod
    def from_spec(cls, f, articles):
        return cls(f["name"], articles, f.get("description") == KB_SEARCH_DESC[True], "top_k" in f["parameters"]["properties"])

    @property
    def spec(self):
        props = {"query": {"type": "string", "description": "Search query"}}
        if self.with_limit:
            props["top_k"] = {"type": "integer", "description": "Number of results", "default": 5}
        return fn({"name": self.name, "description": KB_SEARCH_DESC[self.snippets],
                   "parameters": {"type": "object", "properties": props, "required": ["query"]}})

    def args(self, query):
        return {"query": query}

    @staticmethod
    def article_id(a, L):
        return opaque_id("KB", f"{a['id']}:{L}")

    def search(self, args):
        q = args["query"]
        L = script_lang(q)
        ql = q.lower()
        matches = [a for a in self.articles if a["title"][L].lower() in ql]
        gold = max(matches, key=lambda a: len(a["title"][L])) if matches else None
        picks, pos = rank(self.articles, lambda a: a["title"][L], gold, q, self.name, args.get("top_k"))
        if self.snippets:
            res = [{"id": self.article_id(a, L), "title": a["title"][L], "snippet": a["text"][L].split(". ")[0].rstrip(".") + "…"}
                   for a in picks]
        else:
            res = [{"title": a["title"][L], "text": a["text"][L]} for a in picks]
        return {"query": q, "results": res}, gold, pos

    def call(self, args):
        return self.search(args)[0]


class KBFetch:
    def __init__(self, name, param, articles):
        self.name, self.param = name, param
        self.by_id = {KBSearch.article_id(a, L): (a, L) for a in articles for L in a["title"]}

    @classmethod
    def random(cls, rng, names, articles):
        return cls(rng.choice(names), rng.choice(["article_id", "id"]), articles)

    @classmethod
    def from_spec(cls, f, articles):
        return cls(f["name"], next(iter(f["parameters"]["properties"])), articles)

    @property
    def spec(self):
        return fn({"name": self.name, "description": KB_FETCH_DESC, "parameters": {"type": "object", "properties": {
            self.param: {"type": "string", "description": "Article id from the search results"}}, "required": [self.param]}})

    def args(self, aid):
        return {self.param: aid}

    def call(self, args):
        hit = self.by_id.get(str(args.get(self.param, "")).strip())
        if not hit:
            return {"error": "no article with this id"}
        a, L = hit
        return {"id": args[self.param].strip(), "title": a["title"][L], "text": a["text"][L]}


# ---------------------------------------------------------------- listing

class ListTool:
    def __init__(self, name, pool):
        self.name = name
        self.entries = [e for e in pool if not e["internal"]]

    @classmethod
    def random(cls, rng, pool):
        return cls(rng.choice(LIST_NAMES), pool)

    @property
    def spec(self):
        return fn({"name": self.name, "description": LIST_DESC, "parameters": {"type": "object", "properties": {
            "domain": {"type": "string", "enum": sorted({e["domain"] for e in self.entries})},
            "language": {"type": "string", "enum": LANGS}}, "required": ["domain", "language"]}})

    def call(self, args):
        dom, L = args["domain"], args["language"]
        return {"domain": dom, "terms": [e["term"][L] for e in self.entries if e["domain"] == dom and L in e["term"]]}


def from_spec(f, pool, articles):
    """Rebuild a tool from its function spec (the eval registry's entry point); None if unknown."""
    name = f["name"]
    if name in BILINGUAL_NAMES:
        return Bilingual.from_spec(f, pool)
    if name in INTERNAL_NAMES:
        return InternalSearch.from_spec(f, pool)
    if name in FETCH_NAMES:
        return FetchEntry.from_spec(f, pool)
    if name in KB_SEARCH_NAMES:
        return KBSearch.from_spec(f, articles)
    if name in KB_FETCH_NAMES:
        return KBFetch.from_spec(f, articles)
    if name in LIST_NAMES:
        return ListTool(name, pool)
    return None
