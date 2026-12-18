"""Tool registry for the glossary tools, backed by a glossary JSON file and the knowledge-base facts.

A registry module only needs `resolve(spec) -> callable | None`: given a tool spec from a task,
return a function that takes the call's arguments (dict) and returns the tool result (str, or
anything JSON-serialisable), or None if this registry cannot run that tool. For your own internal
tools, write a module like this one that calls the real tool (HTTP, MCP, DB query) by name.

The tools are the generator's own implementations (glossary/glossary_tools.py), rebuilt from each
task's spec, so live results match the eval file. $GLOSSARY_PATH points at the glossary (default
glossary/seed_glossary.json); $GLOSSARY_CONFIG at the generator's glossary_config.json when the data
was generated with non-default ranking settings.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "glossary"))
import glossary_tools as gt  # noqa: E402
import kb_facts  # noqa: E402

_state = {}


def _load():
    if not _state:
        path = os.environ.get("GLOSSARY_PATH", os.path.join(ROOT, "glossary", "seed_glossary.json"))
        _state["entries"] = json.load(open(path, encoding="utf-8"))
        _state["articles"] = kb_facts.articles()
        cfg = os.environ.get("GLOSSARY_CONFIG")
        if cfg:
            gt.configure(**json.load(open(cfg, encoding="utf-8")).get("ranking", {}))
    return _state


def resolve(spec):
    s = _load()
    tool = gt.from_spec(spec.get("function", spec), s["entries"], s["articles"])
    return tool.call if tool else None
