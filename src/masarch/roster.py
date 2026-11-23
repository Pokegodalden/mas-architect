"""Roster: the agents available to staff the MAS.

Three input styles are supported and can be combined:

* structured YAML/JSON (``agents: [...]``)
* free text ("Claude Opus for planning and review, GPT mini for cheap coding...")
* auto-discovery of coding-agent CLIs on PATH, provider API keys and installed frameworks
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from .knowledge import FRAMEWORKS
from .llm import KEY_ENV, LLM, LLMError
from .models import CAPABILITIES, Agent, Level

ALL_CAPS = list(CAPABILITIES)
CODING_AGENT_CAPS = ["planning", "architecture", "coding", "review", "testing", "research", "docs", "devops"]

# name/model substring -> (provider, strength, cost)
MODEL_HINTS: list[tuple[str, tuple[str, str, str]]] = [
    (r"mythos", ("anthropic", "high", "high")), (r"opus", ("anthropic", "high", "high")),
    (r"sonnet", ("anthropic", "high", "medium")), (r"haiku", ("anthropic", "low", "low")),
    (r"claude", ("anthropic", "high", "medium")),
    (r"gpt-?\d[\w.]*-?(nano)", ("openai", "low", "low")), (r"gpt-?\d[\w.]*-?(mini)", ("openai", "medium", "low")),
    (r"\bo\d(-pro)?\b|gpt-?5", ("openai", "high", "high")), (r"gpt-?4", ("openai", "medium", "medium")),
    (r"codex", ("openai", "high", "medium")), (r"gpt|openai", ("openai", "medium", "medium")),
    (r"gemini[\w.\- ]*(flash[- ]?lite)", ("google", "low", "low")), (r"gemini[\w.\- ]*flash", ("google", "medium", "low")),
    (r"gemini[\w.\- ]*(pro|ultra)", ("google", "high", "medium")), (r"gemini", ("google", "medium", "medium")),
    (r"deepseek|qwen|kimi|glm|mistral|llama|gemma|phi", ("other", "medium", "low")),
    (r"ollama|local|lm ?studio|vllm", ("local", "low", "low")),
]

CODING_AGENTS = {
    # name -> (binary candidates, provider)
    "Claude Code": (("claude",), "anthropic"), "OpenAI Codex CLI": (("codex",), "openai"),
    "Gemini CLI": (("gemini",), "google"), "Aider": (("aider",), "other"), "Goose": (("goose",), "other"),
    "Cursor Agent": (("cursor-agent",), "other"), "OpenCode": (("opencode",), "other"),
    "GitHub Copilot CLI": (("copilot",), "openai"), "Antigravity": (("antigravity",), "google"),
}
CODING_AGENT_PAT = r"claude code|codex|gemini cli|aider|goose|cursor|opencode|copilot|devin|antigravity|windsurf|cline|roo|jules|amp\b"

CAP_KEYWORDS = {
    "planning": r"plan|orchestrat|manag|lead|coordinat|decompos|pm\b",
    "requirements": r"requirement|prd|product|spec",
    "architecture": r"architect|system design|design doc",
    "coding": r"cod(e|ing)|implement|develop|program|engineer|build",
    "review": r"review|critic|audit|verif",
    "testing": r"test|qa\b|quality",
    "research": r"research|search|investigat|browse|web",
    "design": r"\bui\b|\bux\b|visual|figma|frontend design|design(er)?\b",
    "docs": r"doc(s|umentation)|writ(e|ing)|technical writ",
    "devops": r"devops|deploy|ci/cd|infra|kubernetes|docker|terraform",
    "security": r"security|pentest|threat|vulnerab",
    "data": r"\bdata\b|analytics|\bml\b|machine learning|sql|etl",
}


def infer_model_traits(text: str) -> tuple[str, Level, Level]:
    t = text.lower()
    for pat, (prov, strength, cost) in MODEL_HINTS:
        if re.search(pat, t):
            return prov, Level(strength), Level(cost)
    return "other", Level.MEDIUM, Level.MEDIUM


def infer_caps(text: str) -> list[str]:
    t = text.lower()
    return [c for c, p in CAP_KEYWORDS.items() if re.search(p, t)]


def _normalise(raw: dict[str, Any], source: str) -> Agent:
    name = str(raw.get("name") or raw.get("model") or "agent")
    model = str(raw.get("model", ""))
    kind = str(raw.get("kind") or ("coding_agent" if re.search(CODING_AGENT_PAT, f"{name} {model}", re.I) else "llm"))
    prov, strength, cost = infer_model_traits(f"{name} {model}")
    caps = raw.get("capabilities") or raw.get("skills") or []
    if isinstance(caps, str):
        caps = [c.strip() for c in caps.split(",")]
    caps = [c.lower() for c in caps if c]
    unknown = [c for c in caps if c not in ALL_CAPS]
    caps = [c for c in caps if c in ALL_CAPS] + [c for u in unknown for c in infer_caps(u) if c not in caps]
    if not caps:
        caps = CODING_AGENT_CAPS[:] if kind == "coding_agent" else (["coding", "review", "planning", "research", "docs"] if kind == "llm" else [])
    return Agent(
        name=name, kind=kind, model=model, provider=str(raw.get("provider") or prov),
        capabilities=list(dict.fromkeys(caps)), tools=list(raw.get("tools", [])),
        strength=Level(str(raw.get("strength", strength.value)).lower()),
        cost_tier=Level(str(raw.get("cost_tier", raw.get("cost", cost.value))).lower()),
        can_write=bool(raw.get("can_write", True)),
        max_parallel=int(raw.get("max_parallel", 1)), notes=str(raw.get("notes", "")), source=source,
    )


def load_structured(path: str) -> list[Agent]:
    data = yaml.safe_load(Path(path).read_text())  # YAML is a superset of JSON
    items = data.get("agents", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected a list of agents or a mapping with an 'agents' list")
    return [_normalise(i if isinstance(i, dict) else {"name": str(i)}, "roster") for i in items]


def parse_freetext(text: str, llm: LLM | None = None) -> list[Agent]:
    """Parse a free-text roster. Uses the LLM when available, else line heuristics."""
    if llm is not None:
        try:
            d = llm.complete_json(
                "Extract the list of available AI agents/models/humans from the text.",
                "Return JSON {\"agents\": [{name, kind (llm|coding_agent|framework_agent|human), model, provider, "
                f"capabilities (subset of {ALL_CAPS}), strength (low|medium|high), cost_tier (low|medium|high), "
                f"can_write (bool), max_parallel (int), notes}}]}}.\n\nTEXT:\n{text}",
            )
            return [_normalise(a, "freetext") for a in d.get("agents", [])]
        except (LLMError, ValueError, TypeError):
            pass
    agents = []
    for line in re.split(r"\n+|;\s*", text):
        line = re.sub(r"^([-*+]|\d+[.)])\s+", "", line.strip())
        if len(line) < 3:
            continue
        name = re.split(r"\s*[:(—–-]\s+|\s+(for|to|as|that|which|handles?)\s+", line, maxsplit=1)[0].strip() or line[:30]
        caps = infer_caps(line[len(name):]) or None
        kind = "human" if re.search(r"\b(me|myself|human|i will|developer \(human\))\b", line, re.I) else None
        raw: dict[str, Any] = {"name": name, "model": name, "capabilities": caps or []}
        if kind:
            raw["kind"] = kind
        if re.search(r"read[- ]only|cannot write|no write", line, re.I):
            raw["can_write"] = False
        if re.search(r"\bcheap\b|\bfree\b|\blow[- ]cost\b", line, re.I):
            raw["cost_tier"] = "low"
        if re.search(r"\bexpensive\b|\bpricey\b", line, re.I):
            raw["cost_tier"] = "high"
        m = re.search(r"(\d+)\s*(parallel|instances|copies|x\b)", line, re.I)
        if m:
            raw["max_parallel"] = int(m.group(1))
        agents.append(_normalise(raw, "freetext"))
    return agents


def discover() -> tuple[list[Agent], set[str]]:
    """Find coding-agent CLIs on PATH, provider keys in env, and installed frameworks."""
    found: list[Agent] = []
    for name, (bins, prov) in CODING_AGENTS.items():
        if any(shutil.which(b) for b in bins):
            found.append(_normalise({"name": name, "kind": "coding_agent", "provider": prov,
                                     "max_parallel": 4, "notes": "discovered on PATH"}, "discovered"))
    defaults = {"anthropic": [("claude-opus", "high", "high"), ("claude-haiku", "low", "low")],
                "openai": [("gpt-5", "high", "high"), ("gpt-5-mini", "medium", "low")],
                "gemini": [("gemini-pro", "high", "medium"), ("gemini-flash", "medium", "low")]}
    for prov, envs in KEY_ENV.items():
        if any(os.environ.get(e) for e in envs):
            for model, strength, cost in defaults[prov]:
                found.append(_normalise({"name": f"{model} (API)", "model": model, "strength": strength, "cost_tier": cost,
                                         "max_parallel": 8, "notes": f"API key found for {prov}"}, "discovered"))
    installed = set()
    for key, fw in FRAMEWORKS.items():
        for mod in fw.import_names:
            try:
                if importlib.util.find_spec(mod) is not None:
                    installed.add(key)
            except (ModuleNotFoundError, ValueError):
                pass
    return found, installed


def default_roster() -> list[Agent]:
    """Placeholder roster used when nothing is supplied, so the tool still produces a plan."""
    return [
        _normalise({"name": "strong-model", "model": "frontier (e.g. Opus / GPT-5 / Gemini Pro)", "strength": "high",
                    "cost_tier": "high", "capabilities": ["planning", "architecture", "review", "security", "coding", "research"],
                    "max_parallel": 2, "provider": "other"}, "default"),
        _normalise({"name": "fast-model", "model": "mid/small (e.g. Sonnet / GPT mini / Gemini Flash)", "strength": "medium",
                    "cost_tier": "low", "capabilities": ["coding", "testing", "docs", "research", "design", "devops", "data"],
                    "max_parallel": 6, "provider": "other"}, "default"),
    ]


def build_roster(structured: list[str] | None = None, freetext: str | None = None, do_discover: bool = False,
                 llm: LLM | None = None) -> tuple[list[Agent], set[str], list[str]]:
    agents: list[Agent] = []
    warnings: list[str] = []
    for path in structured or []:
        agents += load_structured(path)
    if freetext:
        text = Path(freetext).read_text() if Path(freetext).is_file() else freetext
        agents += parse_freetext(text, llm)
    installed: set[str] = set()
    if do_discover:
        found, installed = discover()
        known = {a.name.lower() for a in agents}
        agents += [a for a in found if a.name.lower() not in known]
        if not found:
            warnings.append("Auto-discovery found no coding-agent CLIs or provider API keys.")
    if not agents:
        agents = default_roster()
        warnings.append("No agents supplied; using a generic strong/fast placeholder roster. Pass --agents/--agents-text/--discover for a tailored plan.")
    # de-duplicate names
    seen: dict[str, int] = {}
    for a in agents:
        k = a.name.lower()
        if k in seen:
            seen[k] += 1
            a.name = f"{a.name} #{seen[k]}"
        else:
            seen[k] = 1
    return agents, installed, warnings


def roster_to_yaml(agents: list[Agent]) -> str:
    from .models import to_dict
    return yaml.safe_dump({"agents": [to_dict(a) for a in agents]}, sort_keys=False)


__all__ = ["build_roster", "discover", "parse_freetext", "load_structured", "default_roster", "roster_to_yaml",
           "infer_model_traits"]
