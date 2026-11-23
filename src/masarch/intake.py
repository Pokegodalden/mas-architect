"""Intake: read a project idea of any maturity and derive a ProjectProfile.

Works in two layers:

1. ``heuristic_profile`` – deterministic keyword/structure analysis (always runs).
2. ``llm_profile`` – optional LLM extraction that refines the heuristic guesses.

Explicit user overrides (``apply_overrides``) always win over both.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

from .llm import LLM, LLMError
from .models import Level, Maturity, ProjectProfile

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".yaml", ".yml", ".json", ".adoc", ".org", ""}
MAX_IDEA_BYTES = 512_000
MAX_IDEA_FILES = 100
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", "target", ".next", ".pytest_cache"}

# --------------------------------------------------------------------------- reading


def read_idea(source: str) -> str:
    """Accept raw text, a file path, or a directory (all text docs concatenated).

    A directory lets users drop in PRD.md, URD.md, notes.txt etc. together.
    """
    p = Path(source).expanduser()
    try:
        is_path = len(source) < 4096 and "\n" not in source and p.exists()
    except OSError:  # e.g. name too long
        is_path = False
    if not is_path:
        return source.strip()
    if p.is_file():
        return p.read_text(errors="replace")[:MAX_IDEA_BYTES].strip()
    chunks = []
    total_bytes = 0
    file_count = 0
    for dirpath, dirs, files in os.walk(p):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            f = Path(dirpath) / fname
            if f.suffix.lower() not in TEXT_SUFFIXES:
                continue
            body = f.read_text(errors="replace").strip()
            chunks.append(f"\n\n<!-- file: {f.relative_to(p)} -->\n{body}")
            total_bytes += len(body)
            file_count += 1
            if total_bytes >= MAX_IDEA_BYTES or file_count >= MAX_IDEA_FILES:
                break
        if total_bytes >= MAX_IDEA_BYTES or file_count >= MAX_IDEA_FILES:
            break
    if not chunks:
        raise ValueError(f"No readable text documents found in {p}")
    return "".join(chunks)[:MAX_IDEA_BYTES].strip()


# --------------------------------------------------------------------------- keyword tables

SPEC_MARKERS = {
    "requirements": r"\brequirements?\b", "user_stories": r"\buser stor(y|ies)\b|\bas an? [\w\s]{2,30}, i want\b",
    "acceptance": r"\bacceptance criteria\b|\bdefinition of done\b", "nfr": r"\bnon[- ]functional\b|\bperformance\b|\blatency\b|\bscalab",
    "personas": r"\bpersonas?\b|\btarget (users|audience)\b|\buser (types|roles)\b", "scope": r"\bout of scope\b|\bin scope\b|\bnon[- ]goals?\b",
    "metrics": r"\bsuccess metrics?\b|\bkpis?\b|\bokrs?\b", "milestones": r"\bmilestones?\b|\broadmap\b|\bphases?\b",
    "architecture": r"\barchitecture\b|\btech(nical)? stack\b|\bdata model\b|\bapi (design|spec)\b",
    "prd": r"\bprd\b|\burd\b|\bsrs\b|\bproduct requirements\b|\buser requirements\b",
}

PROJECT_TYPES = {
    "web_app": r"\bweb ?(app|site|application|platform)\b|\bdashboard\b|\bsaas\b|\bfrontend\b|\breact\b|\bnext\.?js\b|\bvue\b|\bsvelte\b|\blanding page\b",
    "api": r"\bapi\b|\bbackend\b|\brest\b|\bgraphql\b|\bmicroservices?\b|\bendpoints?\b|\bgrpc\b",
    "mobile": r"\bmobile\b|\bios\b|\bandroid\b|\breact native\b|\bflutter\b|\bswiftui\b",
    "cli": r"\bcli\b|\bcommand[- ]line\b|\bterminal tool\b",
    "library": r"\blibrary\b|\bsdk\b|\bpackage\b|\bframework for\b|\bplugin\b",
    "data_pipeline": r"\betl\b|\bdata pipeline\b|\bdata ingest(ion)?\b|\bwarehouse\b|\bscrap(e|er|ing)\b|\bairflow\b|\bspark\b",
    "ml": r"\bmachine learning\b|\bml\b|\bmodel training\b|\bfine[- ]tun|\brag\b|\bllm\b|\bembedding|\bclassifier\b|\brecommend",
    "game": r"\bgame\b|\bunity\b|\bgodot\b|\bunreal\b|\bmultiplayer\b",
    "infra": r"\binfrastructure\b|\bterraform\b|\bkubernetes\b|\bk8s\b|\bdevops\b|\bci/cd\b",
    "research": r"\bresearch\b|\bliterature\b|\binvestigat|\bfeasibility\b|\bbenchmark(ing)? (options|alternatives)\b",
    "desktop": r"\bdesktop app\b|\belectron\b|\btauri\b",
    "embedded": r"\bembedded\b|\bfirmware\b|\bmicrocontroller\b|\barduino\b|\besp32\b",
}

LANGUAGES = {
    "python": r"\bpython\b|\bdjango\b|\bfastapi\b|\bflask\b|\bpandas\b|\bpytorch\b",
    "typescript": r"\btypescript\b|\bnext\.?js\b|\bnestjs\b|\bdeno\b|\bangular\b",
    "javascript": r"\bjavascript\b|\bnode(\.js)?\b|\breact\b|\bvue\b|\bsvelte\b|\bexpress\b",
    "go": r"\bgolang\b|\bgo (service|backend|binary)\b|\bwritten in go\b",
    "rust": r"\brust\b|\bcargo\b|\btokio\b",
    "java": r"\bjava\b|\bspring\b",
    "kotlin": r"\bkotlin\b",
    "swift": r"\bswift(ui)?\b",
    "csharp": r"\bc#|\.net\b|\bdotnet\b|\basp\.net\b|\bblazor\b",
    "dart": r"\bdart\b|\bflutter\b",
    "cpp": r"\bc\+\+|\bcpp\b",
    "sql": r"\bpostgres(ql)?\b|\bmysql\b|\bsqlite\b|\bsql\b",
}

COMPONENTS = {
    "frontend": r"\bfrontend\b|\bfront[- ]end\b|\bui\b|\bweb client\b|\breact\b|\bvue\b",
    "backend_api": r"\bbackend\b|\bback[- ]end\b|\bapi\b|\bserver\b",
    "database": r"\bdatabase\b|\bpostgres|\bmysql\b|\bmongo|\bdata model\b|\bschema\b",
    "auth": r"\bauth(entication|orization)?\b|\blog ?in\b|\bsign[- ]?up\b|\bsso\b|\boauth\b",
    "payments": r"\bpayments?\b|\bstripe\b|\bbilling\b|\bsubscriptions?\b|\bcheckout\b",
    "notifications": r"\bnotifications?\b|\bemails?\b|\bpush\b|\bsms\b",
    "search": r"\bsearch\b|\bfilter(ing)?\b|\belasticsearch\b",
    "analytics": r"\banalytics\b|\breport(s|ing)\b|\bmetrics dashboard\b",
    "admin": r"\badmin (panel|dashboard|console)\b|\bback ?office\b",
    "mobile_app": r"\bmobile app\b|\bios\b|\bandroid\b",
    "ml_model": r"\bmodel\b.*\b(train|infer)|\brecommendation engine\b|\bclassifier\b|\brag\b|\bllm\b",
    "data_pipeline": r"\bdata pipeline\b|\betl\b|\bdata ingest|\bairflow\b|\bspark\b|\bscrap(e|er|ing)\b",
    "realtime": r"\breal[- ]time\b|\bwebsockets?\b|\bchat\b|\blive\b",
    "integrations": r"\bintegrat(e|ion|ions)\b|\bwebhooks?\b|\bthird[- ]party\b",
    "infra_deploy": r"\bdeploy(ment)?\b|\bdocker\b|\bkubernetes\b|\bci/cd\b|\bterraform\b",
}

COMPLIANCE = {
    "HIPAA": r"\bhipaa\b|\bphi\b|\bpatient (data|records)\b", "PCI-DSS": r"\bpci\b|\bcard ?holder\b",
    "GDPR": r"\bgdpr\b", "SOC2": r"\bsoc ?2\b", "COPPA": r"\bcoppa\b|\bchildren\b", "FERPA": r"\bferpa\b",
}

SIGNALS: dict[str, dict[str, str]] = {
    "size_low": {"p": r"\bmvp\b|\bprototype\b|\bpoc\b|\bproof of concept\b|\bhackathon\b|\bweekend\b|\bsimple\b|\bsmall\b|\btoy\b|\bscript\b"},
    "size_high": {"p": r"\benterprise\b|\bplatform\b|\bmicroservices\b|\bmulti[- ]tenant\b|\bat scale\b|\bmillions of\b|\bmarketplace\b|\becosystem\b|\bmigrat(e|ion)\b"},
    "par_high": {"p": r"\bmicroservices?\b|\bindependent (modules|services|components)\b|\bplugins?\b|\bmodular\b|\bseparate services\b|\bmany (pages|endpoints|integrations)\b"},
    "par_low": {"p": r"\balgorithm\b|\bcompiler\b|\bsingle (script|file|function)\b|\bsolver\b|\bengine\b|\bstep[- ]by[- ]step\b|\bsequential\b"},
    "coupling_high": {"p": r"\bmonolith\b|\bshared state\b|\btightly\b|\bcross[- ]cutting\b|\brefactor\b|\bmigrat(e|ion)\b|\breal[- ]time sync\b|\blegacy\b"},
    "verif_high": {"p": r"\btests?\b|\btest suite\b|\bunit tests?\b|\bbenchmarks?\b|\bspec(ification)? compliance\b|\bcontract\b|\btype[- ]?safe\b|\bopenapi\b|\bdeterministic\b"},
    "verif_low": {"p": r"\bdesign\b|\bux\b|\bbeautiful\b|\baesthetic\b|\bfeel\b|\bcreative\b|\bstory\b|\bcontent\b|\bbrand(ing)?\b|\bdelightful\b"},
    "risk_high": {"p": r"\bpayments?\b|\bbank(ing)?\b|\bfinanc(e|ial)\b|\bmedical\b|\bhealth(care)?\b|\bpatients?\b|\bpii\b|\bpersonal data\b|\bsecurity\b|\bcompliance\b|\blegal\b|\bproduction\b|\bcrypto\b|\bwallet\b|\binsurance\b|\bsafety[- ]critical\b"},
    "risk_low": {"p": r"\bprototype\b|\bhackathon\b|\bpersonal\b|\btoy\b|\blearning project\b|\binternal tool\b|\bdemo\b|\bside project\b|\bsandbox\b"},
    "explore_high": {"p": r"\bresearch\b|\binvestigat|\bexplor(e|ation)\b|\bcompare (options|alternatives)\b|\bfeasibility\b|\bfind (the best|out)\b|\bvulnerabilit|\bscrap(e|ing)\b|\bsurvey\b"},
    "ambig_high": {"p": r"\bnot sure\b|\bunsure\b|\btbd\b|\bmaybe\b|\bsomething like\b|\bsome kind of\b|\bidea\b|\bwhat if\b|\?"},
    "budget_high": {"p": r"\blow budget\b|\bcheap\b|\bcost[- ]sensitive\b|\bfree tier\b|\bhobby\b|\bside project\b|\bminimi[sz]e cost\b|\bbootstrap"},
    "budget_low": {"p": r"\benterprise\b|\bbudget is not\b|\bcost is not\b|\bwell[- ]funded\b"},
    "auto_high": {"p": r"\bovernight\b|\bautonomous(ly)?\b|\bhands[- ]off\b|\bunattended\b|\bwithout (me|supervision)\b|\bfully automat"},
    "auto_low": {"p": r"\breview everything\b|\bapprove\b|\bstep by step with me\b|\bcareful(ly)?\b|\bhuman in the loop\b|\bsign[- ]off\b"},
}


def _hits(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, re.I))


def _first_title(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("<!--") or not s:
            continue
        m = re.match(r"^#{1,3}\s+(.*)", s)
        if m:
            return re.sub(r"^(prd|urd|srs)\s*[:\-–]\s*", "", m.group(1), flags=re.I).strip()[:80]
        if re.match(r"^(title|project|name)\s*:", s, re.I):
            return s.split(":", 1)[1].strip()[:80]
        break
    first = re.split(r"(?<=[.!?])\s", re.sub(r"\s+", " ", re.sub(r"<!--.*?-->", "", text)).strip())[0]
    words = first.split()
    return " ".join(words[:8]).rstrip(".,;:") + ("…" if len(words) > 8 else "")


def _summary(text: str) -> str:
    clean = re.sub(r"<!--.*?-->|^#+.*$|^[-*]\s+", "", text, flags=re.M)
    clean = re.sub(r"\s+", " ", clean).strip()
    sentences = re.split(r"(?<=[.!?])\s", clean)
    return " ".join(sentences[:2])[:400]


def detect_maturity(text: str) -> tuple[Maturity, dict[str, int]]:
    markers = {k: _hits(p, text) for k, p in SPEC_MARKERS.items()}
    present = sum(1 for v in markers.values() if v)
    words = len(text.split())
    headings = len(re.findall(r"^#{1,4}\s", text, re.M))
    if present >= 4 and words >= 300 or markers["prd"] and present >= 3 and words >= 200:
        m = Maturity.SPECIFIED
    elif words < 80 and present < 2 and headings < 2:
        m = Maturity.VAGUE
    else:
        m = Maturity.OUTLINE
    return m, {**markers, "_words": words, "_headings": headings, "_sections_present": present}


def _level(high: float, low: float, default: Level = Level.MEDIUM) -> Level:
    if high > low and high >= 1:
        return Level.HIGH
    if low > high and low >= 1:
        return Level.LOW
    return default


def _strip_out_of_scope(text: str) -> str:
    """Remove Out-of-Scope / Non-Goals sections before keyword extraction."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        s = line.strip()
        h = re.match(r"^#{1,6}\s+(.*)$", s) or re.match(r"^([A-Z][\w /&()-]{2,40}):\s*$", s)
        if h:
            heading = h.group(1).strip()
            skipping = bool(re.search(r"out of scope|non[- ]goals?|exclusions|not in scope", heading, re.I))
            if not skipping:
                out.append(line)
            continue
        if not skipping:
            out.append(line)
    return "\n".join(out)


def heuristic_profile(text: str) -> ProjectProfile:
    """Deterministic profile extraction. Every field is tagged ``heuristic``
    when a signal was found, or ``default`` when it is a pure fallback."""
    prof = ProjectProfile()
    scoped = _strip_out_of_scope(text)
    s = {k: _hits(v["p"], scoped) for k, v in SIGNALS.items()}

    def put(name: str, value: Any, evidence: bool) -> None:
        prof.set(name, value, "heuristic" if evidence else "default")

    put("title", _first_title(text), True)
    put("summary", _summary(text), True)
    maturity, _ = detect_maturity(text)
    put("maturity", maturity, True)

    types = [k for k, p in PROJECT_TYPES.items() if _hits(p, scoped)]
    put("project_types", types or ["web_app"], bool(types))
    langs = [k for k, p in LANGUAGES.items() if _hits(p, scoped)]
    if "typescript" in langs and "javascript" in langs:
        langs.remove("javascript")
    put("languages", langs, bool(langs))
    comps = [k for k, p in COMPONENTS.items() if _hits(p, scoped)]
    put("components", comps, bool(comps))
    put("compliance", [k for k, p in COMPLIANCE.items() if _hits(p, scoped)], True)

    n = len(comps)
    size_hi = s["size_high"] + (1 if n >= 7 else 0) + (1 if len(text.split()) > 1500 else 0)
    size_lo = s["size_low"] + (1 if n <= 2 and maturity != Maturity.SPECIFIED else 0)
    put("size", _level(size_hi, size_lo), bool(size_hi or size_lo))

    par_hi = s["par_high"] + (1 if n >= 5 else 0) + (1 if "research" in types else 0)
    par_lo = s["par_low"] + (1 if n <= 2 else 0)
    put("parallelizability", _level(par_hi, par_lo), bool(par_hi or par_lo))

    coup_hi = s["coupling_high"] + (1 if par_lo > par_hi else 0)
    coup_lo = 1 if par_hi > par_lo + 1 else 0
    put("coupling", _level(coup_hi, coup_lo), bool(coup_hi or coup_lo))

    v_hi = s["verif_high"] + sum(1 for t in ("api", "cli", "library", "data_pipeline") if t in types)
    v_lo = s["verif_low"] + (1 if "game" in types else 0)
    put("verifiability", _level(v_hi, v_lo), bool(v_hi or v_lo))

    amb_base = {Maturity.VAGUE: Level.HIGH, Maturity.OUTLINE: Level.MEDIUM, Maturity.SPECIFIED: Level.LOW}[maturity]
    amb = amb_base
    if s["ambig_high"] >= 3 and amb_base != Level.HIGH:
        amb = Level.MEDIUM if amb_base == Level.LOW else Level.HIGH
    put("ambiguity", amb, True)

    r_hi = s["risk_high"] + 2 * len(prof.compliance) + (1 if "payments" in comps else 0)
    put("risk", _level(r_hi, s["risk_low"]), bool(r_hi or s["risk_low"]))
    put("exploration", _level(s["explore_high"] + (2 if "research" in types else 0), 0, Level.LOW), bool(s["explore_high"]))
    put("budget_sensitivity", _level(s["budget_high"], s["budget_low"]), bool(s["budget_high"] or s["budget_low"]))
    put("autonomy_preference", _level(s["auto_high"], s["auto_low"]), bool(s["auto_high"] or s["auto_low"]))
    return prof


# --------------------------------------------------------------------------- Brownfield repo inspection

_EXT_LANG = {
    ".py": "python", ".ts": "typescript", ".tsx": "typescript", ".js": "javascript", ".jsx": "javascript",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".swift": "swift", ".cs": "csharp",
    ".dart": "dart", ".cpp": "cpp", ".cc": "cpp", ".sql": "sql",
}
MAX_REPO_FILES = 5000


def inspect_repo(repo_path: str) -> dict[str, Any]:
    """Inspect an existing repository to extract ground-truth project signals."""
    root = Path(repo_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"--repo path is not a directory: {repo_path}")

    lang_counts: dict[str, int] = {}
    code_files = 0
    scanned_files = 0
    has_tests = False
    has_ci = (root / ".github" / "workflows").is_dir() or (root / ".gitlab-ci.yml").is_file()
    components: set[str] = set()
    subpackages: set[str] = set()

    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(root)
        for d in dirs:
            low = d.lower()
            if low in ("tests", "test", "__tests__", "spec"):
                has_tests = True
            if len(rel_dir.parts) == 1 and rel_dir.parts[0] in ("apps", "services", "packages", "modules"):
                subpackages.add(d)
            if low in ("frontend", "web", "client", "ui"):
                components.add("frontend")
            elif low in ("backend", "server", "api"):
                components.add("backend_api")
            elif low in ("infra", "terraform", "k8s", "deploy", "helm"):
                components.add("infra_deploy")

        for fname in files:
            scanned_files += 1
            ext = Path(fname).suffix.lower()
            if ext in _EXT_LANG:
                code_files += 1
                lang = _EXT_LANG[ext]
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
                if "test" in fname.lower() or "spec" in fname.lower():
                    has_tests = True
            if fname in ("Dockerfile", "docker-compose.yml", "docker-compose.yaml"):
                components.add("infra_deploy")
            if fname == "tsconfig.json":
                lang_counts["typescript"] = lang_counts.get("typescript", 0) + 5
            if scanned_files >= MAX_REPO_FILES:
                break
        if scanned_files >= MAX_REPO_FILES:
            break

    if "typescript" in lang_counts and "javascript" in lang_counts:
        lang_counts.pop("javascript", None)
    langs = [k for k, _ in sorted(lang_counts.items(), key=lambda kv: kv[1], reverse=True)][:4]

    out: dict[str, Any] = {}
    if langs:
        out["languages"] = langs
    if components or subpackages:
        out["components"] = sorted(components | subpackages)
    if has_tests or has_ci:
        out["verifiability"] = "high"
    if code_files >= 150 or len(subpackages) >= 4:
        out["size"] = "high"
    elif code_files <= 25 and len(subpackages) <= 1:
        out["size"] = "low"
    if len(subpackages) >= 3:
        out["parallelizability"] = "high"
    return out


# --------------------------------------------------------------------------- LLM refinement

PROFILE_SCHEMA_DOC = """Return JSON with these keys (omit a key if the text gives no evidence):
title: short project name
summary: 1-2 sentence summary
maturity: "vague" | "outline" | "specified"   (specified = PRD/URD-level with requirements, users, acceptance criteria)
project_types: list from [web_app, api, mobile, cli, library, data_pipeline, ml, game, infra, research, desktop, embedded]
languages: list of programming languages (lowercase; use "csharp" for C#/.NET)
components: list of major modules/services (snake_case)
size, parallelizability, coupling, verifiability, ambiguity, risk, exploration, budget_sensitivity, autonomy_preference: "low" | "medium" | "high"
  - parallelizability: can components be built independently at the same time?
  - coupling: how interdependent / shared-state heavy is the work?
  - verifiability: can success be checked automatically (tests, benchmarks, schemas)?
  - risk: cost of mistakes (money, PII, health, security, compliance, production)
  - exploration: open-ended research/search component
  - autonomy_preference: how hands-off the user wants to be
compliance: list like ["HIPAA","GDPR"]
evidence: object mapping each key you set to a short quote or reason"""


def llm_profile(text: str, llm: LLM, base: ProjectProfile) -> tuple[ProjectProfile, dict[str, str]]:
    """Ask the LLM to refine the heuristic profile. Fields it sets get provenance ``llm``."""
    system = ("You analyse software project ideas to configure a multi-agent development system. "
              "Be calibrated: only set a field when the text supports it.")
    user = f"{PROFILE_SCHEMA_DOC}\n\nHeuristic first guess (may be wrong):\n{json.dumps(_profile_brief(base))}\n\nPROJECT TEXT:\n<<<\n{text[:24000]}\n>>>"
    try:
        data = llm.complete_json(system, user)
    except (LLMError, KeyError, ValueError) as e:
        return base, {"_error": str(e)}
    evidence = data.pop("evidence", {}) or {}
    apply_overrides(base, data, source="llm")
    return base, {k: str(v) for k, v in evidence.items()}


def _profile_brief(p: ProjectProfile) -> dict[str, Any]:
    from .models import to_dict
    d = to_dict(p)
    d.pop("provenance", None)
    return d


def apply_overrides(profile: ProjectProfile, overrides: dict[str, Any] | None, source: str = "user") -> list[str]:
    """Apply a dict of field overrides; returns warnings for unknown/invalid keys."""
    warnings: list[str] = []
    for k, v in (overrides or {}).items():
        if not hasattr(profile, k) or k == "provenance":
            warnings.append(f"Unknown profile field '{k}' ignored")
            continue
        if v is None or v == "" or v == []:
            continue
        try:
            profile.set(k, v, source)
        except ValueError:
            warnings.append(f"Invalid value {v!r} for '{k}' ignored")
    return warnings


def load_overrides(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text()
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError("Profile overrides file must contain a mapping")
    return data.get("profile", data)
