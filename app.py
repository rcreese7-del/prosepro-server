"""ProSe Pro API — single-file flattened build for manual upload.

Generated from server/app/*.py. Identical behavior; intra-package
imports resolved. Run with: uvicorn app:app --host 0.0.0.0 --port 7860
"""
from __future__ import annotations

# ============================================================
# module: sessions.py (flattened)
# ============================================================
"""JSON file session store for the drafting + adversary loop.

Sessions live under <server>/data/sessions/<session_id>.json and hold the
full round history: every draft version, every attack, every hardening
report, with timestamps and round numbers.

There is no git repo here; the data/ directory is runtime state and must
never be copied into a commit. Atomic writes (temp file + rename) avoid
half-written sessions if the server restarts mid-write.
"""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data" / "sessions"  # flat layout: app.py is at repo root


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _session_path(session_id: str) -> Path:
    return DATA_DIR / f"{session_id}.json"


def _blank_session(session_id: str) -> dict:
    now = _utcnow()
    return {
        "session_id": session_id,
        "created_at": now,
        "updated_at": now,
        "round": 0,
        "objective": None,
        "jurisdiction_state": None,
        "court": None,
        "language": None,
        "model": None,
        "events": [],
    }


def get_or_create(session_id: str | None) -> dict:
    """Return the stored session, or create a new one (with the given id,
    or a fresh uuid4 when session_id is None). Never returns None."""
    if session_id:
        path = _session_path(session_id)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass  # corrupt file -> start fresh under the same id
        session = _blank_session(session_id)
        save(session)
        return session
    return new_session()


def new_session() -> dict:
    session = _blank_session(str(uuid.uuid4()))
    save(session)
    return session


def save(session: dict) -> None:
    """Persist a session dict atomically."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _session_path(session["session_id"])
    tmp = path.with_suffix(".json.tmp")
    session["updated_at"] = _utcnow()
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(session, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def add_event(session: dict, event_type: str, round: int, data: dict) -> None:
    """Append one round-history event and persist."""
    session["events"].append(
        {
            "ts": _utcnow(),
            "type": event_type,
            "round": round,
            "data": data,
        }
    )
    session["round"] = round
    save(session)

# ============================================================
# module: extract.py (flattened)
# ============================================================
"""Text extraction for supported document types."""

import io


class ExtractionError(Exception):
    """Raised when a document yields no usable text."""


def _extract_pdf(raw: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)


def _extract_docx(raw: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(raw))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text.strip())
    return "\n".join(parts)


def _extract_txt(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".txt": _extract_txt,
}


def extract_text(ext: str, raw: bytes) -> str:
    """Extract plain text from ``raw`` bytes of type ``ext``.

    Raises ExtractionError when nothing usable can be extracted
    (empty file, scanned-image PDF with no text layer, corrupt file, ...).
    """
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise ExtractionError(f"Unsupported file type '{ext}'.")
    if not raw:
        raise ExtractionError("The uploaded file is empty.")
    try:
        text = extractor(raw)
    except Exception:
        raise ExtractionError(
            "Could not extract text from the document. "
            "It may be corrupt or in an unsupported format."
        )
    text = (text or "").strip()
    if not text:
        raise ExtractionError(
            "No readable text found in the document. "
            "Scanned images without a text layer are not supported."
        )
    return text

# ============================================================
# module: ai.py (flattened)
# ============================================================
"""Shared helpers for calling Anthropic from the new draft/adversary endpoints.

Auth — two paths, chosen at request time:
  1. ANTHROPIC_API_KEY env var set (e.g. Hugging Face Space): the key is
     sent directly as an ``x-api-key`` header to api.anthropic.com. The key
     is never logged, echoed, or written anywhere.
  2. Env var absent (local sandbox dev): the same surrogate-credential
     mechanism as the ~/workspace/skills/anthropic/bin/anthropic CLI — the
     helpers in /opt/hatch/skills/skill-creator/bin/dynamic_credentials.py
     attach an ``hsurr:*`` surrogate that authd swaps for the real key at
     request time. Only api.anthropic.com is ever contacted, and no API key
     is handled here, ever. (See ~/workspace/skills/anthropic/SKILL.md.)

Why not just shell out to the CLI here? The CLI hardcodes max_tokens=1024
with no flag to raise it, and draft/adversary JSON reliably exceeds that,
so outputs truncate mid-object and fail JSON parsing. This module keeps
the CLI's model default and request shape but raises max_tokens
(PROSEPRO_MAX_TOKENS, default 4096) for the long-form endpoints.
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request

CREDENTIAL_NAME = "custom.anthropic"
ALLOWED_HOSTS = ["api.anthropic.com"]
MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TIMEOUT = 180

MAX_ADVERSARY_ROUNDS = 10

# Sandbox-only path for the surrogate helpers; imported lazily so the
# module loads fine on hosts (e.g. Hugging Face) where this file
# does not exist. Only used when ANTHROPIC_API_KEY is absent.
_SURROGATE_IMPORT_DIR = "/opt/hatch/skills/skill-creator/bin"


class AIServiceError(Exception):
    """Raised when the AI step fails (safe to surface as HTTP 502)."""


def resolve_model(explicit: str | None = None) -> str:
    """Model resolution order: explicit param -> PROSEPRO_MODEL env -> default."""
    return explicit or os.environ.get("PROSEPRO_MODEL") or DEFAULT_MODEL


def _resolve_max_tokens() -> int:
    try:
        return max(1024, int(os.environ.get("PROSEPRO_MAX_TOKENS", DEFAULT_MAX_TOKENS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_TOKENS


def _api_key_from_env() -> str | None:
    """Return ANTHROPIC_API_KEY when set and non-blank, else None.

    The value is only ever passed as an HTTP header; it is never logged,
    echoed, or returned in any response.
    """
    return os.environ.get("ANTHROPIC_API_KEY") or None


def _add_surrogate_auth(req: urllib.request.Request) -> None:
    """Attach the sandbox surrogate credential to an outgoing request.

    Lazily imported: only used on the local dev path (no ANTHROPIC_API_KEY),
    so the module imports cleanly on hosts where the helpers don't exist.
    """
    if _SURROGATE_IMPORT_DIR not in sys.path:
        sys.path.insert(0, _SURROGATE_IMPORT_DIR)
    from dynamic_credentials import add_surrogate_to_request

    add_surrogate_to_request(req, CREDENTIAL_NAME, allowed_hosts=ALLOWED_HOSTS)


def run_prompt(prompt: str, model: str | None = None, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Send one prompt to the Anthropic Messages API and return the reply text.

    Auth path is chosen at request time: ANTHROPIC_API_KEY when set
    (Hugging Face / production), sandbox surrogate auth otherwise.
    """
    data = {
        "model": resolve_model(model),
        "max_tokens": _resolve_max_tokens(),
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    api_key = _api_key_from_env()
    if api_key:
        headers["x-api-key"] = api_key
    req = urllib.request.Request(
        MESSAGES_URL,
        data=json.dumps(data).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    if not api_key:
        _add_surrogate_auth(req)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise AIServiceError(
                "AI service is temporarily rate limited. Please try again shortly."
            )
        detail = e.read().decode("utf-8", "replace")[:300]
        raise AIServiceError(f"AI service returned HTTP {e.code}: {detail}")
    except TimeoutError:
        raise AIServiceError("AI service timed out. Please try again.")
    except Exception as e:
        raise AIServiceError(f"AI service request failed: {type(e).__name__}.")

    parts = []
    for block in payload.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    text = "".join(parts).strip()
    stop = payload.get("stop_reason")
    if not text:
        raise AIServiceError(
            "AI service returned an empty response. Please try again."
        )
    if stop == "max_tokens":
        raise AIServiceError(
            "AI service response was cut off (output limit). Try a shorter "
            "request or raise PROSEPRO_MAX_TOKENS."
        )
    return text


def strip_code_fences(raw: str) -> str:
    """Tolerate the model wrapping JSON in ```json ... ``` fences."""
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1) if match else text


def parse_json_response(raw: str, required_keys: tuple[str, ...], what: str) -> dict:
    """Parse tolerant JSON from the model and check required keys are present."""
    try:
        payload = json.loads(strip_code_fences(raw))
    except json.JSONDecodeError:
        raise AIServiceError(
            f"AI service returned an unreadable response for {what}. Please try again."
        )
    if not isinstance(payload, dict):
        raise AIServiceError(
            f"AI service returned a non-JSON-object response for {what}."
        )
    for key in required_keys:
        if key not in payload:
            raise AIServiceError(
                f"AI service response for {what} was missing the key '{key}'."
            )
    return payload

# ============================================================
# module: lang.py (flattened)
# ============================================================
"""Output-language support for the ProSe Pro API.

The client sends a language code with every AI call; the prompts then
instruct the model to respond fully in that language. The launch set is
fixed (the owner's Nov 24, 2026 language list). Unknown or missing codes
fall back to English so older clients keep working unchanged.

The not-a-lawyer disclaimer is part of every API response; the strings
below are careful human-grade translations of the canonical English
line, one per launch language — never machine-generated at runtime.
"""

# code -> (English name used in prompts, prompt-facing instruction name)
LANGUAGES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "tl": "Tagalog",
    "zh": "Mandarin Chinese (Simplified Chinese)",
    "vi": "Vietnamese",
    "ar": "Arabic",
    "fr": "French",
    "ko": "Korean",
    "ru": "Russian",
    "pt": "Portuguese",
}

# Canonical disclaimer, carefully translated per launch language.
DISCLAIMERS: dict[str, str] = {
    "en": "General legal information only — not legal advice. Consult a licensed attorney.",
    "es": "Solo información legal general — no es asesoramiento legal. Consulte a un abogado con licencia.",
    "tl": "Pangkalahatang impormasyong legal lamang — hindi ito payong legal. Kumonsulta sa isang lisensyadong abogado.",
    "zh": "仅供一般法律信息参考 — 不构成法律建议。请咨询持牌律师。",
    "vi": "Chỉ là thông tin pháp lý chung — không phải tư vấn pháp lý. Hãy tham khảo ý kiến của luật sư có giấy phép hành nghề.",
    "ar": "معلومات قانونية عامة فقط — وليست استشارة قانونية. استشر محاميًا مرخصًا.",
    "fr": "Informations juridiques générales uniquement — ceci ne constitue pas un avis juridique. Consultez un avocat agréé.",
    "ko": "일반적인 법률 정보일 뿐 법률 자문이 아닙니다. 자격을 갖춘 변호사와 상담하십시오.",
    "ru": "Только общая юридическая информация — не является юридической консультацией. Обратитесь к лицензированному адвокату.",
    "pt": "Apenas informações jurídicas gerais — não constitui aconselhamento jurídico. Consulte um advogado licenciado.",
}


def normalize_language(raw: str | None) -> str:
    """Map any incoming value to a supported code; default English."""
    if not raw or not isinstance(raw, str):
        return "en"
    code = raw.strip().lower().replace("_", "-")
    if code in LANGUAGES:
        return code
    # Tolerate regional variants like "es-MX" / "pt-BR" / "zh-CN".
    base = code.split("-", 1)[0]
    return base if base in LANGUAGES else "en"


def language_name(code: str) -> str:
    return LANGUAGES.get(normalize_language(code), "English")


def disclaimer_for(code: str | None) -> str:
    return DISCLAIMERS[normalize_language(code)]


def language_instruction(code: str, *, json_note: bool = True) -> str:
    """Prompt block instructing the model to answer fully in the language.

    Empty for English (the prompts' native language). Enum/structural
    values (JSON keys, severity, category, status codes) always stay in
    English — only human-readable content is localized.
    """
    code = normalize_language(code)
    if code == "en":
        return ""
    name = LANGUAGES[code]
    base = (
        f"LANGUAGE: Write ALL human-readable content entirely in {name} — "
        f"every sentence a person will read must be in {name}, including "
        "any disclaimer line you write out. Keep proper nouns, party "
        "names, case captions, case numbers, and legal citations exactly "
        "as they appear in the source material. "
    )
    if json_note:
        base += (
            "JSON keys stay in English, and any fixed enum values named in "
            "the output contract (severity, category, status, change_type) "
            "stay in English exactly as specified."
        )
    return base

# ============================================================
# module: research.py (flattened)
# ============================================================
"""Live legal research layer for ProSe Pro.

Retrieves real sources for a query from keyless/public services:

  Case law
  - CourtListener search API   -> case law (opinions) with citations.
    The v4 API requires a (free) account token; when the
    COURTLISTENER_API_TOKEN env var is set it is sent as an auth header,
    otherwise this source simply contributes nothing.
  - Harvard Caselaw Access Project corpus, via CourtListener's public
    web search -> historical case law. Harvard LIL retired the CAP API
    and search (sunset Sept 5, 2024) and folded the corpus into
    CourtListener: Harvard's own transition notice states the Free Law
    Project "already includes all CAP cases ... in its CourtListener
    search engine", and case.law now directs search/API users to
    CourtListener. The website search is keyless and server-rendered,
    so it reaches the CAP-era reporters even without an API token.
  - CaseMine public search -> case law (independent corpus with deep
    historical state-reporter coverage; server-rendered results).

  Definitions
  - Cornell LII Wex            -> legal definitions/encyclopedia entries.
  - The Law Dictionary         -> Black's Law Dictionary (2nd Ed.)
    definitions, via thelawdictionary.org term pages.

  Federal law
  - GovInfo search service     -> U.S. Code and other federal
    collections (the keyless search backend behind govinfo.gov).
  - Cornell LII U.S. Code      -> direct section pages, built from
    "42 U.S.C. § 1983"-style citations found in the query.
  - eCFR search API            -> Code of Federal Regulations full text.
  - Federal Register API       -> federal rules, notices, and actions.

  State law (all 50 states)
  - A registry maps every state to its official legislature/statute
    site, its Justia state-code tree, and its Cornell LII state page.
    The request's jurisdiction routes statute queries to that state.
  - Illinois (ilga.gov, Illinois Compiled Statutes), California
    (leginfo.legislature.ca.gov, California codes), and Texas
    (statutes.capitol.texas.gov) get dedicated handlers, including
    direct section links built from citations in the query; CA and TX
    also fall back to their Public.Law mirrors when the official site
    cannot be fetched.

  Ethics
  - ABA Model Rules of Professional Conduct (americanbar.org rule
    pages), Cornell LII's Model Rules / professional-responsibility
    pages, and state rules of professional conduct via targeted web
    search when a jurisdiction is known.
  - State bar formal ethics opinions (state-bar opinion libraries via
    targeted search) extend the Model Rules with state-specific,
    citable opinions.

  Bucket A expansion (gap inventory 2026-12-02; all keyless)
  - CourtListener citation-lookup -> citation verification (a free
    citator) on the existing CourtListener token: a reporter citation
    in the query resolves to the case it names.
  - SEC EDGAR full-text search -> securities filings (keyless JSON;
    SEC fair access requires only a declared User-Agent).
  - Library of Congress JSON API -> Law Library collections,
    historical Statutes at Large, Congressional Record.
  - Court forms -> uscourts.gov federal forms, Illinois approved
    statewide forms, California Judicial Council forms, TexasLawHelp,
    and a per-state judiciary forms registry for the other states.
  - Court rules -> Federal Rules of Practice & Procedure (uscourts),
    federal local rules for major districts, state court rules, and
    pattern jury instructions (7th Cir. + state patterns).
  - IRS (IRM / publications / revenue rulings), U.S. Sentencing
    Commission Guidelines, U.S. Supreme Court slip opinions,
    OpenJurist, state high-court opinion pages, Federal Judicial
    Center publications.
  - Uniform Law Commission acts (free final-act text), Bouvier's Law
    Dictionary (1856, public domain), Nolo plain-English dictionary.
  - Self-help / legal aid -> Illinois Legal Aid Online, LawHelp.org,
    California Courts Self-Help Center, ABA Free Legal Answers.
  - Agencies (intent-gated, fetch-gated) -> EEOC, SSA POMS/HALLEX,
    NLRB, BIA/AG precedent decisions (EOIR), DOL Wage & Hour, GAO
    legal decisions, VA M21-1 — plus state Attorney General opinions.
  - Legislation -> Congress.gov API and Regulations.gov API when an
    owner key is present in env (CONGRESS_API_KEY /
    API_DATA_GOV_KEY or DATA_GOV_KEY); until then, DEMO_KEY-grade
    light use (shared demo rate limits — intent-gated, low caps),
    GovTrack, and state legislature bill pages via the registry.

  - General web fallback       -> DuckDuckGo HTML, then Bing HTML
    (the broad "on record" tier).

Every fetcher is best-effort and independently failure-isolated:
failures return whatever was retrieved (possibly nothing) and NEVER
raise, so one dead source can never break /research. Results carry
source, title, citation, URL, and a short snippet — sources are cited
by name/link; snippets are brief search excerpts only, never long
reproductions. The only credential anywhere in this layer is the
optional CourtListener token.
"""

import base64
import html as _html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_TIMEOUT = 12
_MAX_SNIPPET = 400
_MAX_RESULTS = 25


class ResearchError(Exception):
    """Raised only for caller errors (e.g. empty query)."""


def _fetch(url: str, timeout: int = _TIMEOUT) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8", "replace")
    except Exception:
        return None


def _fetch_json(url: str, headers: dict | None = None) -> dict | None:
    hdrs = {"User-Agent": _UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _fetch_json_post(url: str, payload: dict, timeout: int = _TIMEOUT,
                     headers: dict | None = None) -> dict | None:
    body = json.dumps(payload).encode("utf-8")
    hdrs = {"User-Agent": _UA, "Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url,
        data=body,
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = _html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _result(source: str, title: str, citation: str, url: str, snippet: str) -> dict:
    return {
        "source": source,
        "title": _clean(title)[:200],
        "citation": _clean(citation)[:200],
        "url": url,
        "snippet": _clean(snippet)[:_MAX_SNIPPET],
    }


def _page_title(page: str) -> str:
    m = re.search(r"<title>(.*?)</title>", page, re.DOTALL | re.IGNORECASE)
    return _clean(m.group(1)) if m else ""


def _page_snippet(page: str, min_len: int = 60) -> str:
    """First substantive paragraph of an HTML page, as a brief excerpt."""
    for p in re.finditer(r"<p[^>]*>(.*?)</p>", page, re.DOTALL | re.IGNORECASE):
        text = _clean(p.group(1))
        if len(text) >= min_len:
            return text
    return ""


def _fetch_gated_result(
    source: str,
    url: str,
    citation: str,
    fallback_title: str,
    generic_titles: tuple[str, ...] = (),
) -> dict | None:
    """Fetch `url`; on success build a result from the page itself.

    Used for constructed/portal links (statute sections, code indexes):
    the result exists only when the page actually answers, so a dead or
    moved target degrades to silence instead of a broken citation.
    """
    page = _fetch(url)
    if not page:
        return None
    title = _page_title(page)
    if not title or title.strip().lower() in {g.lower() for g in generic_titles}:
        title = fallback_title
    return _result(source, title, citation, url, _page_snippet(page))


# ---- Case law: CourtListener API -------------------------------------------

def search_courtlistener(query: str, jurisdiction: str | None = None, limit: int = 5) -> list[dict]:
    q = query if not jurisdiction else f"{query} {jurisdiction}"
    url = (
        "https://www.courtlistener.com/api/rest/v4/search/?"
        + urllib.parse.urlencode({"q": q, "type": "o"})
    )
    headers = {}
    token = os.environ.get("COURTLISTENER_API_TOKEN")
    if token:
        headers["Authorization"] = f"Token {token}"
    payload = _fetch_json(url, headers=headers)
    if not payload:
        return []
    out: list[dict] = []
    for item in (payload.get("results") or [])[:limit]:
        case_name = item.get("caseName") or item.get("case_name") or "Untitled case"
        cites = item.get("citation") or []
        citation = ", ".join(cites) if isinstance(cites, list) else str(cites)
        if not citation:
            court = item.get("court") or ""
            date = (item.get("dateFiled") or "")[:4]
            citation = " ".join(p for p in (court, date) if p)
        path = item.get("absolute_url") or ""
        link = (
            "https://www.courtlistener.com" + path
            if path.startswith("/")
            else (path or "https://www.courtlistener.com")
        )
        out.append(_result("CourtListener", case_name, citation, link, item.get("snippet") or ""))
    return out


# ---- Case law: Harvard CAP corpus via CourtListener web search -------------
#
# The direct CAP route is dead: Harvard LIL sunset the case.law API and
# search on Sept 5, 2024 (api.case.law now redirects to documentation).
# Harvard's transition notice states the Free Law Project "already
# includes all CAP cases ... in its CourtListener search engine", and
# case.law itself directs search/API users to CourtListener — so the
# CAP corpus (the scanned U.S. reporters, incl. pre-1900 state cases)
# is reached indirectly through CourtListener. The API fetcher above
# needs the account token; the public website search below is keyless
# and server-rendered, so historical case law flows even when no token
# is configured. (Verified 2026-12-02: "Pierson v. Post" (1805),
# "Hamer v. Sidway" (1891), and "Sherwood v. Walker" (1887) each come
# back as the first hit.) Supersedes the retired search_cap fetcher.

def search_courtlistener_web(query: str, jurisdiction: str | None = None, limit: int = 4) -> list[dict]:
    q = query if not jurisdiction else f"{query} {jurisdiction}"
    # The website search ranks a bare case name as loose words (citing
    # cases win); quoted as a phrase, the named case itself leads —
    # verified on the CAP-signature cases. Quote only case-name-shaped
    # queries ("X v. Y"); topical queries pass through unquoted.
    if re.search(r"[A-Z][\w.'&-]+ v\.? [A-Z]", q) and '"' not in q:
        q = f'"{q}"'
    url = (
        "https://www.courtlistener.com/?"
        + urllib.parse.urlencode({"q": q, "type": "o"})
    )
    # These are the layer's heaviest pages (~300-450 KB HTML); allow a
    # longer fetch than the 12s default so slow-but-alive answers land.
    page = _fetch(url, timeout=20)
    if not page:
        return []
    out: list[dict] = []
    for block in re.findall(r"<article>(.*?)</article>", page, re.DOTALL):
        m = re.search(
            r'<h3[^>]*>\s*<a href="(/opinion/[^"]+)"[^>]*>(.*?)</a>',
            block,
            re.DOTALL,
        )
        if not m:
            continue
        link = "https://www.courtlistener.com" + m.group(1).split("?")[0]
        anchor = re.sub(r"\s+([.,])", r"\1", _clean(m.group(2)))
        title, court_year = anchor, ""
        name, sep, paren = anchor.rpartition(" (")
        if sep and paren.endswith(")"):
            title, court_year = name, paren[:-1]
        cm = re.search(
            r'Citations:\s*</span>\s*<span class="meta-data-value">(.*?)</span>',
            block,
            re.DOTALL,
        )
        citation = _clean(cm.group(1)) if cm else court_year
        snippet = ""
        for p in re.finditer(r"<p[^>]*>(.*?)</p>", block, re.DOTALL):
            text = _clean(p.group(1))
            if len(text) >= 60:
                snippet = text
                break
        out.append(
            _result(
                "CourtListener (incl. Harvard CAP corpus)",
                title,
                citation,
                link,
                snippet,
            )
        )
        if len(out) >= limit:
            break
    return out


# ---- Case law: CaseMine public search ---------------------------------------
#
# An independent case-law corpus with deep historical state-reporter
# coverage (the pre-1900 reporters Harvard CAP digitized circulate in
# it as well). Search results are server-rendered with structured
# blocks (title / court / date / excerpt) plus a JSON-LD item list.
# Verified 2026-12-02: "Hamer v. Sidway" (124 N.Y. 538, 1891) and
# "Sherwood v. Walker" (66 Mich. 568, 1887) each return as the first
# hit. Known limit: its relevance ranking buries a few famous short
# names — "Pierson v. Post" does not surface in the first page even
# though citing cases do; the CourtListener web route above covers it.

def _titlecase_name(name: str) -> str:
    """CaseMine styles older case names in ALL CAPS; normalize those to
    title case (names already mixed-case pass through untouched)."""
    letters = [c for c in name if c.isalpha()]
    if not letters:
        return name
    if sum(c.isupper() for c in letters) / len(letters) < 0.8:
        return name
    out = name.title()
    out = re.sub(r"\bV\.", "v.", out)
    out = out.replace("U.s.a.", "U.S.A.").replace("U.s.", "U.S.")
    return out


def search_casemine(query: str, limit: int = 4) -> list[dict]:
    url = (
        "https://www.casemine.com/search/us?"
        + urllib.parse.urlencode({"q": query})
    )
    page = _fetch(url, timeout=20)
    if not page:
        return []
    out: list[dict] = []
    blocks = re.split(r'class="content-holder', page)[1:]
    for block in blocks:
        tm = re.search(
            r'<a[^>]+href="(/judgement/us/[a-z0-9]+)"[^>]*>\s*'
            r'<div class="jd-title[^"]*">(.*?)</div>',
            block,
            re.DOTALL,
        )
        if not tm:
            continue
        link = "https://www.casemine.com" + tm.group(1)
        title = _titlecase_name(_clean(tm.group(2)))
        court = ""
        cm = re.search(r'class="jd-court"[^>]*>(.*?)</span>', block, re.DOTALL)
        if cm:
            court = _clean(cm.group(1)).rstrip(".")
        year = ""
        dm = re.search(r'class="jd-date"[^>]*>(.*?)</span>', block, re.DOTALL)
        if dm:
            ym = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", _clean(dm.group(1)))
            if ym:
                year = ym.group(1)
        citation = ", ".join(p for p in (court, year) if p)
        snippet = ""
        sm = re.search(
            r'<p class="text-snippet[^"]*"[^>]*>(.*?)</p>', block, re.DOTALL
        )
        if sm:
            snippet = _clean(sm.group(1)).lstrip(". ")
        out.append(_result("CaseMine", title, citation, link, snippet))
        if len(out) >= limit:
            break
    return out


# ---- Definitions: Cornell LII Wex ------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "of", "for", "in", "on", "to", "and", "or", "what",
    "is", "are", "how", "does", "do", "under", "law", "legal", "illinois",
    "indiana", "federal", "state", "court", "rule", "rules",
}


def search_lii(query: str, limit: int = 3) -> list[dict]:
    """Look up Wex entries on Cornell LII by term slug.

    Wex pages live at law.cornell.edu/wex/<term>; try the full query as a
    slug first (for short queries), then individual significant words.
    """
    all_words = re.findall(r"[a-z0-9]+", query.lower())
    words = [w for w in all_words if w not in _STOPWORDS]
    candidates: list[str] = []
    if 1 <= len(all_words) <= 6:
        candidates.append("_".join(all_words))
    if 1 <= len(words) <= 3:
        candidates.append("_".join(words))
    candidates += words[:3]
    out: list[dict] = []
    seen: set[str] = set()
    for slug in candidates:
        if slug in seen or len(slug) < 3:
            continue
        seen.add(slug)
        url = f"https://www.law.cornell.edu/wex/{slug}"
        page = _fetch(url)
        if not page:
            continue
        m = re.search(r"<title>(.*?)</title>", page, re.DOTALL)
        title = _clean(m.group(1)).split("|")[0].strip() if m else slug.replace("_", " ")
        # First substantive paragraph as the definition excerpt.
        snippet = ""
        for p in re.finditer(r"<p[^>]*>(.*?)</p>", page, re.DOTALL):
            text = _clean(p.group(1))
            if len(text) >= 60:
                snippet = text
                break
        out.append(
            _result(
                "Cornell LII — Wex",
                f"{title} (Wex definition)",
                "Wex, Cornell Legal Information Institute",
                url,
                snippet,
            )
        )
        if len(out) >= limit:
            break
    return out


# ---- Definitions: Black's Law Dictionary (thelawdictionary.org) -------------

def definition_term(query: str) -> str | None:
    """Return the legal term when the query asks for a definition.

    Triggers on explicit asks ("define X", "what is X", "meaning of X")
    and on bare-term queries of one to three words ("consideration",
    "duty of care"). Anything longer is a research question, not a
    dictionary lookup.
    """
    q = (query or "").strip().rstrip("?").strip()
    low = q.lower()
    for pat in (
        r"^define\s+",
        r"^what\s+is\s+(?:a\s+|an\s+|the\s+)?",
        r"^what\s+does\s+",
        r"^meaning\s+of\s+",
        r"^definition\s+of\s+",
    ):
        m = re.match(pat, low)
        if m:
            term = q[m.end():].strip()
            term = re.sub(r"\s+mean$", "", term, flags=re.IGNORECASE).strip()
            return term or None
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", q)
    if 1 <= len(words) <= 3:
        return q
    return None


def search_blacks(term: str, limit: int = 2) -> list[dict]:
    """Black's Law Dictionary (2nd Ed.) definitions via thelawdictionary.org.

    Term pages live at thelawdictionary.org/<term-with-hyphens>/ and carry
    the Black's entry under a "<TERM> Definition and Citations:" heading.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", term.lower()) if w not in _STOPWORDS]
    if not words:
        return []
    candidates: list[str] = []
    full = "-".join(words)
    candidates.append(full)
    if len(words) > 1:
        candidates.append(words[0])
    out: list[dict] = []
    for slug in candidates:
        if len(out) >= limit:
            break
        url = f"https://thelawdictionary.org/{slug}/"
        page = _fetch(url)
        if not page:
            continue
        m = re.search(r'<h1 class="entry-title">(.*?)</h1>', page, re.DOTALL)
        headword = _clean(m.group(1)) if m else slug.replace("-", " ")
        if headword.lower() not in term.lower() and slug != full:
            continue
        text = _clean(page)
        snippet = ""
        marker = re.search(
            re.escape(headword.upper()) + r"\s+Definition and Citations:\s*",
            text,
        )
        if marker:
            snippet = text[marker.end(): marker.end() + _MAX_SNIPPET]
        if not snippet:
            snippet = _page_snippet(page)
        out.append(
            _result(
                "Black's Law Dictionary",
                f"{headword.title()} — Black's Law Dictionary definition",
                "Black's Law Dictionary, 2nd Ed. (thelawdictionary.org)",
                url,
                snippet,
            )
        )
    return out


# ---- Regulations: eCFR ------------------------------------------------------

def search_ecfr(query: str, limit: int = 4) -> list[dict]:
    url = (
        "https://www.ecfr.gov/api/search/v1/results?"
        + urllib.parse.urlencode({"query": query, "per_page": limit, "page": 1})
    )
    payload = _fetch_json(url)
    if not payload:
        return []
    out: list[dict] = []
    for item in (payload.get("results") or [])[:limit]:
        hier = item.get("hierarchy") or {}
        heads = item.get("headings") or {}
        title_no = hier.get("title")
        section = hier.get("section")
        part = hier.get("part")
        if section:
            citation = f"{title_no} CFR § {section}"
            link = f"https://www.ecfr.gov/current/title-{title_no}/section-{section}"
        elif part:
            citation = f"{title_no} CFR part {part}"
            link = f"https://www.ecfr.gov/current/title-{title_no}/part-{part}"
        else:
            citation = f"Title {title_no} CFR"
            link = "https://www.ecfr.gov"
        name = heads.get("section") or heads.get("part") or citation
        heading = heads.get("title") or ""
        title = f"{name} — {heading}".strip(" —") if heading else str(name)
        out.append(_result("eCFR", title, citation, link, item.get("full_text_excerpt") or ""))
    return out


# ---- Federal rules/actions: Federal Register --------------------------------

def search_federal_register(query: str, limit: int = 3) -> list[dict]:
    params = {
        "conditions[term]": query,
        "per_page": limit,
        "fields[]": ["title", "citation", "html_url", "abstract", "document_number"],
    }
    url = "https://www.federalregister.gov/api/v1/documents.json?" + urllib.parse.urlencode(params)
    payload = _fetch_json(url)
    if not payload:
        return []
    out: list[dict] = []
    for item in (payload.get("results") or [])[:limit]:
        out.append(
            _result(
                "Federal Register",
                item.get("title") or "Federal Register document",
                item.get("citation") or item.get("document_number") or "",
                item.get("html_url") or "https://www.federalregister.gov",
                item.get("abstract") or "",
            )
        )
    return out


# ---- Federal statutes: GovInfo ------------------------------------------------

def search_govinfo(query: str, limit: int = 4) -> list[dict]:
    """Search GovInfo (U.S. Code, Statutes at Large, and other federal
    collections) through the keyless search service behind govinfo.gov.
    """
    payload = _fetch_json_post(
        "https://www.govinfo.gov/wssearch/search",
        {"query": query, "offset": 0, "pageSize": limit},
        timeout=20,  # the govinfo search service is slow; give it room
    )
    if not payload:
        return []
    out: list[dict] = []
    for item in (payload.get("resultSet") or [])[:limit]:
        fields = item.get("fieldMap") or {}
        line1 = _clean(item.get("line1") or "")
        line2 = _clean(item.get("line2") or "")
        title = fields.get("title") or line1 or "GovInfo document"
        citation = line1.split(" - ")[0].strip() if " - " in line1 else line1
        if not citation:
            citation = (fields.get("collectionCode") or "GovInfo")
        link = fields.get("url") or ""
        if not link:
            pkg = fields.get("packageid") or ""
            gran = fields.get("granuleid") or ""
            link = (
                f"https://www.govinfo.gov/app/details/{pkg}/{gran}"
                if pkg
                else "https://www.govinfo.gov"
            )
        snippet = fields.get("teaser") or line2
        out.append(_result("GovInfo", title, citation, link, snippet))
    return out


# ---- Federal statutes: Cornell LII U.S. Code (citation-built) ----------------

_USC_RE = re.compile(
    r"(\d{1,2})\s*U\.?\s*S\.?\s*C\.?\s*(?:§|sec\.?|section)?\s*(\d+[a-zA-Z0-9\-]*)",
    re.IGNORECASE,
)


def search_uscode(query: str, limit: int = 2) -> list[dict]:
    """Build direct Cornell LII U.S. Code section links from citations
    in the query ("42 USC 1983", "42 U.S.C. § 1983"). Fetch-gated: the
    section page must actually answer."""
    out: list[dict] = []
    for m in _USC_RE.finditer(query):
        title_no, section = m.group(1), m.group(2)
        url = f"https://www.law.cornell.edu/uscode/text/{title_no}/{section}"
        res = _fetch_gated_result(
            "Cornell LII — U.S. Code",
            url,
            f"{title_no} U.S.C. § {section}",
            f"{title_no} U.S.C. § {section}",
            generic_titles=("U.S. Code", "Legal Information Institute"),
        )
        if res:
            out.append(res)
        if len(out) >= limit:
            break
    return out


# ---- General web fallback: DuckDuckGo HTML, then Bing HTML ------------------

def _search_ddg(query: str, limit: int) -> list[dict]:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    page = _fetch(url)
    if not page:
        return []
    out: list[dict] = []
    pattern = re.compile(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
        r'class="result__snippet"[^>]*>(.*?)</a>',
        re.DOTALL,
    )
    for m in pattern.finditer(page):
        href, title, snippet = _html.unescape(m.group(1)), _clean(m.group(2)), m.group(3)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if "uddg" in qs:
            href = qs["uddg"][0]
        if not title:
            continue
        host = urllib.parse.urlparse(href).netloc
        out.append(_result(f"Web — {host}" if host else "Web", title, host, href, snippet))
        if len(out) >= limit:
            break
    return out


def _unwrap_bing(href: str) -> str:
    href = _html.unescape(href)
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
    u = (qs.get("u") or [""])[0]
    if u.startswith("a1"):
        s = u[2:]
        s += "=" * (-len(s) % 4)
        try:
            return base64.urlsafe_b64decode(s).decode("utf-8", "replace")
        except Exception:
            return href
    return href


def _search_bing(query: str, limit: int) -> list[dict]:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"q": query, "count": 10})
    page = _fetch(url)
    if not page:
        return []
    out: list[dict] = []
    for chunk in page.split('<li class="b_algo"')[1:]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', chunk, re.DOTALL)
        if not m:
            continue
        href = _unwrap_bing(m.group(1))
        title = _clean(m.group(2))
        host = urllib.parse.urlparse(href).netloc
        if not title or "bing.com" in host:
            continue
        p = re.search(r"<p[^>]*>(.*?)</p>", chunk, re.DOTALL)
        out.append(
            _result(
                f"Web — {host}" if host else "Web",
                title,
                host,
                href,
                p.group(1) if p else "",
            )
        )
        if len(out) >= limit:
            break
    return out


def search_web(query: str, jurisdiction: str | None = None, limit: int = 5) -> list[dict]:
    q = query if not jurisdiction else f"{query} {jurisdiction}"
    return _search_ddg(q, limit) or _search_bing(q, limit)


def _search_site(query: str, domain: str, source: str, limit: int = 3,
                 path_hint: str = "") -> list[dict]:
    """Targeted web search restricted to one host (official code sites,
    Justia state codes). Results are relabeled with the given source."""
    q = f"site:{domain} {query}"
    found = _search_ddg(q, limit * 2) or _search_bing(q, limit * 2)
    out: list[dict] = []
    for r in found:
        host = urllib.parse.urlparse(r["url"]).netloc
        if not (host == domain or host.endswith("." + domain)):
            continue
        if path_hint and path_hint not in r["url"]:
            continue
        r = dict(r)
        r["source"] = source
        out.append(r)
        if len(out) >= limit:
            break
    return out


# ---- State law: 50-state registry ---------------------------------------------
# abbr -> (state name, code name, official statute/browse URL, official
# host, Justia codes slug, Cornell LII state-page slug)

STATES: dict[str, tuple[str, str, str, str, str, str]] = {
    "AL": ("Alabama", "Code of Alabama", "https://alisondb.legislature.state.al.us/alison/CodeOfAlabama/1975/coatoc.htm", "legislature.state.al.us", "alabama", "alabama"),
    "AK": ("Alaska", "Alaska Statutes", "https://www.akleg.gov/basis/statutes.asp", "akleg.gov", "alaska", "alaska"),
    "AZ": ("Arizona", "Arizona Revised Statutes", "https://www.azleg.gov/arstitle/", "azleg.gov", "arizona", "arizona"),
    "AR": ("Arkansas", "Arkansas Code", "https://www.arkleg.state.ar.us/", "arkleg.state.ar.us", "arkansas", "arkansas"),
    "CA": ("California", "California Codes", "https://leginfo.legislature.ca.gov/faces/codes.xhtml", "leginfo.legislature.ca.gov", "california", "california"),
    "CO": ("Colorado", "Colorado Revised Statutes", "https://leg.colorado.gov/colorado-revised-statutes", "leg.colorado.gov", "colorado", "colorado"),
    "CT": ("Connecticut", "Connecticut General Statutes", "https://www.cga.ct.gov/current/pub/titles.htm", "cga.ct.gov", "connecticut", "connecticut"),
    "DE": ("Delaware", "Delaware Code", "https://delcode.delaware.gov/", "delaware.gov", "delaware", "delaware"),
    "FL": ("Florida", "Florida Statutes", "http://www.leg.state.fl.us/statutes/", "leg.state.fl.us", "florida", "florida"),
    "GA": ("Georgia", "Official Code of Georgia", "https://www.legis.ga.gov/", "legis.ga.gov", "georgia", "georgia"),
    "HI": ("Hawaii", "Hawaii Revised Statutes", "https://www.capitol.hawaii.gov/hrscurrent/", "capitol.hawaii.gov", "hawaii", "hawaii"),
    "ID": ("Idaho", "Idaho Statutes", "https://legislature.idaho.gov/statutesrules/idstat/", "legislature.idaho.gov", "idaho", "idaho"),
    "IL": ("Illinois", "Illinois Compiled Statutes", "https://www.ilga.gov/legislation/ilcs/ilcs.asp", "ilga.gov", "illinois", "illinois"),
    "IN": ("Indiana", "Indiana Code", "https://iga.in.gov/laws/", "iga.in.gov", "indiana", "indiana"),
    "IA": ("Iowa", "Iowa Code", "https://www.legis.iowa.gov/law/iowaCode", "legis.iowa.gov", "iowa", "iowa"),
    "KS": ("Kansas", "Kansas Statutes", "https://www.kslegislature.org/li/statute/", "kslegislature.org", "kansas", "kansas"),
    "KY": ("Kentucky", "Kentucky Revised Statutes", "https://apps.legislature.ky.gov/law/statutes", "legislature.ky.gov", "kentucky", "kentucky"),
    "LA": ("Louisiana", "Louisiana Revised Statutes", "https://www.legis.la.gov/legis/Law.aspx?f=310", "legis.la.gov", "louisiana", "louisiana"),
    "ME": ("Maine", "Maine Revised Statutes", "http://www.mainelegislature.org/legis/statutes/", "mainelegislature.org", "maine", "maine"),
    "MD": ("Maryland", "Maryland Code", "https://mgaleg.maryland.gov/mgawebsite/Laws/StatuteCode", "mgaleg.maryland.gov", "maryland", "maryland"),
    "MA": ("Massachusetts", "Massachusetts General Laws", "https://malegislature.gov/Laws/GeneralLaws", "malegislature.gov", "massachusetts", "massachusetts"),
    "MI": ("Michigan", "Michigan Compiled Laws", "https://www.legislature.mi.gov/", "legislature.mi.gov", "michigan", "michigan"),
    "MN": ("Minnesota", "Minnesota Statutes", "https://www.revisor.mn.gov/statutes/", "revisor.mn.gov", "minnesota", "minnesota"),
    "MS": ("Mississippi", "Mississippi Code", "https://www.legislature.ms.gov/", "legislature.ms.gov", "mississippi", "mississippi"),
    "MO": ("Missouri", "Missouri Revised Statutes", "https://revisor.mo.gov/main/Home.aspx", "revisor.mo.gov", "missouri", "missouri"),
    "MT": ("Montana", "Montana Code Annotated", "https://leg.mt.gov/bills/mca/", "leg.mt.gov", "montana", "montana"),
    "NE": ("Nebraska", "Nebraska Revised Statutes", "https://www.nebraskalegislature.gov/laws/laws.php", "nebraskalegislature.gov", "nebraska", "nebraska"),
    "NV": ("Nevada", "Nevada Revised Statutes", "https://www.leg.state.nv.us/NRS/", "leg.state.nv.us", "nevada", "nevada"),
    "NH": ("New Hampshire", "New Hampshire Revised Statutes", "https://www.gencourt.state.nh.us/rsa/html/indexes/default.aspx", "gencourt.state.nh.us", "new-hampshire", "new_hampshire"),
    "NJ": ("New Jersey", "New Jersey Statutes", "https://www.njleg.state.nj.us/", "njleg.state.nj.us", "new-jersey", "new_jersey"),
    "NM": ("New Mexico", "New Mexico Statutes", "https://www.nmlegis.gov/", "nmlegis.gov", "new-mexico", "new_mexico"),
    "NY": ("New York", "New York Consolidated Laws", "https://www.nysenate.gov/legislation/laws", "nysenate.gov", "new-york", "new_york"),
    "NC": ("North Carolina", "North Carolina General Statutes", "https://www.ncleg.gov/Laws/GeneralStatute", "ncleg.gov", "north-carolina", "north_carolina"),
    "ND": ("North Dakota", "North Dakota Century Code", "https://www.ndlegis.gov/general-information/north-dakota-century-code", "ndlegis.gov", "north-dakota", "north_dakota"),
    "OH": ("Ohio", "Ohio Revised Code", "https://codes.ohio.gov/ohio-revised-code", "codes.ohio.gov", "ohio", "ohio"),
    "OK": ("Oklahoma", "Oklahoma Statutes", "http://www.oklegislature.gov/osTitleText.aspx", "oklegislature.gov", "oklahoma", "oklahoma"),
    "OR": ("Oregon", "Oregon Revised Statutes", "https://www.oregonlegislature.gov/bills_laws/Pages/ORS.aspx", "oregonlegislature.gov", "oregon", "oregon"),
    "PA": ("Pennsylvania", "Pennsylvania Consolidated Statutes", "https://www.legis.state.pa.us/cfdocs/legis/LI/consIndex.cfm", "legis.state.pa.us", "pennsylvania", "pennsylvania"),
    "RI": ("Rhode Island", "Rhode Island General Laws", "http://www.rilin.state.ri.us/Statutes/", "rilin.state.ri.us", "rhode-island", "rhode_island"),
    "SC": ("South Carolina", "South Carolina Code of Laws", "https://www.scstatehouse.gov/code/statmast.php", "scstatehouse.gov", "south-carolina", "south_carolina"),
    "SD": ("South Dakota", "South Dakota Codified Laws", "https://sdlegislature.gov/Session/Law", "sdlegislature.gov", "south-dakota", "south_dakota"),
    "TN": ("Tennessee", "Tennessee Code", "https://www.capitol.tn.gov/", "capitol.tn.gov", "tennessee", "tennessee"),
    "TX": ("Texas", "Texas Statutes", "https://statutes.capitol.texas.gov/", "statutes.capitol.texas.gov", "texas", "texas"),
    "UT": ("Utah", "Utah Code", "https://le.utah.gov/xcode/code.html", "le.utah.gov", "utah", "utah"),
    "VT": ("Vermont", "Vermont Statutes", "https://legislature.vermont.gov/statutes/", "legislature.vermont.gov", "vermont", "vermont"),
    "VA": ("Virginia", "Code of Virginia", "https://law.lis.virginia.gov/vacode/", "law.lis.virginia.gov", "virginia", "virginia"),
    "WA": ("Washington", "Revised Code of Washington", "https://app.leg.wa.gov/rcw/", "app.leg.wa.gov", "washington", "washington"),
    "WV": ("West Virginia", "West Virginia Code", "http://www.wvlegislature.gov/WVCODE/Code.cfm", "wvlegislature.gov", "west-virginia", "west_virginia"),
    "WI": ("Wisconsin", "Wisconsin Statutes", "https://docs.legis.wisconsin.gov/statutes", "docs.legis.wisconsin.gov", "wisconsin", "wisconsin"),
    "WY": ("Wyoming", "Wyoming Statutes", "https://www.wyoleg.gov/StateStatutes/StatutesConstitution", "wyoleg.gov", "wyoming", "wyoming"),
}

_STATE_BY_NAME = {v[0].lower(): k for k, v in STATES.items()}


def resolve_state(text: str | None) -> str | None:
    """Resolve a jurisdiction string (or a state named in the query) to
    a state abbreviation from the registry. Case-insensitive."""
    if not text:
        return None
    t = text.strip().lower()
    if t.upper() in STATES:
        return t.upper()
    if t in _STATE_BY_NAME:
        return _STATE_BY_NAME[t]
    for name, abbr in _STATE_BY_NAME.items():
        if re.search(r"\b" + re.escape(name) + r"\b", t):
            return abbr
    m = re.search(r"\b([A-Z]{2})\b", text)
    if m and m.group(1) in STATES:
        return m.group(1)
    return None


# ---- State law: dedicated handlers -------------------------------------------

_ILCS_RE = re.compile(
    r"(\d+)\s+ILCS\s+(\d+)(?:\s*/\s*([0-9]+(?:\.[0-9]+)?(?:-[0-9]+(?:\.[0-9]+)?)?))?",
    re.IGNORECASE,
)


def search_illinois(query: str, limit: int = 5) -> list[dict]:
    """Illinois Compiled Statutes via ilga.gov (official) + Justia.

    A citation in the query ("735 ILCS 5/9-101") builds the official
    full-text page directly (ilga.gov fulltext.asp DocName pattern);
    everything else goes through targeted official/Justia search.
    """
    out: list[dict] = []
    for m in _ILCS_RE.finditer(query):
        chapter, act, section = m.group(1), m.group(2), m.group(3)
        doc = f"{int(chapter):04d}{int(act):04d}"
        if section:
            doc += f"0K{section}"
        cite = f"{chapter} ILCS {act}" + (f"/{section}" if section else "")
        res = _fetch_gated_result(
            "Illinois Compiled Statutes (ilga.gov)",
            f"https://www.ilga.gov/legislation/ilcs/fulltext.asp?DocName={doc}",
            cite,
            f"{cite} — Illinois Compiled Statutes",
            generic_titles=("Illinois General Assembly", "ILGA"),
        )
        if res:
            out.append(res)
    out += _search_site(
        query, "ilga.gov", "Illinois Compiled Statutes (ilga.gov)", limit=2
    )
    out += _search_site(
        query, "law.justia.com", "Justia — Illinois Compiled Statutes",
        limit=2, path_hint="/codes/illinois",
    )
    if len(out) < 2:
        portal = _fetch_gated_result(
            "Illinois Compiled Statutes (ilga.gov)",
            "https://www.ilga.gov/legislation/ilcs/ilcs.asp",
            "Illinois Compiled Statutes (ILCS)",
            "Illinois Compiled Statutes — official index (ilga.gov)",
            generic_titles=("Illinois General Assembly", "ILGA"),
        )
        if portal:
            out.append(portal)
    return out[:limit]


_CA_CODES = {
    "business and professions code": ("BPC", "Business and Professions Code"),
    "civil code": ("CIV", "Civil Code"),
    "code of civil procedure": ("CCP", "Code of Civil Procedure"),
    "commercial code": ("COM", "Commercial Code"),
    "corporations code": ("CORP", "Corporations Code"),
    "education code": ("EDC", "Education Code"),
    "elections code": ("ELEC", "Elections Code"),
    "evidence code": ("EVID", "Evidence Code"),
    "family code": ("FAM", "Family Code"),
    "financial code": ("FIN", "Financial Code"),
    "fish and game code": ("FGC", "Fish and Game Code"),
    "food and agricultural code": ("FAC", "Food and Agricultural Code"),
    "government code": ("GOV", "Government Code"),
    "harbors and navigation code": ("HNC", "Harbors and Navigation Code"),
    "health and safety code": ("HSC", "Health and Safety Code"),
    "insurance code": ("INS", "Insurance Code"),
    "labor code": ("LAB", "Labor Code"),
    "military and veterans code": ("MVC", "Military and Veterans Code"),
    "penal code": ("PEN", "Penal Code"),
    "probate code": ("PROB", "Probate Code"),
    "public contract code": ("PCC", "Public Contract Code"),
    "public resources code": ("PRC", "Public Resources Code"),
    "public utilities code": ("PUC", "Public Utilities Code"),
    "revenue and taxation code": ("RTC", "Revenue and Taxation Code"),
    "streets and highways code": ("SHC", "Streets and Highways Code"),
    "unemployment insurance code": ("UIC", "Unemployment Insurance Code"),
    "vehicle code": ("VEH", "Vehicle Code"),
    "water code": ("WAT", "Water Code"),
    "welfare and institutions code": ("WIC", "Welfare and Institutions Code"),
}


def search_california(query: str, limit: int = 5) -> list[dict]:
    """California codes via leginfo.legislature.ca.gov (official).

    A code + section in the query ("Penal Code 459", "Penal Code § 459")
    builds the official section page directly; the Public.Law mirror of
    the same section backs it up when leginfo cannot be fetched.
    """
    out: list[dict] = []
    low = query.lower()
    code_hit = None
    for name, (code, display) in _CA_CODES.items():
        if name in low:
            code_hit = (code, display)
            break
    section = None
    if code_hit:
        m = re.search(
            r"(?:§|section|sec\.?)\s*(\d+(?:\.\d+)?)", low
        ) or re.search(re.escape(code_hit[1].lower()) + r"\s+(\d+(?:\.\d+)?)", low)
        if m:
            section = m.group(1)
    if code_hit and section:
        code, display = code_hit
        res = _fetch_gated_result(
            "California Legislative Information (leginfo)",
            "https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml"
            f"?lawCode={code}&sectionNum={section}.",
            f"Cal. {display} § {section}",
            f"California {display} § {section} — official text",
            generic_titles=("California Legislative Information",),
        )
        if res:
            out.append(res)
        else:
            mirror = _fetch_gated_result(
                "Public.Law — California Codes",
                f"https://california.public.law/codes/ca_{display.lower().replace(' ', '_')}_section_{section}",
                f"Cal. {display} § {section}",
                f"California {display} § {section}",
            )
            if mirror:
                out.append(mirror)
    out += _search_site(
        query, "leginfo.legislature.ca.gov",
        "California Legislative Information (leginfo)", limit=2,
    )
    out += _search_site(
        query, "law.justia.com", "Justia — California Codes",
        limit=2, path_hint="/codes/california",
    )
    return out[:limit]


_TX_CODES = {
    "agriculture code": ("AG", "Agriculture Code"),
    "alcoholic beverage code": ("AL", "Alcoholic Beverage Code"),
    "business and commerce code": ("BC", "Business & Commerce Code"),
    "civil practice and remedies code": ("CP", "Civil Practice & Remedies Code"),
    "code of criminal procedure": ("CR", "Code of Criminal Procedure"),
    "education code": ("ED", "Education Code"),
    "election code": ("EL", "Election Code"),
    "estates code": ("ES", "Estates Code"),
    "family code": ("FA", "Family Code"),
    "finance code": ("FI", "Finance Code"),
    "government code": ("GV", "Government Code"),
    "health and safety code": ("HS", "Health & Safety Code"),
    "human resources code": ("HR", "Human Resources Code"),
    "insurance code": ("IN", "Insurance Code"),
    "labor code": ("LA", "Labor Code"),
    "local government code": ("LG", "Local Government Code"),
    "natural resources code": ("NR", "Natural Resources Code"),
    "occupations code": ("OC", "Occupations Code"),
    "parks and wildlife code": ("PW", "Parks & Wildlife Code"),
    "penal code": ("PN", "Penal Code"),
    "property code": ("PR", "Property Code"),
    "tax code": ("TX", "Tax Code"),
    "transportation code": ("TN", "Transportation Code"),
    "utilities code": ("UT", "Utilities Code"),
    "water code": ("WA", "Water Code"),
}


def search_texas(query: str, limit: int = 5) -> list[dict]:
    """Texas Statutes via statutes.capitol.texas.gov (official).

    The official site is now a JavaScript app, so section-level text is
    backed up by the Public.Law mirror (built from the same citation);
    the official portal and targeted official search lead.
    """
    out: list[dict] = []
    low = query.lower()
    code_hit = None
    for name, (code, display) in _TX_CODES.items():
        if name in low:
            code_hit = (code, display)
            break
    section = None
    if code_hit:
        m = re.search(r"(?:§|section|sec\.?)\s*(\d+\.\d+)", low) or re.search(
            re.escape(code_hit[1].lower()) + r"\s+(\d+\.\d+)", low
        )
        if m:
            section = m.group(1)
    if code_hit and section:
        code, display = code_hit
        slug = display.lower().replace("&", "and")
        slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
        mirror = _fetch_gated_result(
            "Public.Law — Texas Statutes",
            f"https://texas.public.law/statutes/tex._{slug}_section_{section}",
            f"Tex. {display} § {section}",
            f"Texas {display} § {section}",
        )
        if mirror:
            out.append(mirror)
    out += _search_site(
        query, "statutes.capitol.texas.gov", "Texas Statutes (official)",
        limit=2,
    )
    out += _search_site(
        query, "law.justia.com", "Justia — Texas Statutes",
        limit=2, path_hint="/codes/texas",
    )
    if len(out) < 2:
        portal = _fetch_gated_result(
            "Texas Statutes (official)",
            "https://statutes.capitol.texas.gov/",
            "Texas Constitution and Statutes",
            "Texas Constitution and Statutes — official site",
        )
        if portal:
            out.append(portal)
    return out[:limit]


# ---- State law: generic + general passes ---------------------------------------

def search_state_law(query: str, abbr: str, limit: int = 5) -> list[dict]:
    """Route a statute query to one state: dedicated handler for IL,
    CA, and TX; registry-driven official + Justia search for the rest,
    with fetch-gated code portals when targeted search finds little."""
    if abbr == "IL":
        return search_illinois(query, limit)
    if abbr == "CA":
        return search_california(query, limit)
    if abbr == "TX":
        return search_texas(query, limit)
    if abbr == "AZ":
        return search_arizona(query, limit)
    name, code_name, official_url, domain, justia_slug, lii_slug = STATES[abbr]
    out: list[dict] = []
    out += _search_site(query, domain, f"{code_name} (official)", limit=2)
    out += _search_site(
        query, "law.justia.com", f"Justia — {code_name}",
        limit=2, path_hint=f"/codes/{justia_slug}",
    )
    if len(out) < 2:
        for source, url, cite, fallback in (
            (
                f"{code_name} (official)",
                official_url,
                code_name,
                f"{code_name} — official code (State of {name})",
            ),
            (
                f"Justia — {code_name}",
                f"https://law.justia.com/codes/{justia_slug}/",
                code_name,
                f"{code_name} — Justia",
            ),
            (
                "Cornell LII — State Law",
                f"https://www.law.cornell.edu/states/{lii_slug}",
                f"{name} law",
                f"{name} Law — Cornell LII state portal",
            ),
        ):
            res = _fetch_gated_result(source, url, cite, fallback)
            if res:
                out.append(res)
            if len(out) >= 2:
                break
    return out[:limit]


def search_state_general(query: str, limit: int = 3) -> list[dict]:
    """State-law pass when no jurisdiction is given: a Justia-wide
    state-code search so state results can still surface."""
    return _search_site(
        query, "law.justia.com", "Justia — State Codes",
        limit=limit, path_hint="/codes/",
    )


# ---- Ethics: ABA Model Rules + LII + state rules -------------------------------

_ETHICS_KEYWORDS = (
    "ethic", "conflict of interest", "professional conduct",
    "model rule", "rules of professional conduct", "attorney discipline",
    "legal malpractice", "unauthorized practice", "candor toward",
    "duty of confidentiality", "attorney-client privilege",
    "disqualification", "pro bono", "solicitation of clients",
)

# topic keywords -> (Model Rule number, ABA rule-page slug, rule title)
_MODEL_RULES: list[tuple[tuple[str, ...], str, str, str]] = [
    (("conflict of interest", "conflicts of interest"), "1.7", "rule_1_7_current_clients_conflicts_of_interest", "Current Clients — Conflicts of Interest"),
    (("confidentiality", "confidential information"), "1.6", "rule_1_6_confidentiality_of_information", "Confidentiality of Information"),
    (("competence", "competent representation"), "1.1", "rule_1_1_competence", "Competence"),
    (("diligence",), "1.3", "rule_1_3_diligence", "Diligence"),
    (("communication with client", "client communication", "keep the client informed"), "1.4", "rule_1_4_communications", "Communications"),
    (("attorney fees", "legal fees", "fee agreement"), "1.5", "rule_1_5_fees", "Fees"),
    (("scope of representation",), "1.2", "rule_1_2_scope_of_representation_and_allocation_of_authority_between_client_and_lawyer", "Scope of Representation"),
    (("safekeeping", "client funds", "trust account"), "1.15", "rule_1_15_safekeeping_property", "Safekeeping Property"),
    (("withdrawal", "terminating representation", "firing a client"), "1.16", "rule_1_16_declining_or_terminating_representation", "Declining or Terminating Representation"),
    (("former client",), "1.9", "rule_1_9_duties_to_former_clients", "Duties to Former Clients"),
    (("meritorious", "frivolous"), "3.1", "rule_3_1_meritorious_claims_and_contentions", "Meritorious Claims and Contentions"),
    (("candor",), "3.3", "rule_3_3_candor_toward_the_tribunal", "Candor Toward the Tribunal"),
    (("fairness to opposing",), "3.4", "rule_3_4_fairness_to_opposing_party_and_counsel", "Fairness to Opposing Party and Counsel"),
    (("truthfulness",), "4.1", "rule_4_1_truthfulness_in_statements_to_others", "Truthfulness in Statements to Others"),
    (("represented person", "represented party", "contact with opposing"), "4.2", "rule_4_2_communication_with_person_represented_by_counsel", "Communication with Person Represented by Counsel"),
    (("unauthorized practice",), "5.5", "rule_5_5_unauthorized_practice_of_law_multijurisdictional_practice_of_law", "Unauthorized Practice of Law"),
    (("advertising",), "7.1", "rule_7_1_communication_concerning_a_lawyers_services", "Communications Concerning a Lawyer's Services"),
    (("solicitation",), "7.3", "rule_7_3_solicitation_of_clients", "Solicitation of Clients"),
    (("reporting misconduct", "report another lawyer", "report a judge"), "8.3", "rule_8_3_reporting_professional_misconduct", "Reporting Professional Misconduct"),
    (("misconduct",), "8.4", "rule_8_4_misconduct", "Misconduct"),
]

_ABA_BASE = (
    "https://www.americanbar.org/groups/professional_responsibility/"
    "publications/model_rules_of_professional_conduct"
)


def is_ethics_query(query: str) -> bool:
    low = query.lower()
    if any(k in low for k in _ETHICS_KEYWORDS):
        return True
    if re.search(r"\bmodel\s+rule\s+\d", low):
        return True
    if re.search(r"\brule\s+\d+\.\d+\b", low) and (
        "attorney" in low or "lawyer" in low or "professional" in low
    ):
        return True
    return False


def _match_model_rule(query: str) -> tuple[str, str, str] | None:
    low = query.lower()
    m = re.search(r"(?:model\s+)?rule\s+(\d+)\.(\d+)", low)
    if m:
        want = f"{m.group(1)}.{m.group(2)}"
        for _keys, num, slug, title in _MODEL_RULES:
            if num == want:
                return num, slug, title
    for keys, num, slug, title in _MODEL_RULES:
        if any(k in low for k in keys):
            return num, slug, title
    return None


def search_ethics(query: str, state_abbr: str | None = None, limit: int = 4) -> list[dict]:
    """Ethics sources: the governing ABA Model Rule page (fetch-gated),
    Cornell LII's Model Rules / professional-responsibility pages, and —
    with a jurisdiction — the state's own rules of professional conduct.
    """
    out: list[dict] = []
    rule = _match_model_rule(query)
    if rule:
        num, slug, title = rule
        res = _fetch_gated_result(
            "ABA Model Rules of Professional Conduct",
            f"{_ABA_BASE}/{slug}/",
            f"Model Rule {num}",
            f"Model Rule {num}: {title}",
        )
        if res:
            res["title"] = f"Model Rule {num}: {title}"
            out.append(res)
    wex = _fetch_gated_result(
        "Cornell LII — Model Rules",
        "https://www.law.cornell.edu/wex/model_rules_of_professional_conduct",
        "ABA Model Rules of Professional Conduct",
        "Model Rules of Professional Conduct — Cornell LII",
    )
    if wex:
        out.append(wex)
    if state_abbr and state_abbr in STATES:
        name = STATES[state_abbr][0]
        topic = query
        if rule:
            topic = f"{topic} rule {rule[0]}"
        for r in search_web(f"{name} rules of professional conduct {topic}", limit=2):
            r = dict(r)
            r["source"] = f"State Rules of Professional Conduct — {name}"
            out.append(r)
    return out[:limit]


# ---- Citation verification: CourtListener citation-lookup (A20) -------------
# A reporter citation in the query ("384 U.S. 436") is POSTed to
# CourtListener's citation-lookup endpoint on the EXISTING token and
# resolves to the case it names — a free citator for draft/adversary
# verification. No token -> silence (the endpoint requires auth).

_CITATION_RE = re.compile(
    r"\b\d{1,4}\s+(?:U\.?\s?S\.?|F\.(?:2d|3d|4th|Supp\.(?:2d|3d)?)?|"
    r"S\.\s?Ct\.|L\.\s?Ed\.(?:2d)?|P\.(?:2d|3d)?|A\.(?:2d|3d)?|"
    r"N\.\s?[EW]\.(?:2d)?|S\.\s?[EW]\.(?:2d)?|So\.(?:2d|3d)?|"
    r"Cal\.(?:2d|3d|4th|5th)?|Ill\.(?:2d)?|N\.Y\.(?:2d|3d)?|"
    r"Wis\.(?:2d)?|Ohio\s+St\.(?:2d|3d)?)\s+\d{1,5}\b"
)


def is_citation_query(query: str) -> bool:
    return bool(_CITATION_RE.search(query or ""))


def search_citation_lookup(query: str, limit: int = 3) -> list[dict]:
    token = os.environ.get("COURTLISTENER_API_TOKEN")
    if not token:
        return []
    payload = _fetch_json_post(
        "https://www.courtlistener.com/api/rest/v4/citation-lookup/",
        {"text": query},
        headers={"Authorization": f"Token {token}"},
    )
    if not payload:
        return []
    items = payload if isinstance(payload, list) else (payload.get("results") or [])
    out: list[dict] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        clusters = item.get("clusters") or []
        if not clusters:
            continue
        cluster = clusters[0] or {}
        name = cluster.get("case_name") or cluster.get("caseName") or ""
        if not name:
            subs = cluster.get("sub_opinions") or []
            if subs:
                name = subs[0].get("case_name") or subs[0].get("caseName") or ""
        path = cluster.get("absolute_url") or ""
        link = (
            "https://www.courtlistener.com" + path
            if path.startswith("/")
            else (path or "https://www.courtlistener.com")
        )
        cite = item.get("citation") or ""
        out.append(
            _result(
                "CourtListener — Citation Lookup",
                name or cite,
                cite,
                link,
                "Citation verified — this reporter citation resolves to "
                "the case above in CourtListener.",
            )
        )
    return out


# ---- Securities filings: SEC EDGAR full-text search (A8) --------------------
# Keyless JSON; SEC fair access requires only a declared User-Agent.

_EDGAR_UA = "ProSePro/1.0 research@prosepro.app"
_EDGAR_KEYWORDS = (
    "edgar", "sec filing", "10-k", "10-q", "8-k", "securities",
    "insider trading", "proxy statement", "form s-1", "ipo filing",
    "annual report filing",
)


def is_edgar_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _EDGAR_KEYWORDS)


def search_edgar(query: str, limit: int = 4) -> list[dict]:
    url = "https://efts.sec.gov/LATEST/search-index?" + urllib.parse.urlencode(
        {"q": f'"{query}"'}
    )
    payload = _fetch_json(url, headers={"User-Agent": _EDGAR_UA})
    if not payload:
        return []
    out: list[dict] = []
    for hit in ((payload.get("hits") or {}).get("hits") or [])[:limit]:
        s = hit.get("_source") or {}
        names = s.get("display_names") or [""]
        name = re.sub(r"\s*\(CIK \d+\)\s*$", "", str(names[0])).strip() or "SEC filing"
        ciks = s.get("ciks") or ["0"]
        adsh = s.get("adsh") or ""
        form = s.get("form") or "Filing"
        date = s.get("file_date") or ""
        if adsh:
            try:
                cik_num = int(str(ciks[0]))
            except (TypeError, ValueError):
                cik_num = 0
            link = (
                f"https://www.sec.gov/Archives/edgar/data/{cik_num}/"
                f"{adsh.replace('-', '')}/{adsh}-index.htm"
            )
        else:
            link = "https://www.sec.gov/edgar/search/"
        out.append(
            _result(
                "SEC EDGAR",
                name,
                f"{form} — filed {date}" if date else form,
                link,
                f"Full-text match in this company's {form} filing on EDGAR.",
            )
        )
    return out


# ---- Library of Congress JSON API (A18) --------------------------------------

_LOC_KEYWORDS = (
    "library of congress", "congressional record", "statutes at large",
    "congressional history", "history of congress", "historical statute",
)


def is_loc_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _LOC_KEYWORDS)


def search_loc(query: str, limit: int = 3) -> list[dict]:
    url = "https://www.loc.gov/search/?" + urllib.parse.urlencode(
        {"q": query, "fo": "json", "c": limit * 2}
    )
    payload = _fetch_json(url)
    if not payload:
        return []
    out: list[dict] = []
    for item in (payload.get("results") or [])[:limit]:
        if not isinstance(item, dict):
            continue
        title = item.get("title") or ""
        link = item.get("url") or item.get("id") or ""
        if not title or not link:
            continue
        desc = item.get("description") or ""
        if isinstance(desc, list):
            desc = " ".join(str(d) for d in desc)
        out.append(
            _result("Library of Congress", title, str(item.get("date") or ""), link, str(desc))
        )
    return out


# ---- Court forms (A1-A5) ------------------------------------------------------
# The layer's #1 content gap. Federal forms (uscourts.gov), the IL/CA/TX
# dedicated libraries, and a per-state judiciary registry: abbr ->
# (judiciary domain, forms page URL or None). Fetch-gated entries and
# site searches only — a wrong or moved page degrades to silence.

STATE_JUDICIARY: dict[str, tuple[str, str | None]] = {
    "IL": ("ilcourts.gov", "https://www.ilcourts.gov/forms/approved-forms/"),
    "CA": ("courts.ca.gov", "https://www.courts.ca.gov/forms.htm"),
    "TX": ("txcourts.gov", None),  # forms run through TexasLawHelp below
    "NY": ("nycourts.gov", "https://www.nycourts.gov/forms"),
    "NJ": ("njcourts.gov", "https://www.njcourts.gov/forms"),
    "PA": ("pacourts.us", "https://www.pacourts.us/forms"),
    "OH": ("supremecourt.ohio.gov", None),
    "MI": ("courts.michigan.gov", None),
    "MD": ("mdcourts.gov", "https://mdcourts.gov/forms"),
    "WA": ("courts.wa.gov", "https://www.courts.wa.gov/forms/"),
    "AZ": ("azcourts.gov", None),
    "CO": ("coloradojudicial.gov", None),
    "GA": ("georgiacourts.gov", None),
    "IN": ("in.gov", None),
    "MA": ("mass.gov", None),
    "MN": ("mncourts.gov", "https://www.mncourts.gov/Help-Topics/Court-Forms.aspx"),
    "WI": ("wicourts.gov", "https://www.wicourts.gov/forms1/index.jsp"),
    "NC": ("nccourts.gov", "https://www.nccourts.gov/documents/forms"),
    "VA": ("vacourts.gov", "https://www.vacourts.gov/forms/forms.html"),
    "OR": ("courts.oregon.gov", None),
    "TN": ("tncourts.gov", None),
    "MO": ("courts.mo.gov", None),
    "CT": ("jud.ct.gov", "https://www.jud.ct.gov/forms/"),
    "SC": ("sccourts.org", None),
    "IA": ("iowacourts.gov", None),
    "KS": ("kscourts.gov", None),
    "KY": ("kycourts.gov", None),
    "LA": ("lasc.org", None),
    "OK": ("oscn.net", None),
    "NV": ("nvcourts.gov", None),
    "FL": ("flcourts.gov", None),
}

_FORMS_EXTRA = ("template", "paperwork", "filing packet", "blank form")


def is_forms_query(query: str) -> bool:
    low = query.lower()
    if re.search(r"\bforms?\b", low):
        return True
    return any(k in low for k in _FORMS_EXTRA)


def _dedupe(results: list[dict], limit: int) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for r in results:
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        out.append(r)
        if len(out) >= limit:
            break
    return out


def search_forms(query: str, state_abbr: str | None = None, limit: int = 5) -> list[dict]:
    """Official court forms: the routed state's judiciary library first
    (IL approved statewide forms, CA Judicial Council forms, TX via
    TexasLawHelp, other states via the registry), then the federal
    forms library on uscourts.gov."""
    out: list[dict] = []
    if state_abbr == "IL":
        res = _fetch_gated_result(
            "Illinois Courts — Approved Statewide Forms",
            "https://www.ilcourts.gov/forms/approved-forms/",
            "Illinois Supreme Court standardized forms",
            "Approved Forms — Illinois Courts",
        )
        if res:
            out.append(res)
        out += _search_site(query, "ilcourts.gov",
                            "Illinois Courts — Approved Statewide Forms",
                            limit=2, path_hint="form")
    elif state_abbr == "CA":
        res = _fetch_gated_result(
            "California Judicial Council Forms",
            "https://www.courts.ca.gov/forms.htm",
            "California Judicial Council forms",
            "Forms — California Courts",
        )
        if res:
            out.append(res)
        out += _search_site(query, "courts.ca.gov",
                            "California Judicial Council Forms",
                            limit=2, path_hint="form")
    elif state_abbr == "TX":
        res = _fetch_gated_result(
            "TexasLawHelp — Forms & Packets",
            "https://texaslawhelp.org/",
            "TexasLawHelp free legal forms and packets",
            "TexasLawHelp",
        )
        if res:
            out.append(res)
        out += _search_site(query, "texaslawhelp.org",
                            "TexasLawHelp — Forms & Packets", limit=2)
    elif state_abbr and state_abbr in STATE_JUDICIARY:
        domain, forms_url = STATE_JUDICIARY[state_abbr]
        name = STATES[state_abbr][0]
        if forms_url:
            res = _fetch_gated_result(
                f"{name} Courts — Forms", forms_url,
                f"{name} court forms", f"Forms — {name} Courts",
            )
            if res:
                out.append(res)
        out += _search_site(query, domain, f"{name} Courts — Forms",
                            limit=2, path_hint="form")
    out += _search_site(query, "uscourts.gov",
                        "Federal Court Forms (uscourts.gov)",
                        limit=2, path_hint="forms")
    res = _fetch_gated_result(
        "Federal Court Forms (uscourts.gov)",
        "https://www.uscourts.gov/forms",
        "U.S. Courts forms library",
        "Forms — United States Courts",
    )
    if res:
        out.append(res)
    return _dedupe(out, limit)


# ---- Court rules + jury instructions (A30-A33) --------------------------------

_RULES_KEYWORDS = (
    "rules of civil procedure", "rules of criminal procedure",
    "rules of evidence", "rules of appellate procedure",
    "rules of bankruptcy procedure", "federal rules", "frcp", "frcrp",
    "frap", "local rules", "rules of court", "court rules",
    "rule of civil procedure", "rule of evidence",
)

_LOCAL_RULES: dict[str, tuple[str, str]] = {
    "IL": ("U.S. District Court — N.D. Illinois, Local Rules",
           "https://www.ilnd.uscourts.gov/LocalRules.aspx"),
    "CA": ("U.S. District Court — C.D. California, Local Rules",
           "https://www.cacd.uscourts.gov/court-procedures/local-rules"),
    "NY": ("U.S. District Court — S.D. New York, Local Rules",
           "https://www.nysd.uscourts.gov/rules"),
    "TX": ("U.S. District Court — N.D. Texas, Local Rules",
           "https://www.txnd.uscourts.gov/local-court-rules"),
}


def is_rules_query(query: str) -> bool:
    low = query.lower()
    if any(k in low for k in _RULES_KEYWORDS):
        return True
    if re.search(r"\brule\s+\d+", low) and any(
        w in low for w in ("procedure", "court", "federal", "civil",
                           "criminal", "evidence", "appellate",
                           "supreme", "bystander", "illinois", "local")
    ):
        return True
    return False


def search_rules(query: str, state_abbr: str | None = None, limit: int = 5) -> list[dict]:
    """Procedure rules: the Federal Rules (uscourts.gov), federal local
    rules for major districts, and the routed state's court rules."""
    out: list[dict] = []
    low = query.lower()
    out += _search_site(query, "uscourts.gov",
                        "Federal Rules of Practice & Procedure (uscourts.gov)",
                        limit=2, path_hint="rules")
    res = _fetch_gated_result(
        "Federal Rules of Practice & Procedure (uscourts.gov)",
        "https://www.uscourts.gov/rules-policies/current-rules-practice-procedure",
        "Federal Rules of Practice & Procedure",
        "Current Rules of Practice & Procedure — United States Courts",
    )
    if res:
        out.append(res)
    if "local rule" in low:
        targets = [state_abbr] if state_abbr in _LOCAL_RULES else ["IL", "NY", "CA"]
        for ab in targets:
            label, url = _LOCAL_RULES[ab]  # type: ignore[index]
            res = _fetch_gated_result(label, url, "Local Rules", label)
            if res:
                out.append(res)
    if state_abbr == "IL":
        m = re.search(r"rule\s+(\d+)", low)
        short = f"Illinois Supreme Court Rule {m.group(1)}" if m else query
        out += _search_site(short, "ilcourts.gov", "Illinois Supreme Court Rules",
                            limit=2, path_hint="rule")
        out += _search_site(short, "law.justia.com",
                            "Justia — Illinois Court Rules", limit=2,
                            path_hint="/court-rules/illinois")
        if m:
            res = _fetch_gated_result(
                "Illinois Supreme Court Rules (ilcourts.gov)",
                "https://www.illinoiscourts.gov/rules/supreme-court-rules",
                f"Ill. S. Ct. R. {m.group(1)}",
                f"Illinois Supreme Court Rule {m.group(1)} — official rules index")
            if res:
                out.insert(0, res)
    elif state_abbr == "CA":
        out += _search_site(query, "courts.ca.gov", "California Rules of Court",
                            limit=2, path_hint="rule")
    elif state_abbr and state_abbr in STATE_JUDICIARY:
        domain = STATE_JUDICIARY[state_abbr][0]
        name = STATES[state_abbr][0]
        out += _search_site(query, domain, f"{name} Court Rules",
                            limit=2, path_hint="rule")
    return _dedupe(out, limit)


def is_jury_query(query: str) -> bool:
    return "jury instruction" in query.lower()


def search_jury_instructions(query: str, state_abbr: str | None = None,
                             limit: int = 4) -> list[dict]:
    """Pattern jury instructions: Seventh Circuit patterns plus the
    routed state's patterns (CACI/CALCRIM for California)."""
    out: list[dict] = []
    out += _search_site(query, "ca7.uscourts.gov",
                        "Seventh Circuit Pattern Jury Instructions", limit=2)
    if state_abbr == "CA":
        out += _search_site(query, "courts.ca.gov",
                            "California Jury Instructions (CACI / CALCRIM)", limit=2)
    elif state_abbr and state_abbr in STATE_JUDICIARY:
        domain = STATE_JUDICIARY[state_abbr][0]
        name = STATES[state_abbr][0]
        out += _search_site(query, domain, f"{name} Pattern Jury Instructions", limit=2)
    else:
        for r in search_web(f"pattern jury instructions {query}", limit=2):
            r = dict(r)
            r["source"] = "Pattern Jury Instructions"
            out.append(r)
    return _dedupe(out, limit)


# ---- Tax: IRS (A9) --------------------------------------------------------------

_TAX_KEYWORDS = (
    "irs", "internal revenue", "revenue ruling", "revenue procedure",
    "income tax", "tax refund", "tax court", "tax lien", "tax levy",
    "earned income credit", "child tax credit",
)


def is_tax_query(query: str) -> bool:
    low = query.lower()
    if any(k in low for k in _TAX_KEYWORDS):
        return True
    return bool(re.search(r"\bpublication\s+\d{1,4}\b", low))


def search_irs(query: str, limit: int = 4) -> list[dict]:
    """IRS sources: a cited Publication resolves to its official page;
    IRM asks get the Internal Revenue Manual index; rulings go to the
    Internal Revenue Bulletin; everything else is an irs.gov search."""
    out: list[dict] = []
    low = query.lower()
    m = re.search(r"\bpublication\s+(\d{1,4})\b", low)
    if m:
        res = _fetch_gated_result(
            "IRS — Publications",
            f"https://www.irs.gov/publications/p{m.group(1)}",
            f"IRS Publication {m.group(1)}",
            f"Publication {m.group(1)} — IRS",
        )
        if res:
            out.append(res)
    if "internal revenue manual" in low or re.search(r"\birm\b", low):
        res = _fetch_gated_result(
            "IRS — Internal Revenue Manual",
            "https://www.irs.gov/irm",
            "Internal Revenue Manual",
            "Internal Revenue Manual — IRS",
        )
        if res:
            out.append(res)
    if "revenue ruling" in low or "revenue procedure" in low:
        out += _search_site(query, "irs.gov",
                            "IRS — Internal Revenue Bulletin",
                            limit=2, path_hint="irb")
    out += _search_site(query, "irs.gov", "IRS", limit=3)
    return _dedupe(out, limit)


# ---- Federal sentencing: U.S. Sentencing Commission (A10) -----------------------

def is_sentencing_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in (
        "sentencing guideline", "ussc", "guidelines manual",
        "federal sentencing", "sentencing range", "offense level",
    ))


def search_ussc(query: str, limit: int = 3) -> list[dict]:
    out: list[dict] = []
    res = _fetch_gated_result(
        "U.S. Sentencing Commission — Guidelines",
        "https://www.ussc.gov/guidelines",
        "Federal Sentencing Guidelines Manual",
        "Guidelines — U.S. Sentencing Commission",
    )
    if res:
        out.append(res)
    out += _search_site(query, "ussc.gov", "U.S. Sentencing Commission", limit=2)
    return _dedupe(out, limit)


# ---- Case-law leftovers: SCOTUS, OpenJurist, state high courts (A19/A21/A22) -----

def is_scotus_query(query: str) -> bool:
    low = query.lower()
    return "supreme court" in low and any(
        k in low for k in ("opinion", "decided", "ruling", "holding",
                           "case", "v.", "recent", "latest")
    )


def search_scotus(query: str, limit: int = 3) -> list[dict]:
    """U.S. Supreme Court slip opinions from supremecourt.gov — fresher
    than any aggregator on decision day."""
    out: list[dict] = []
    out += _search_site(query, "supremecourt.gov",
                        "U.S. Supreme Court — Opinions",
                        limit=limit, path_hint="opinions")
    low = query.lower()
    if any(k in low for k in ("recent", "latest", "new", "this term")):
        res = _fetch_gated_result(
            "U.S. Supreme Court — Opinions",
            "https://www.supremecourt.gov/opinions/opinions.aspx",
            "Opinions of the Court",
            "Opinions — Supreme Court of the United States",
        )
        if res:
            out.append(res)
    return _dedupe(out, limit)


def search_openjurist(query: str, limit: int = 2) -> list[dict]:
    """OpenJurist: static historical federal opinions (deep-history
    supplement to CourtListener; Cloudflare-walled from some egress)."""
    return _search_site(query, "openjurist.org", "OpenJurist", limit=limit)


def search_highcourt(query: str, state_abbr: str, limit: int = 2) -> list[dict]:
    """The routed state's own judiciary opinion pages — fresh state
    supreme/appellate opinions before aggregators index them."""
    if state_abbr not in STATE_JUDICIARY:
        return []
    domain = STATE_JUDICIARY[state_abbr][0]
    name = STATES[state_abbr][0]
    return _search_site(query, domain, f"{name} Courts — Opinions",
                        limit=limit, path_hint="opinion")


def _looks_like_case_name(query: str) -> bool:
    return bool(re.search(r"\bv\.\s|\bvs\.\s", query)) or " v " in f" {query} "


# ---- Secondary: Uniform Laws, Bouvier's, Nolo (A23-A25) ----------------------------

_UNIFORM_KEYWORDS = (
    "uniform commercial code", "uniform act", "uniform probate code",
    "uniform trade secrets", "uniform parentage", "uifsa", "uccjea",
    "ucc article", "u.c.c.",
)


def is_uniform_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _UNIFORM_KEYWORDS)


def search_uniform(query: str, limit: int = 3) -> list[dict]:
    """Uniform Law Commission: the free final-act text behind most
    state codes (UCC, UPA, UTMA…)."""
    out: list[dict] = []
    out += _search_site(query, "uniformlaws.org",
                        "Uniform Law Commission", limit=2)
    res = _fetch_gated_result(
        "Uniform Law Commission",
        "https://www.uniformlaws.org/acts",
        "Uniform Acts",
        "Acts — Uniform Law Commission",
    )
    if res:
        out.append(res)
    return _dedupe(out, limit)


def search_bouvier(term: str, limit: int = 2) -> list[dict]:
    """Bouvier's Law Dictionary (1856, public domain) via the
    constitution.org mirror. The mirror index is fetch-gated AND
    content-checked (the host has served parked pages to some egress),
    so a result exists only when the page is genuinely Bouvier's."""
    out: list[dict] = []
    out += _search_site(f"{term} Bouvier", "constitution.org",
                        "Bouvier's Law Dictionary (1856)",
                        limit=limit, path_hint="bouv")
    if out or len(term.split()) > 3:
        # Entry pages found (or this was never a short definition
        # ask) — the bare index link would only add noise.
        return _dedupe(out, limit)
    page = _fetch("https://constitution.org/bouv/bouvier.htm")
    if page and "bouvier" in _clean(page).lower():
        out.append(
            _result(
                "Bouvier's Law Dictionary (1856)",
                _page_title(page) or "Bouvier's Law Dictionary — Index",
                "Bouvier's Law Dictionary (1856)",
                "https://constitution.org/bouv/bouvier.htm",
                _page_snippet(page),
            )
        )
    return _dedupe(out, limit)


def search_nolo(term: str, limit: int = 2) -> list[dict]:
    """Nolo's Plain-English Law Dictionary term pages (fetch-gated;
    the host is Cloudflare-walled from some egress). A page counts
    only when its title actually carries the term."""
    slug = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")
    if not slug:
        return []
    url = f"https://www.nolo.com/dictionary/{slug}-term.html"
    page = _fetch(url)
    if not page:
        return []
    title = _page_title(page)
    words = [w for w in slug.split("-") if len(w) > 2]
    if words and not any(w in title.lower() for w in words):
        return []
    return [
        _result(
            "Nolo — Plain-English Law Dictionary",
            title or f"{term} — Nolo Dictionary",
            "Nolo Plain-English Law Dictionary",
            url,
            _page_snippet(page),
        )
    ][:limit]


# ---- Self-help / legal aid (A26-A29) ----------------------------------------------

_LEGALAID_KEYWORDS = (
    "legal aid", "free legal", "self-help", "self help", "pro se",
    "can't afford", "cannot afford", "cant afford", "low income",
    "low-income", "legal assistance", "help filing", "legal clinic",
)


def is_legalaid_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _LEGALAID_KEYWORDS)


def search_legalaid(query: str, state_abbr: str | None = None,
                    limit: int = 5) -> list[dict]:
    """Plain-language self-help and legal-aid routes: Illinois Legal
    Aid Online, the CA Courts Self-Help Center, the LawHelp.org
    national directory, and ABA Free Legal Answers."""
    out: list[dict] = []
    if state_abbr in (None, "IL"):
        res = _fetch_gated_result(
            "Illinois Legal Aid Online",
            "https://www.illinoislegalaid.org/legal-information",
            "Illinois Legal Aid Online — legal information library",
            "Legal Information — Illinois Legal Aid Online",
        )
        if res:
            out.append(res)
        out += _search_site(query, "illinoislegalaid.org",
                            "Illinois Legal Aid Online", limit=2)
    if state_abbr == "CA":
        res = _fetch_gated_result(
            "California Courts — Self-Help Center",
            "https://www.courts.ca.gov/selfhelp.htm",
            "California Courts Self-Help Center",
            "Self-Help — California Courts",
        )
        if res:
            out.append(res)
        out += _search_site(query, "courts.ca.gov",
                            "California Courts — Self-Help Center", limit=2)
    res = _fetch_gated_result(
        "LawHelp.org — Legal Aid Directory",
        "https://www.lawhelp.org/",
        "LawHelp.org national legal-aid network",
        "LawHelp.org",
    )
    if res:
        out.append(res)
    if state_abbr and state_abbr in STATES:
        out += _search_site(f"legal aid {query}", "lawhelp.org",
                            "LawHelp.org — Legal Aid Directory", limit=2)
    res = _fetch_gated_result(
        "ABA Free Legal Answers",
        "https://www.abafreelegalanswers.org/",
        "ABA Free Legal Answers",
        "Free Legal Answers — American Bar Association",
    )
    if res:
        out.append(res)
    return _dedupe(out, limit)


# ---- Agencies (A11-A17): intent-gated, fetch-gated, degrade silently --------------

_AGENCY_FAMILIES: list[tuple[tuple[str, ...], tuple[tuple, ...]]] = [
    # EEOC — employment discrimination (A11)
    (("eeoc", "discrimination", "title vii", "charge of discrimination",
      "americans with disabilities act", "age discrimination",
      "pregnancy discrimination", "right to sue letter"),
     (("site", "eeoc.gov", "EEOC", ""),)),
    # SSA POMS + HALLEX — disability adjudication rulebooks (A12)
    (("ssdi", "ssi benefits", "social security disability",
      "disability benefits", "disability claim denied", "hallex",
      "poms", "social security appeal"),
     (("gate", "SSA — HALLEX (Appeals Manual)",
       "https://www.ssa.gov/OP_Home/hallex/hallex.html",
       "HALLEX — SSA Office of Hearings Operations"),
      ("site", "ssa.gov", "SSA — HALLEX", ""),
      ("site", "secure.ssa.gov", "SSA — POMS", ""))),
    # NLRB — labor (A13)
    (("nlrb", "unfair labor practice", "labor board",
      "collective bargaining", "union organizing"),
     (("site", "nlrb.gov", "NLRB — Board Decisions", ""),)),
    # BIA / AG precedent decisions — immigration (A14)
    (("immigration", "deportation", "removal proceedings", "asylum",
      "board of immigration appeals", "green card denial",
      "immigration appeal"),
     (("gate", "EOIR — BIA / Attorney General Precedent Decisions",
       "https://www.justice.gov/eoir/ag-and-bia-precedent-decisions",
       "AG and BIA Precedent Decisions — EOIR"),
      ("site", "justice.gov", "EOIR — BIA/AG Precedent Decisions", "eoir"))),
    # DOL Wage & Hour — opinion letters + FOH (A15)
    (("overtime", "flsa", "wage and hour", "unpaid wages",
      "minimum wage violation", "employee misclassification"),
     (("site", "dol.gov", "U.S. Dept. of Labor — Wage & Hour", ""),)),
    # GAO legal decisions / Red Book (A16)
    (("bid protest", "appropriations law", "gao decision",
      "fiscal law", "antideficiency"),
     (("site", "gao.gov", "GAO — Legal Decisions & Red Book", ""),)),
    # VA M21-1 adjudication manual (A17)
    (("va claim", "va disability", "veterans benefits",
      "veterans affairs claim", "m21-1", "va benefits appeal"),
     (("site", "knowva.ebenefits.va.gov", "VA M21-1 Adjudication Manual", ""),
      ("site", "va.gov", "U.S. Department of Veterans Affairs", ""))),
]


def search_agencies(query: str, limit: int = 4) -> list[dict]:
    """Agency rulebooks and precedent, routed by topic family. At most
    two families run per query; every route is fetch-gated or
    site-searched, so a bot-walled agency degrades to silence."""
    low = query.lower()
    out: list[dict] = []
    families_hit = 0
    for keywords, routes in _AGENCY_FAMILIES:
        if families_hit >= 2 or len(out) >= limit:
            break
        if not any(k in low for k in keywords):
            continue
        families_hit += 1
        for route in routes:
            if route[0] == "gate":
                _, label, url, cite = route
                res = _fetch_gated_result(label, url, cite, label)
                if res:
                    out.append(res)
            else:
                _, domain, label, hint = route
                out += _search_site(query, domain, label, limit=2,
                                    path_hint=hint)
    return _dedupe(out, limit)


# ---- Attorney General opinions (A35) ------------------------------------------------

def is_ag_opinion_query(query: str) -> bool:
    low = query.lower()
    return "attorney general opinion" in low or bool(
        re.search(r"\bag\s+opinion\b", low)
    )


def search_ag_opinions(query: str, state_abbr: str | None = None,
                       limit: int = 3) -> list[dict]:
    out: list[dict] = []
    if state_abbr == "IL":
        out += _search_site(query, "illinois.gov",
                            "Illinois Attorney General Opinions",
                            limit=2, path_hint="ag")
    def _ag_like(url: str) -> bool:
        u = url.lower()
        return ("opinion" in u or "attorneygeneral" in u or "/ag/" in u
                or u.rstrip("/").endswith("/ag"))

    if state_abbr and state_abbr in STATES:
        name = STATES[state_abbr][0]
        for r in search_web(f"{name} attorney general opinion {query}", limit=4):
            if not _ag_like(r["url"]):
                continue
            r = dict(r)
            r["source"] = f"Attorney General Opinions — {name}"
            out.append(r)
    else:
        for r in search_web(f"attorney general opinion {query}", limit=4):
            if not _ag_like(r["url"]):
                continue
            r = dict(r)
            r["source"] = "Attorney General Opinions"
            out.append(r)
    return _dedupe(out, limit)


# ---- State bar ethics opinions (A36): extends the Model Rules pass -------------------

def search_bar_ethics(query: str, state_abbr: str | None = None,
                      limit: int = 3) -> list[dict]:
    out: list[dict] = []
    if state_abbr == "CA":
        out += _search_site(query, "calbar.ca.gov",
                            "State Bar of California — Ethics Opinions", limit=2)
    elif state_abbr == "IL":
        out += _search_site(query, "isba.org",
                            "ISBA Ethics Opinions", limit=2)
    if state_abbr and state_abbr in STATES:
        name = STATES[state_abbr][0]
        for r in search_web(f"{name} state bar ethics opinion {query}", limit=4):
            u = r["url"].lower()
            host = urllib.parse.urlparse(u).netloc
            # Only relabel results that plausibly ARE bar ethics
            # material — a generic page must never wear the bar's name.
            if "bar" not in host and "ethic" not in u:
                continue
            r = dict(r)
            r["source"] = f"State Bar Ethics Opinions — {name}"
            out.append(r)
    return _dedupe(out, limit)


# ---- Federal Judicial Center publications (A34) ---------------------------------------

_FJC_KEYWORDS = (
    "scientific evidence", "expert witness", "expert testimony",
    "reference manual on scientific evidence", "benchbook", "daubert",
)


def is_fjc_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _FJC_KEYWORDS)


def search_fjc(query: str, limit: int = 3) -> list[dict]:
    return _search_site(query, "fjc.gov",
                        "Federal Judicial Center — Publications", limit=limit)


# ---- Legislation: Congress.gov + GovTrack + state bills (A6/A7, B1 hook) --------------
# Congress.gov structured data needs an owner key (Bucket B1). Until
# CONGRESS_API_KEY is set on the server, this uses the shared DEMO_KEY
# at light volume only — DEMO_KEY is rate-limited globally, so the
# fetcher is intent-gated and makes at most two API calls per query.
# When the owner's key lands in env, the same code uses it with no
# change. GovTrack and state bill pages are keyless patterns.

_BILL_NUM_RE = re.compile(
    r"\b(H\.?\s?R\.?|S\.|H\.?\s?J\.?\s?Res\.?|S\.?\s?J\.?\s?Res\.?)\s*(\d{1,5})\b",
    re.IGNORECASE,
)
_BILL_TYPES = {
    "hr": ("hr", "house-bill"), "s": ("s", "senate-bill"),
    "hjres": ("hjres", "house-joint-resolution"),
    "sjres": ("sjres", "senate-joint-resolution"),
}


def is_legislation_query(query: str) -> bool:
    low = query.lower()
    if _BILL_NUM_RE.search(query):
        return True
    if "congress.gov" in low or "govtrack" in low:
        return True
    if re.search(r"\bbill\b", low):
        return True
    if "legislation" in low and any(
        k in low for k in ("status", "passed", "pending", "current")
    ):
        return True
    return False


def _congress_key() -> str:
    return os.environ.get("CONGRESS_API_KEY") or "DEMO_KEY"


def search_congress(query: str, limit: int = 3) -> list[dict]:
    out: list[dict] = []
    key = _congress_key()
    m = _BILL_NUM_RE.search(query)
    if m:
        raw = re.sub(r"[^a-z]", "", m.group(1).lower())
        num = m.group(2)
        if raw in _BILL_TYPES:
            api_type, slug = _BILL_TYPES[raw]
            for congress in ("119", "118"):
                url = (
                    f"https://api.congress.gov/v3/bill/{congress}/{api_type}/{num}"
                    f"?format=json&api_key={key}"
                )
                payload = _fetch_json(url)
                bill = (payload or {}).get("bill") if payload else None
                if not bill:
                    continue
                latest = bill.get("latestAction") or {}
                snippet = latest.get("text") or ""
                if latest.get("actionDate"):
                    snippet = f"{latest['actionDate']}: {snippet}"
                out.append(
                    _result(
                        "Congress.gov",
                        bill.get("title") or f"{api_type.upper()} {num}",
                        f"{api_type.upper()} {num} — {congress}th Congress",
                        f"https://www.congress.gov/bill/{congress}th-congress/{slug}/{num}",
                        snippet,
                    )
                )
                break
    if not out:
        url = (
            "https://api.congress.gov/v3/bill?format=json&limit=25"
            f"&sort=updateDate+desc&api_key={key}"
        )
        payload = _fetch_json(url)
        stop = {"the", "bill", "act", "what", "status", "current",
                "passed", "does", "about", "with", "from"}
        words = [w for w in re.findall(r"[a-z]{4,}", query.lower())
                 if w not in stop]
        for bill in (payload or {}).get("bills") or []:
            title = bill.get("title") or ""
            if not title or not any(w in title.lower() for w in words):
                continue
            congress = str(bill.get("congress") or "")
            btype = str(bill.get("type") or "").lower()
            number = str(bill.get("number") or "")
            link = bill.get("url") or (
                f"https://www.congress.gov/bill/{congress}th-congress/"
                f"{btype}/{number}"
            )
            latest = bill.get("latestAction") or {}
            out.append(
                _result(
                    "Congress.gov",
                    title,
                    f"{btype.upper()} {number} — {congress}th Congress",
                    link,
                    latest.get("text") or "",
                )
            )
            if len(out) >= limit:
                break
    return out[:limit]


def search_legislation(query: str, state_abbr: str | None = None,
                       limit: int = 5) -> list[dict]:
    """Legislation pass: Congress.gov structured bill data, GovTrack
    coverage, and — with a jurisdiction — the state legislature's own
    bill pages via the registry host."""
    out: list[dict] = []
    out += search_congress(query, limit=3)
    out += _search_site(query, "govtrack.us", "GovTrack", limit=2)
    if state_abbr and state_abbr in STATES:
        host = STATES[state_abbr][3]
        name = STATES[state_abbr][0]
        out += _search_site(query, host, f"{name} Legislature — Bills",
                            limit=2)
    return _dedupe(out, limit)


# ---- Rulemaking: Regulations.gov (B2 hook) ----------------------------------------------
# The notice-and-comment half eCFR/Federal Register don't cover. Uses
# API_DATA_GOV_KEY (or DATA_GOV_KEY) when the owner has done the free
# api.data.gov signup; until then DEMO_KEY at light volume — the
# fetcher is intent-gated to rulemaking asks and capped at one call.

_RUlemaking_KEYWORDS = (
    "proposed rule", "notice and comment", "comment on the rule",
    "rulemaking", "regulations.gov", "comment period", "proposed regulation",
)


def is_rulemaking_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in _RUlemaking_KEYWORDS)


def search_regulations_gov(query: str, limit: int = 3) -> list[dict]:
    key = (
        os.environ.get("API_DATA_GOV_KEY")
        or os.environ.get("DATA_GOV_KEY")
        or "DEMO_KEY"
    )
    url = "https://api.regulations.gov/v4/documents?" + urllib.parse.urlencode(
        {"filter[searchTerm]": query, "page[size]": limit * 2, "api_key": key}
    )
    payload = _fetch_json(url)
    if not payload:
        return []
    out: list[dict] = []
    for doc in (payload.get("data") or [])[:limit]:
        if not isinstance(doc, dict):
            continue
        attrs = doc.get("attributes") or {}
        doc_id = doc.get("id") or ""
        title = attrs.get("title") or ""
        if not title or not doc_id:
            continue
        dtype = attrs.get("documentType") or "Document"
        posted = attrs.get("postedDate") or ""
        out.append(
            _result(
                "Regulations.gov",
                title,
                f"{dtype} — {posted}" if posted else dtype,
                f"https://www.regulations.gov/document/{doc_id}",
                f"Regulations.gov {dtype.lower()} in docket "
                f"{attrs.get('docketId') or '—'}.",
            )
        )
    return out



# ---- Law-school scholarship: open-access repositories (2026-12-11) ----------
# Law universities' open repositories (bepress law reviews, SSRN public
# abstracts, university law-library guides) plus OpenAlex/Semantic Scholar
# APIs (keyless, rate-limited, best-effort). Paywalled databases behind
# university sign-ins are NOT accessed: shared credentials would breach
# institutional licenses. Lawful routes are documented in the audit report.

def is_scholarship_query(query: str) -> bool:
    low = query.lower()
    return any(k in low for k in (
        "law review", "law journal", "scholarship", "academic", "article",
        "university", "law school", "ssrn", "treatise", "commentary",
        "secondary source", "legal research guide",
    ))

def search_scholarship(query: str, limit: int = 5) -> list[dict]:
    out: list[dict] = []
    out += _search_site(query, "law.bepress.com",
                        "Law-school repositories (bepress)", limit=2)
    out += _search_site(query, "papers.ssrn.com",
                        "SSRN (public abstracts)", limit=1)
    # OpenAlex keyless API (shared-IP budget; degrades silently)
    payload = _fetch_json(
        "https://api.openalex.org/works?"
        + urllib.parse.urlencode({"search": query, "per-page": 3,
                                  "filter": "type:article"}))
    for item in ((payload or {}).get("results") or [])[:3]:
        title = item.get("display_name") or "Scholarly work"
        year = item.get("publication_year") or ""
        # v1.4.3: never link openalex.org/W... work pages (they 500 in
        # the in-app reader). DOI first, then the open-access landing
        # page, then the primary location; drop the result if none.
        link = item.get("doi") or ""
        if not link:
            for loc_key in ("best_oa_location", "primary_location"):
                loc = item.get(loc_key) or {}
                cand = loc.get("landing_page_url") or ""
                if cand.startswith("http") and "openalex.org" not in cand:
                    link = cand
                    break
        if not link:
            continue
        out.append(_result("Scholarship (OpenAlex index)", title,
                           str(year), link, ""))
    return _dedupe(out, limit)

# ---- Arizona Revised Statutes: dedicated handler (2026-12-11) ---------------
_ARS_RE = re.compile(r"(?:A\.?R\.?S\.?|Arizona Revised Statutes?)\s*(?:§|section)?\s*(\d+)-(\d+(?:\.\d+)?)", re.IGNORECASE)

def search_arizona(query: str, limit: int = 5) -> list[dict]:
    out: list[dict] = []
    for m in _ARS_RE.finditer(query):
        title_no, section = m.group(1), m.group(2)
        sec_file = section.split(".")[0].zfill(5)
        if "." in section:
            sec_file += "-" + section.split(".")[1]
        res = _fetch_gated_result(
            "Arizona Revised Statutes (azleg.gov)",
            f"https://www.azleg.gov/ars/{title_no}/{sec_file}.htm",
            f"A.R.S. § {title_no}-{section}",
            f"Arizona Revised Statutes § {title_no}-{section} — official text")
        if res:
            out.append(res)
    out += _search_site(query, "azleg.gov",
                        "Arizona Revised Statutes (azleg.gov)", limit=2)
    out += _search_site(query, "law.justia.com",
                        "Justia — Arizona Revised Statutes", limit=2,
                        path_hint="/codes/arizona")
    return out[:limit]


# ---- Concept/doctrine questions (2026-12-11) -------------------------------
_DOCTRINES = ("fruit of the poisonous tree","exclusionary rule","inevitable discovery","independent source","attenuation doctrine","good faith exception","plain view","probable cause","reasonable suspicion","due process","equal protection","double jeopardy","speedy trial","Miranda rights","habeas corpus","res judicata","collateral estoppel","stare decisis","strict scrutiny","rational basis","qualified immunity","absolute immunity","standing to sue","statute of limitations","burden of proof","preponderance of the evidence","beyond a reasonable doubt","clear and convincing evidence")
_CONCEPT_STOP = {"what","does","mean","means","meaning","legal","term","actually","isnt","isn","secondary","charge","charges","catch","while","penal","institution","arresting","case","dismissed","jurisdiction","chicago","illinois","the","a","an","of","in","on","to","for","and","or","is","are","how","why","when","where","which","who","if","i","my","me","do","does","did","can","could","would","should","under","about","with","from","that","this","it","be","was","were"}
def concept_phrase(query):
    low=query.lower()
    m=re.search(r'["\u201c]([^"\u201d]{3,80})["\u201d]',query)
    if m: return m.group(1).strip()
    for d in _DOCTRINES:
        if d.lower() in low: return d
    return None
def concept_terms(query):
    phrase=concept_phrase(query)
    if phrase: return phrase
    words=[w for w in re.findall(r"[a-z][a-z\-']+",query.lower()) if w not in _CONCEPT_STOP and len(w)>2]
    return " ".join(words[:6])
def is_concept_query(query):
    low=query.lower()
    return bool(concept_phrase(query)) or any(k in low for k in ("what does","what is the legal","legal term","doctrine","mean?","meaning of"))
def search_concept(query, jurisdiction=None, limit=8):
    terms=concept_terms(query)
    if not terms: return []
    out=[]
    out+=search_lii(terms,limit=2)
    out+=search_courtlistener(f'"{terms}"',jurisdiction,limit=4)
    out+=search_courtlistener_web(f'"{terms}"',jurisdiction,limit=3)
    out+=_search_site(terms,"law.justia.com","Justia",limit=2)
    out+=_search_site(terms,"law.bepress.com","Law-school repositories (bepress)",limit=2)
    out+=search_scholarship(terms,limit=2)
    return _dedupe(out,limit)

# ---- Combined research -------------------------------------------------------

def research(query: str, jurisdiction: str | None = None) -> dict:
    """Run all sources in parallel and return a combined, de-duplicated
    result set. Every source is failure-isolated; a source that errors
    or times out simply contributes nothing."""
    query = (query or "").strip()
    if not query:
        raise ResearchError("A non-empty 'query' is required.")
    jurisdiction = (jurisdiction or "").strip() or None

    state = resolve_state(jurisdiction) or resolve_state(query)
    term = definition_term(query)
    ethics = is_ethics_query(query)
    citation = is_citation_query(query)
    forms = is_forms_query(query)
    rules = is_rules_query(query)
    legislation = is_legislation_query(query)
    case_like = _looks_like_case_name(query)
    concept = is_concept_query(query)

    jobs: dict[str, tuple] = {
        "courtlistener": (search_courtlistener, (query, jurisdiction)),
        "courtlistener_web": (search_courtlistener_web, (query, jurisdiction)),
        "casemine": (search_casemine, (query,)),
        "wex": (search_lii, (term or query,)),
        "ecfr": (search_ecfr, (query,)),
        "fedreg": (search_federal_register, (query,)),
        "govinfo": (search_govinfo, (query,)),
        "uscode": (search_uscode, (query,)),
        "web": (search_web, (query, jurisdiction)),
        "agencies": (search_agencies, (query,)),
    }
    if term:
        jobs["blacks"] = (search_blacks, (term,))
        jobs["bouvier"] = (search_bouvier, (term,))
        jobs["nolo"] = (search_nolo, (term,))
    if state:
        jobs["state"] = (search_state_law, (query, state))
    else:
        jobs["state"] = (search_state_general, (query,))
    if ethics:
        jobs["ethics"] = (search_ethics, (query, state))
        jobs["bar_ethics"] = (search_bar_ethics, (query, state))
    if citation:
        jobs["citation"] = (search_citation_lookup, (query,))
    if forms:
        jobs["forms"] = (search_forms, (query, state))
    if rules:
        jobs["rules"] = (search_rules, (query, state))
    if is_jury_query(query):
        jobs["jury"] = (search_jury_instructions, (query, state))
    if is_edgar_query(query):
        jobs["edgar"] = (search_edgar, (query,))
    if is_loc_query(query) or legislation:
        jobs["loc"] = (search_loc, (query,))
    if legislation:
        jobs["legislation"] = (search_legislation, (query, state))
    if is_rulemaking_query(query):
        jobs["reggov"] = (search_regulations_gov, (query,))
    if is_tax_query(query):
        jobs["irs"] = (search_irs, (query,))
    if is_sentencing_query(query):
        jobs["ussc"] = (search_ussc, (query,))
    if is_scotus_query(query):
        jobs["scotus"] = (search_scotus, (query,))
    if case_like:
        jobs["openjurist"] = (search_openjurist, (query,))
        if state:
            jobs["highcourt"] = (search_highcourt, (query, state))
    if is_uniform_query(query):
        jobs["uniform"] = (search_uniform, (query,))
    if is_ag_opinion_query(query):
        jobs["ag_opinions"] = (search_ag_opinions, (query, state))
    if is_legalaid_query(query):
        jobs["legalaid"] = (search_legalaid, (query, state))
    if is_fjc_query(query):
        jobs["fjc"] = (search_fjc, (query,))
    if is_scholarship_query(query):
        jobs["scholarship"] = (search_scholarship, (query,))
    if concept:
        jobs["concept"] = (search_concept, (query, jurisdiction))
        jobs["scholarship"] = (search_scholarship, (concept_terms(query),))

    found: dict[str, list[dict]] = {name: [] for name in jobs}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {
            name: pool.submit(fn, *args) for name, (fn, args) in jobs.items()
        }
        for name, fut in futures.items():
            try:
                found[name] = fut.result(timeout=_TIMEOUT * 3) or []
            except Exception:
                found[name] = []

    # Priority order: a citation resolves first; definitions lead
    # definition asks; forms lead forms asks; case law leads everything
    # else; the routed state's law outranks federal sources when a
    # jurisdiction is in play; ethics surfaces early on ethics asks;
    # the intent-gated Bucket A families follow; the general web tier
    # always trails.
    order: list[str] = []
    if citation:
        order += ["citation"]
    if concept:
        order += ["concept", "wex"]
    if term and not concept:
        order += ["blacks", "wex", "bouvier", "nolo"]
    if forms:
        order += ["forms"]
    statute_like = bool(re.search(
        r"\b(statute|statutes|code|ilcs|penal code|section|§|rule\s+\d+|compiled statutes)\b",
        query.lower()))
    if rules or statute_like:
        # Citation/rule/statute asks: the rule/statute text itself first,
        # case law after — never buried under keyword-matched cases.
        if rules:
            order += ["rules"]
        order += ["state", "uscode", "govinfo"]
    order += ["courtlistener", "courtlistener_web", "casemine",
              "openjurist", "highcourt"]
    if ethics:
        order += ["ethics", "bar_ethics"]
    if rules and "rules" not in order:
        order += ["rules"]
    if "jury" in jobs:
        order += ["jury"]
    order += ["state", "govinfo", "uscode", "ecfr", "fedreg"]
    for name in ("reggov", "legislation", "loc", "edgar", "irs", "ussc",
                 "agencies", "fjc", "uniform", "scotus", "ag_opinions", "scholarship",
                 "legalaid"):
        if name in jobs:
            order.append(name)
    if not term:
        order += ["wex"]
    order += ["web"]

    order = list(dict.fromkeys(order))
    results: list[dict] = []
    seen: set[str] = set()
    for name in order:
        for r in found.get(name, []):
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            results.append(r)
    _stop = {"long","other","side","have","does","what","when","where","which","under","about","there","their","them","then","than","into","over","after","before","the","a","an","of","to","in","for","and","or","is","what","how","does","do","under","with","on","by","at","from","that","this","it","be","are","was","were","can","i","my","me","if","when","where","which","who"}
    _qtokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2 and t not in _stop}
    def _relevant(r):
        hay = " ".join(str(r.get(k, "")) for k in ("title", "snippet", "source", "citation")).lower()
        if any(w in hay for w in ("statute", "court rules", "supreme court rules", "compiled statutes", "penal code", "u.s. code")):
            return True
        if not _qtokens:
            return True
        hits = sum(1 for t in _qtokens if t in hay)
        return hits >= 1
    # v1.4.3 link hygiene: only http(s) URLs, never OpenAlex work
    # pages (500 in-app), and GovInfo only when it is actually a
    # statute/U.S. Code hit or strongly on-topic (frivolous keyword
    # matches dropped).
    def _link_ok(r):
        u = str(r.get("url") or "")
        if not u.startswith(("http://", "https://")):
            return False
        if "openalex.org/W" in u or u.rstrip("/").endswith("openalex.org"):
            return False
        if "govinfo.gov" in u:
            # GovInfo keyword matches are notoriously frivolous (a rule
            # number matching a 1945 U.S. Reports volume). Keep only
            # genuine U.S. Code / statute material on a federal ask.
            hay = " ".join(str(r.get(k, "")) for k in
                           ("title", "snippet", "citation")).lower()
            federal_ask = any(w in query.lower() for w in
                              ("u.s. code", "usc", "federal statute",
                               "public law", "united states code"))
            code_material = any(w in hay for w in
                                ("u.s. code", "united states code",
                                 "statutes at large")) or "/USCODE" in u
            if not (federal_ask and code_material):
                return False
        if any(d in u for d in ("merriam-webster.com", "dictionary.cambridge.org",
                                "dictionary.com", "thefreedictionary.com")):
            # General dictionaries are frivolous on legal queries; Wex
            # and legal dictionaries already cover definitions.
            return False
        return True
    results = [r for r in results if _link_ok(r)]
    filtered = [r for r in results if _relevant(r)]
    # Never return empty when sources found anything: relevance filter
    # ranks, it does not veto a whole result set.
    results = (filtered or results)[:15]

    return {
        "query": query,
        "jurisdiction": jurisdiction,
        "results": results,
        "sources_ok": bool(results),
    }


def research_context(query: str, jurisdiction: str | None = None, max_items: int = 6) -> str:
    """Compact retrieved-context block for injection into AI prompts.

    Returns an empty string when retrieval finds nothing, so prompts fall
    back to model knowledge unchanged.
    """
    try:
        data = research(query, jurisdiction)
    except Exception:
        return ""
    items = data["results"][:max_items]
    if not items:
        return ""
    lines = [
        "RETRIEVED RESEARCH (live sources — prefer these over memory when "
        "they are on point; cite by name/citation only, never quote long "
        "passages):"
    ]
    for r in items:
        cite = f" [{r['citation']}]" if r["citation"] else ""
        lines.append(f"- ({r['source']}) {r['title']}{cite} — {r['url']}")
        if r["snippet"]:
            lines.append(f"  {r['snippet']}")
    return "\n".join(lines)

# ============================================================
# module: analysis.py (flattened)
# ============================================================
"""AI analysis of extracted document text.

Two auth paths, chosen at request time:
  1. ANTHROPIC_API_KEY env var set (e.g. Hugging Face Space): call the
     Anthropic API directly via app.ai.run_prompt. The key is never logged.
  2. Env var absent (local sandbox dev): shell out to the CLI at
     ~/workspace/skills/anthropic/bin/anthropic, which uses surrogate auth
     on this machine — no API key is handled here, ever.
"""

import json
import os
import re
import subprocess


CLI_PATH = "/home/hatch/workspace/skills/anthropic/bin/anthropic"

# Model override: explicit argument wins, then PROSEPRO_MODEL, then the
# CLI's own default. The CLI exposes no max-tokens flag (it hardcodes
# max_tokens=1024), so outputs must stay compact by prompt design.
def _resolve_model(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    return os.environ.get("PROSEPRO_MODEL") or None

ANALYSIS_REQUIRED_KEYS = (
    "document_type",
    "parties",
    "key_claims",
    "deadlines",
    "weaknesses",
    "summary",
)


class AnalysisError(Exception):
    """Raised when the analysis step fails (safe to surface as HTTP 502)."""


def build_prompt(
    document_text: str, research_context: str = "", language: str = "en"
) -> str:
    research_block = f"\n\n{research_context}\n" if research_context else ""
    lang_block = language_instruction(language)
    lang_prefix = f"{lang_block}\n\n" if lang_block else ""
    return (
        f"{lang_prefix}"
        "You are a legal-document analyst assistant. You provide GENERAL "
        "LEGAL INFORMATION ONLY — you are not a lawyer, this is not legal "
        "advice, and no attorney-client relationship is created.\n\n"
        "Analyze the document below and return STRICT JSON with EXACTLY these "
        'keys and no others: "document_type" (string), "parties" (array of '
        'strings), "key_claims" (array of strings), "deadlines" (array of '
        'strings, empty array if none are mentioned), "weaknesses" (array of '
        'strings: missing elements, procedural risks, ambiguities), '
        '"summary" (string, 3-5 sentences). No markdown, no code fences, no '
        "commentary outside the JSON object.\n\n"
        "Rules: never reproduce copyrighted text verbatim; when referring to "
        "published sources, cite them by name and edition only. Keep values "
        "concise.\n\n"
        "DOCUMENT:\n"
        f"{document_text}"
        f"{research_block}"
    )


def _strip_code_fences(raw: str) -> str:
    """Tolerate the model wrapping JSON in ```json ... ``` fences."""
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1) if match else text


def _validate_payload(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise AnalysisError("Analysis service returned a non-JSON-object response.")
    for key in ANALYSIS_REQUIRED_KEYS:
        if key not in payload:
            raise AnalysisError(
                f"Analysis service response was missing the key '{key}'."
            )
    if not isinstance(payload["parties"], list):
        raise AnalysisError("Analysis service returned 'parties' as a non-list.")
    for key in ("key_claims", "deadlines", "weaknesses"):
        if not isinstance(payload[key], list):
            raise AnalysisError(
                f"Analysis service returned '{key}' as a non-list."
            )
    return {key: payload[key] for key in ANALYSIS_REQUIRED_KEYS}


def analyze_document_text(
    document_text: str,
    model: str | None = None,
    research_context: str = "",
    language: str = "en",
) -> dict:
    """Run the analysis and return the validated result dict.

    `model` is optional; falls back to the PROSEPRO_MODEL env var, then the
    default model. Omitting it keeps /analyze behavior identical to before.
    `research_context` (from app.research) is appended to the prompt when
    the research layer retrieved live sources; empty keeps the old prompt.
    `language` is a launch-set code (app.lang); non-English makes every
    JSON string value come back in that language.
    """
    prompt = build_prompt(document_text, research_context, language)
    # Cloud path (e.g. Hugging Face Space): ANTHROPIC_API_KEY is set, so call
    # the Anthropic API directly instead of shelling out to the sandbox-only
    # CLI, which does not exist on the Space.
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            raw = run_prompt(prompt, model)
        except AIServiceError as e:
            raise AnalysisError(str(e))
        try:
            payload = json.loads(_strip_code_fences(raw))
        except json.JSONDecodeError:
            raise AnalysisError(
                "Analysis service returned an unreadable response. Please try again."
            )
        return _validate_payload(payload)

    resolved = _resolve_model(model)
    cmd = [CLI_PATH, "message", prompt]
    if resolved:
        cmd += ["--model", resolved]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError:
        raise AnalysisError("Analysis service is unavailable (helper not found).")
    except subprocess.TimeoutExpired:
        raise AnalysisError("Analysis service timed out. Please try again.")

    if proc.returncode != 0:
        detail = (proc.stdout or proc.stderr or "").strip()
        safe = detail[:300] if detail else "no output"
        raise AnalysisError(
            f"Analysis service returned an error (exit {proc.returncode}): {safe}"
        )

    try:
        payload = json.loads(_strip_code_fences(proc.stdout))
    except json.JSONDecodeError:
        raise AnalysisError(
            "Analysis service returned an unreadable response. Please try again."
        )

    return _validate_payload(payload)

# ============================================================
# module: draft.py (flattened)
# ============================================================
"""Draft generation for the ProSe Pro drafting + adversary loop.

The model is framed strictly as a legal drafting assistant giving GENERAL
INFORMATION ONLY — never a lawyer, never legal advice. Output is strict
JSON with a fixed contract so thin clients can render it.
"""

import re


# Endpoint-facing alias; same shared service exception underneath.
DraftError = AIServiceError

DRAFT_REQUIRED_KEYS = ("title", "sections", "full_text", "needs_user_input")


def build_draft_prompt(
    analysis: dict,
    objective: str,
    jurisdiction_state: str,
    court: str,
    facts: str | None,
    language: str,
    research_context: str = "",
) -> str:
    facts_block = facts.strip() if facts and facts.strip() else "(none provided)"
    research_block = (
        f"\n{research_context}\n"
        "- Authorities listed in the RETRIEVED RESEARCH above MAY be cited "
        "by the name and citation exactly as given there. Do not extend, "
        "re-number, or embellish them.\n"
        if research_context
        else ""
    )

    def _lines(values) -> str:
        if not values:
            return "(none)"
        return "\n".join(f"- {v}" for v in values)

    return (
        "You are a legal drafting assistant. You provide GENERAL LEGAL "
        "INFORMATION ONLY — you are not a lawyer, this is not legal advice, "
        "no attorney-client relationship is created, and the person using "
        "this output should have a licensed attorney review it before doing "
        "anything with it. Do not claim to be a lawyer. Do not file or send "
        "anything anywhere; this is a DRAFT only.\n\n"
        f"Draft the following document. OBJECTIVE: {objective}\n"
        f"Jurisdiction: {jurisdiction_state}. Court: {court}.\n"
        f"Language: write the entire draft in {language_name(language)} "
        f"(language code '{normalize_language(language)}'). Write every "
        "human-readable string in that language — title, headings, bodies, "
        "full_text, and needs_user_input — and keep JSON keys in English. "
        "Party names, captions, case numbers, and citations stay exactly "
        "as given in the inputs.\n\n"
        "ANALYSIS OF THE SOURCE DOCUMENT:\n"
        f"Document type: {analysis.get('document_type', '')}\n"
        f"Parties: {_lines(analysis.get('parties', []))}\n"
        f"Key claims: {_lines(analysis.get('key_claims', []))}\n"
        f"Deadlines: {_lines(analysis.get('deadlines', []))}\n"
        f"Weaknesses: {_lines(analysis.get('weaknesses', []))}\n"
        f"Summary: {analysis.get('summary', '')}\n\n"
        f"USER-SUPPLIED FACTS:\n{facts_block}\n"
        f"{research_block}\n"
        "RULES:\n"
        "- Never reproduce copyrighted text verbatim. When referring to "
        "published legal sources, cite them by name and edition only "
        "(e.g. 'Black's Law Dictionary, 11th ed.') and link-free; never "
        "quote or reprint their content.\n"
        "- Do not invent case citations, docket numbers, statutes with "
        "specific section numbers, or quotations from authorities. If a "
        "point needs authority the user has not supplied, mark it "
        "needs_user_input instead of inventing one.\n"
        "- CARRY KNOWN FACTS VERBATIM: any case or cause number, caption "
        "(the court name and the party names as styled in the source), "
        "court, and party names that appear in the ANALYSIS above or in "
        "the USER-SUPPLIED FACTS must be carried into the draft exactly "
        "as given. Never ask the user for a fact that already appears in "
        "the analysis or the user-supplied facts, and never list such a "
        "fact in needs_user_input.\n"
        "- Open full_text with a caption block: the court, the party "
        "names as styled in the source, and the case/cause number "
        "verbatim when one appears in the inputs. Only if no case/cause "
        "number appears anywhere in the inputs, put a marker like "
        "[USER INPUT NEEDED: case/cause number] in the caption and list "
        "it ONCE in needs_user_input.\n"
        "- ADDRESS THE FIRST FLAGGED WEAKNESS: the draft must deal with "
        "the first item in the analysis Weaknesses list — cure it, "
        "concede and excuse it, or argue around it in the body. If it "
        "cannot be addressed with the facts supplied, add ONE entry to "
        "needs_user_input explaining exactly what is needed and why; "
        "never silently ignore it.\n"
        "- Where a fact needed for the draft is missing, write a visible "
        "marker in the body like [USER INPUT NEEDED: describe the missing "
        "fact] and list each missing fact in needs_user_input.\n"
        "- Keep the draft compact: 4-7 sections, each body 2-5 sentences. "
        "full_text is the whole document as one string with blank lines "
        "between sections.\n\n"
        "Return STRICT JSON with EXACTLY these keys and no others:\n"
        '"title" (string), "sections" (array of objects with "heading" and '
        '"body" strings), "full_text" (string), "needs_user_input" (array '
        'of strings, empty array if nothing is missing). No markdown, no '
        "code fences, no commentary outside the JSON object."
    )


_CASE_NUMBER_RE = re.compile(
    r"\b(?:case|cause)\s*(?:number|no\.?|#)\b", re.IGNORECASE
)
_CAPTION_SUFFIX_RE = re.compile(
    r"\s+(?:for|in)\s+(?:the\s+)?caption$", re.IGNORECASE
)


def _need_key(text: str) -> str:
    """Canonical key for de-duplicating needs_user_input entries (D3).

    Normalizes case, whitespace and trailing punctuation, and collapses
    the case-number synonym family ("case number", "cause number",
    "case no.", "cause no", ...) into one canonical item — so the user
    is never asked twice for the same fact.
    """
    key = re.sub(r"\s+", " ", text.strip().lower()).strip(" .")
    key = _CASE_NUMBER_RE.sub("case/cause number", key)
    key = _CAPTION_SUFFIX_RE.sub("", key)
    return key.strip(" .")


def _dedupe_needs(needs: list[str]) -> list[str]:
    """Drop duplicate needs_user_input entries, keeping first-seen order
    and the first entry's original wording."""
    seen: set[str] = set()
    out: list[str] = []
    for item in needs:
        key = _need_key(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _validate_draft(payload: dict) -> dict:
    sections = payload["sections"]
    if not isinstance(sections, list) or not sections:
        raise AIServiceError("Draft response contained no sections.")
    for i, section in enumerate(sections):
        if not isinstance(section, dict):
            raise AIServiceError(f"Draft section {i} is not an object.")
        for key in ("heading", "body"):
            if key not in section or not isinstance(section[key], str):
                raise AIServiceError(
                    f"Draft section {i} is missing a string '{key}'."
                )
    if not isinstance(payload["full_text"], str) or not payload["full_text"].strip():
        raise AIServiceError("Draft response contained an empty full_text.")
    if not isinstance(payload["title"], str) or not payload["title"].strip():
        raise AIServiceError("Draft response contained an empty title.")
    needs = payload["needs_user_input"]
    if not isinstance(needs, list) or any(not isinstance(x, str) for x in needs):
        raise AIServiceError("Draft 'needs_user_input' must be an array of strings.")
    return {
        "title": payload["title"],
        "sections": [
            {"heading": s["heading"], "body": s["body"]} for s in sections
        ],
        "full_text": payload["full_text"],
        "needs_user_input": _dedupe_needs(needs),
    }


def draft_document(
    analysis: dict,
    objective: str,
    jurisdiction_state: str,
    court: str,
    facts: str | None = None,
    language: str = "en",
    model: str | None = None,
    research_context: str = "",
) -> dict:
    """Generate a draft document; returns the validated draft dict."""
    prompt = build_draft_prompt(
        analysis, objective, jurisdiction_state, court, facts, language,
        research_context,
    )
    raw = run_prompt(prompt, model=resolve_model(model))
    return _validate_draft(parse_json_response(raw, DRAFT_REQUIRED_KEYS, "draft"))

# ============================================================
# module: adversary.py (flattened)
# ============================================================
"""Adversary red-teaming and hardening for the ProSe Pro loop.

Two model calls:
  1. attack_draft() — role-plays the other side (opposing counsel,
     prosecutor, landlord, ...) attacking a draft: weakest arguments,
     missing elements, counter-authority, procedural defects, formatting,
     ambiguity.
  2. harden_draft() — revises the draft against a previous attack and
     produces a per-objection hardening report.

General-information framing is repeated in both prompts; nothing here is
legal advice.
"""

import re


# Endpoint-facing alias; same shared service exception underneath.
AdversaryError = AIServiceError

ATTACK_KEYS = ("objections",)
REVISED_KEYS = ("revised_draft", "hardening_report")

SEVERITIES = {"high", "medium", "low"}
CATEGORIES = {
    "weakest argument",
    "missing element",
    "counter-authority",
    "procedural defect",
    "formatting",
    "ambiguity",
}
STATUSES = {"fixed", "needs_user_input", "not_applicable"}

# The ONLY kinds of change the harden step is allowed to make. There is
# deliberately no "new fact" category: a change is a restructure of existing
# material, a citation/argument-framing change, or a placeholder for a fact
# the user must supply.
CHANGE_TYPES = {"RESTRUCTURE", "CITATION", "PLACEHOLDER"}

DISCLAIMER_LINE = (
    "General legal information only — not legal advice. Consult a licensed attorney."
)

VERIFY_PLACEHOLDER = "[VERIFY: ___]"
REMOVED_CLAIM = (
    "[VERIFY: a statement was removed here because it asserted a fact that "
    "does not appear in your supplied draft. Add it back only if you can "
    "confirm it yourself.]"
)

GENERAL_FRAME = (
    "You are assisting with a legal drafting exercise. Everything you "
    "produce is GENERAL LEGAL INFORMATION ONLY — you are not a lawyer, "
    "this is not legal advice, no attorney-client relationship is created, "
    "and a licensed attorney should review any resulting document before "
    "it is used. This is a DRAFT exercise; nothing is filed or sent."
)


def build_attack_prompt(
    draft_text: str,
    adversary_role: str,
    jurisdiction_state: str,
    court: str,
    language: str = "en",
) -> str:
    lang_block = language_instruction(language)
    lang_prefix = f"{lang_block}\n\n" if lang_block else ""
    return (
        f"{lang_prefix}"
        f"{GENERAL_FRAME}\n\n"
        f"You are now role-playing as the ADVERSE party: {adversary_role}. "
        f"Your job is to attack the draft below as that adversary would in "
        f"{jurisdiction_state}, {court} — find every weakness so the draft "
        "can be strengthened.\n\n"
        "Attack across these categories where applicable: weakest argument, "
        "missing element, counter-authority, procedural defect, formatting, "
        "ambiguity.\n\n"
        "RULES:\n"
        "- Never reproduce copyrighted text verbatim; cite published sources "
        "by name and edition only.\n"
        "- Do not invent case citations, docket numbers, or quotations from "
        "authorities. If you would normally cite authority the user has not "
        "supplied, say so in the objection instead of inventing it.\n"
        "- Be specific: quote the exact draft language you are attacking.\n"
        "- Return 3-8 objections, ordered most damaging first. Keep each "
        "objection and argument to 2-4 sentences.\n\n"
        "DRAFT TO ATTACK:\n"
        f"{draft_text}\n\n"
        "Return STRICT JSON with EXACTLY this shape and no others:\n"
        '{"objections": [{"severity": "high|medium|low", "category": '
        '"weakest argument|missing element|counter-authority|procedural '
        'defect|formatting|ambiguity", "objection": "one-sentence statement", '
        '"argument": "the adversary\'s supporting argument"}]}. No markdown, '
        "no code fences, no commentary outside the JSON object."
    )


def _validate_attack(payload: dict) -> dict:
    objections = payload["objections"]
    if not isinstance(objections, list) or not objections:
        raise AIServiceError("Attack response contained no objections.")
    cleaned = []
    for i, o in enumerate(objections):
        if not isinstance(o, dict):
            raise AIServiceError(f"Attack objection {i} is not an object.")
        severity = o.get("severity")
        category = o.get("category")
        if severity not in SEVERITIES:
            raise AIServiceError(
                f"Attack objection {i} has invalid severity '{severity}'."
            )
        if category not in CATEGORIES:
            raise AIServiceError(
                f"Attack objection {i} has invalid category '{category}'."
            )
        for key in ("objection", "argument"):
            if key not in o or not isinstance(o[key], str) or not o[key].strip():
                raise AIServiceError(
                    f"Attack objection {i} is missing a non-empty '{key}'."
                )
        cleaned.append(
            {
                "severity": severity,
                "category": category,
                "objection": o["objection"],
                "argument": o["argument"],
            }
        )
    return {"objections": cleaned}


def attack_draft(
    draft_text: str,
    adversary_role: str,
    jurisdiction_state: str,
    court: str,
    model: str | None = None,
    language: str = "en",
) -> dict:
    """Run one adversary round; returns the validated attack dict."""
    prompt = build_attack_prompt(
        draft_text, adversary_role, jurisdiction_state, court, language
    )
    raw = run_prompt(prompt, model=resolve_model(model))
    return _validate_attack(parse_json_response(raw, ATTACK_KEYS, "adversary attack"))


def build_harden_prompt(draft_text: str, attack: dict, language: str = "en") -> str:
    lines = []
    for i, o in enumerate(attack.get("objections", []), start=1):
        lines.append(
            f"{i}. [{o.get('severity', '?')}/{o.get('category', '?')}] "
            f"{o.get('objection', '')} — {o.get('argument', '')}"
        )
    objections_block = "\n".join(lines) if lines else "(none)"

    lang_block = language_instruction(language)
    lang_prefix = f"{lang_block}\n\n" if lang_block else ""
    return (
        f"{lang_prefix}"
        f"{GENERAL_FRAME}\n\n"
        "You are now the drafter again. Revise the draft below to address "
        "EACH of the adversary's objections, one by one. Then report exactly "
        "what you changed.\n\n"
        "DRAFT TO REVISE:\n"
        f"{draft_text}\n\n"
        "ADVERSARY OBJECTIONS:\n"
        f"{objections_block}\n\n"
        "HARD RULES — NO NEW FACTS. Breaking any of these is a failure:\n"
        "- You may ONLY do three kinds of change: (a) RESTRUCTURE — "
        "reorder, reword, or reframe material that is already in the draft "
        "or the objections; (b) CITATION — add or correct legal citations "
        "and argument framing; (c) PLACEHOLDER — insert a clearly marked "
        "placeholder like [VERIFY: what the user must confirm] where an "
        "objection needs a fact that is NOT in the draft or objections.\n"
        "- NEVER introduce a factual assertion that does not appear in the "
        "draft or the objections: no new dates or deadlines, no page, "
        "document, video, or other counts, no new events, no completed "
        "actions (nothing 'has been reviewed', 'was served', 'was filed', "
        "'was mailed', or 'was received' unless the draft already says "
        "so), no agreements, and no waivers or concessions of any kind.\n"
        "- NEVER complete a certificate of service: no service method and "
        "no service date unless it appears verbatim in the draft. If it "
        "does not, leave a [VERIFY: ...] placeholder and mark the entry "
        "needs_user_input.\n"
        "- NEVER add a waiver (for example of speedy-trial time) or any "
        "other substantive concession, even if an objection suggests one. "
        "If an objection raises it, use a placeholder and needs_user_input "
        "so the user decides.\n"
        "- If an objection can only be fixed with a fact or authority the "
        "user has not supplied, insert a [VERIFY: ...] placeholder at that "
        'point in the draft, mark the status "needs_user_input", and say '
        "exactly what the user must supply.\n"
        "- Never reproduce copyrighted text verbatim; cite published "
        "sources by name and edition only. Do not invent case citations, "
        "docket numbers, statutes with specific section numbers, or "
        "quotations.\n"
        "- If an objection is genuinely not applicable to the draft, say "
        'so with status "not_applicable" and a one-sentence reason; make '
        "no change for it.\n"
        "- Keep the revised draft compact: same 4-7 section structure, "
        "each body 2-5 sentences. Keep each fix_applied note to 1-2 "
        "sentences.\n\n"
        "Return STRICT JSON with EXACTLY these keys and no others:\n"
        '"revised_draft" (object with "title" string, "sections" array '
        'of {"heading","body"} objects, "full_text" string), '
        '"hardening_report" (array with one entry per objection, each '
        'with "objection_summary" string, "severity" string, '
        '"fix_applied" string, "status" one of '
        '"fixed"|"needs_user_input"|"not_applicable", and "change_type" '
        'one of "RESTRUCTURE"|"CITATION"|"PLACEHOLDER" — PLACEHOLDER '
        "whenever a [VERIFY: ...] placeholder was inserted, CITATION when "
        "the change is a citation or legal-framing change, RESTRUCTURE "
        "otherwise). No markdown, no code fences, no commentary outside "
        "the JSON object."
    )


def _validate_hardened(payload: dict) -> dict:
    revised = payload["revised_draft"]
    if not isinstance(revised, dict):
        raise AIServiceError("Hardening response has no revised_draft object.")
    sections = revised.get("sections")
    if not isinstance(sections, list) or not sections:
        raise AIServiceError("Revised draft contained no sections.")
    for i, s in enumerate(sections):
        if not isinstance(s, dict) or not isinstance(
            s.get("heading"), str
        ) or not isinstance(s.get("body"), str):
            raise AIServiceError(f"Revised draft section {i} is malformed.")
    if not isinstance(revised.get("full_text"), str) or not revised[
        "full_text"
    ].strip():
        raise AIServiceError("Revised draft has an empty full_text.")
    if not isinstance(revised.get("title"), str) or not revised["title"].strip():
        raise AIServiceError("Revised draft has an empty title.")

    report = payload["hardening_report"]
    if not isinstance(report, list):
        raise AIServiceError("Hardening report is not a list.")
    cleaned = []
    for i, r in enumerate(report):
        if not isinstance(r, dict):
            raise AIServiceError(f"Hardening report entry {i} is not an object.")
        if r.get("status") not in STATUSES:
            raise AIServiceError(
                f"Hardening report entry {i} has invalid status '{r.get('status')}'."
            )
        for key in ("objection_summary", "severity", "fix_applied"):
            if key not in r or not isinstance(r[key], str):
                raise AIServiceError(
                    f"Hardening report entry {i} is missing a string '{key}'."
                )
        change_type = r.get("change_type")
        if change_type not in CHANGE_TYPES:
            # Tolerate older-shaped responses: derive the only sensible tag.
            change_type = (
                "PLACEHOLDER"
                if r["status"] == "needs_user_input"
                else "RESTRUCTURE"
            )
        cleaned.append(
            {
                "objection_summary": r["objection_summary"],
                "severity": r["severity"],
                "fix_applied": r["fix_applied"],
                "status": r["status"],
                "change_type": change_type,
            }
        )
    return {
        "revised_draft": {
            "title": revised["title"],
            "sections": [
                {"heading": s["heading"], "body": s["body"]} for s in sections
            ],
            "full_text": revised["full_text"],
        },
        "hardening_report": cleaned,
    }


# ---------------------------------------------------------------------------
# Deterministic no-new-facts guard (hardening only).
#
# The harden prompt forbids new facts, but a prompt is a request, not an
# enforcement. This guard runs on every hardened output and removes any
# concrete specific that does not appear in the inputs:
#   * dates and quantities (pages, days, counts, money, percents) must
#     appear in the original draft OR the adversary objections;
#   * completed-action claims ("has reviewed", "was served"), waiver
#     claims, and certificate-of-service methods must appear in the
#     original draft itself — an objection merely raising a topic (e.g.
#     asking whether the user will waive speedy-trial time) never licenses
#     writing that claim into the document.
# Anything unsupported is replaced with a [VERIFY: ...] placeholder and
# listed in the returned "unverified_additions" so the user can see
# exactly what was stripped and decide for themselves.
# ---------------------------------------------------------------------------

_MONTH_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}
_MONTH_ALT = "|".join(_MONTH_NUM)

_WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}

_UNIT_ALT = (
    r"(?:pages?|videos?|recordings?|documents?|exhibits?|files?|copies|"
    r"days?|weeks?|months?|years?|hours?|minutes?)"
)
_QTY_RE = re.compile(
    r"\b(\d[\d,]*(?:\.\d+)?|" + "|".join(_WORD_NUM) + r")\s*-?\s*("
    + _UNIT_ALT + r")\b",
    re.IGNORECASE,
)
_MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?")
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s?%")

# Verbs that assert a completed real-world action when used in a
# perfect/passive construction ("has reviewed", "was served").
_CLAIM_VERBS = {
    "reviewed", "read", "examined", "inspected", "served", "filed",
    "mailed", "emailed", "delivered", "sent", "received", "provided",
    "submitted", "obtained", "prepared", "signed", "executed",
}
_PASSIVE_CLAIM_VERBS = {
    "served", "mailed", "emailed", "delivered", "filed", "sent",
    "submitted",
}
_ACTIVE_CLAIM_RE = re.compile(
    r"\b(?:has|have|had)\s+(?:not\s+)?([a-z]+)\b", re.IGNORECASE
)
_PASSIVE_CLAIM_RE = re.compile(
    r"\b(?:was|were|been|be)\s+([a-z]+)\b", re.IGNORECASE
)
_WAIVER_RE = re.compile(r"\bwaiv\w*\b", re.IGNORECASE)
_CERT_RE = re.compile(
    r"(certificate of service|hereby certify|i certify)", re.IGNORECASE
)
_CERT_METHODS = (
    "electronic mail", "e-mail", "email", "mailed", "mail", "hand-deliver",
    "hand deliver", "personal delivery", "e-filed", "efiled", "facsimile",
    "overnight courier",
)


def _bracket_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\[[^\]]*\]", text)]


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in spans)


def _iter_dates(text: str):
    """Yield (start, end, md, my, triple) for each date phrase in text.

    md = (month, day); my = (month, year); triple = (month, day, year).
    Unused components are None.
    """
    found = []
    for m in re.finditer(
        rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?",
        text, re.IGNORECASE,
    ):
        mon = _MONTH_NUM[m.group(1).lower()]
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else None
        found.append((m.start(), m.end(), (mon, day), None,
                      (mon, day, year) if year else None))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", text):
        mon, day, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000
        found.append((m.start(), m.end(), (mon, day), None, (mon, day, year)))
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        year, mon, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        found.append((m.start(), m.end(), (mon, day), None, (mon, day, year)))
    spans = [(s, e) for s, e, *_ in found]
    for m in re.finditer(rf"\b({_MONTH_ALT})\s+(\d{{4}})\b", text, re.IGNORECASE):
        if _in_spans(m.start(), spans):
            continue
        mon = _MONTH_NUM[m.group(1).lower()]
        found.append((m.start(), m.end(), None, (mon, int(m.group(2))), None))
    return sorted(found)


def _qty_key(num_raw: str, unit_raw: str) -> tuple:
    unit = unit_raw.lower()
    if unit.endswith("ies"):
        unit = unit[:-3] + "y"
    elif unit.endswith("s"):
        unit = unit[:-1]
    num_raw = num_raw.lower().replace(",", "")
    if num_raw in _WORD_NUM:
        return (_WORD_NUM[num_raw], unit)
    try:
        value = float(num_raw)
    except ValueError:
        return (num_raw, unit)
    return (int(value) if value == int(value) else value, unit)


def _support_sets(support_text: str, draft_text: str) -> dict:
    dates = _iter_dates(support_text)
    return {
        "date_md": {d[2] for d in dates if d[2]},
        "date_my": {d[3] for d in dates if d[3]},
        "date_triple": {d[4] for d in dates if d[4]},
        "qty": {
            _qty_key(m.group(1), m.group(2))
            for m in _QTY_RE.finditer(support_text)
        },
        "money": {
            m.group(0).replace(" ", "").replace(",", "")
            for m in _MONEY_RE.finditer(support_text)
        },
        "pct": {
            m.group(0).replace(" ", "")
            for m in _PCT_RE.finditer(support_text)
        },
        "draft_claim_verbs": {
            m.group(1).lower()
            for m in _ACTIVE_CLAIM_RE.finditer(draft_text)
            if m.group(1).lower() in _CLAIM_VERBS
        } | {
            m.group(1).lower()
            for m in _PASSIVE_CLAIM_RE.finditer(draft_text)
            if m.group(1).lower() in _PASSIVE_CLAIM_VERBS
        },
        "draft_has_waiver": bool(_WAIVER_RE.search(draft_text)),
        "draft_lower": draft_text.lower(),
    }


def _guard_phrases(text: str, sup: dict, flags: list[str]) -> str:
    """Replace unsupported dates/quantities/money/percents with placeholders."""
    spans = _bracket_spans(text)
    edits = []  # (start, end, kind, original)

    for start, end, md, my, triple in _iter_dates(text):
        if _in_spans(start, spans):
            continue
        if triple is not None:
            ok = triple in sup["date_triple"]
        elif md is not None:
            ok = md in sup["date_md"]
        else:
            ok = my in sup["date_my"]
        if not ok:
            edits.append((start, end, "date", text[start:end]))

    for m in _QTY_RE.finditer(text):
        if _in_spans(m.start(), spans):
            continue
        if _qty_key(m.group(1), m.group(2)) not in sup["qty"]:
            edits.append((m.start(), m.end(), "quantity", m.group(0)))

    for m in _MONEY_RE.finditer(text):
        if _in_spans(m.start(), spans):
            continue
        if m.group(0).replace(" ", "").replace(",", "") not in sup["money"]:
            edits.append((m.start(), m.end(), "amount", m.group(0)))

    for m in _PCT_RE.finditer(text):
        if _in_spans(m.start(), spans):
            continue
        if m.group(0).replace(" ", "") not in sup["pct"]:
            edits.append((m.start(), m.end(), "percentage", m.group(0)))

    edits.sort()
    out, last = [], 0
    for start, end, kind, original in edits:
        if start < last:
            continue
        out.append(text[last:start])
        out.append(VERIFY_PLACEHOLDER)
        flags.append(f"Unsupported {kind} removed: '{original}'")
        last = end
    out.append(text[last:])
    return "".join(out)


def _sentence_is_unsupported(sentence: str, sup: dict) -> bool:
    """True when a sentence asserts a completion/waiver/service claim that
    the original draft does not contain."""
    bare = re.sub(r"\[[^\]]*\]", " ", sentence)
    if _WAIVER_RE.search(bare) and not sup["draft_has_waiver"]:
        return True
    for m in _ACTIVE_CLAIM_RE.finditer(bare):
        verb = m.group(1).lower()
        if verb in _CLAIM_VERBS and verb not in sup["draft_claim_verbs"]:
            return True
    for m in _PASSIVE_CLAIM_RE.finditer(bare):
        verb = m.group(1).lower()
        if verb in _PASSIVE_CLAIM_VERBS and verb not in sup["draft_claim_verbs"]:
            return True
    if _CERT_RE.search(bare):
        low = bare.lower()
        for method in _CERT_METHODS:
            if method in low and method not in sup["draft_lower"]:
                return True
    return False


def _guard_sentences(text: str, sup: dict, flags: list[str]) -> str:
    lines = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        kept = []
        for part in parts:
            if part.strip() and _sentence_is_unsupported(part, sup):
                flags.append(
                    "Unsupported claim removed: '"
                    + (part.strip()[:140] + ("..." if len(part.strip()) > 140 else ""))
                    + "'"
                )
                kept.append(REMOVED_CLAIM)
            else:
                kept.append(part)
        lines.append(" ".join(kept))
    return "\n".join(lines)


def guard_unverified_specifics(
    revised_draft: dict,
    hardening_report: list,
    draft_text: str,
    attack: dict,
    disclaimer_line: str = DISCLAIMER_LINE,
) -> tuple[dict, list, list[str]]:
    """Strip every concrete specific in the hardened output that the inputs
    do not support. Returns (revised_draft, hardening_report, flags)."""
    objections_text = "\n".join(
        f"{o.get('objection', '')} {o.get('argument', '')}"
        for o in attack.get("objections", [])
        if isinstance(o, dict)
    )
    sup = _support_sets(draft_text + "\n" + objections_text, draft_text)
    flags: list[str] = []

    def clean(text: str) -> str:
        return _guard_sentences(_guard_phrases(text, sup, flags), sup, flags)

    revised = {
        "title": revised_draft.get("title", ""),
        "sections": [
            {"heading": s.get("heading", ""), "body": clean(s.get("body", ""))}
            for s in revised_draft.get("sections", [])
        ],
        "full_text": clean(revised_draft.get("full_text", "")),
    }
    if disclaimer_line not in revised["full_text"]:
        revised["full_text"] = (
            revised["full_text"].rstrip() + "\n\n" + disclaimer_line
        )

    report = []
    for entry in hardening_report:
        entry = dict(entry)
        if entry.get("fix_applied"):
            entry["fix_applied"] = clean(entry["fix_applied"])
        report.append(entry)

    # De-duplicate flags, preserving order.
    seen, unique = set(), []
    for flag in flags:
        if flag not in seen:
            seen.add(flag)
            unique.append(flag)
    return revised, report, unique


def harden_draft(
    draft_text: str,
    attack: dict,
    model: str | None = None,
    language: str = "en",
) -> dict:
    """Revise a draft against an attack; returns revised_draft +
    hardening_report + unverified_additions (specifics the guard stripped
    because the inputs did not support them)."""
    language = normalize_language(language)
    prompt = build_harden_prompt(draft_text, attack, language)
    raw = run_prompt(prompt, model=resolve_model(model))
    result = _validate_hardened(parse_json_response(raw, REVISED_KEYS, "hardening"))
    revised, report, flags = guard_unverified_specifics(
        result["revised_draft"],
        result["hardening_report"],
        draft_text,
        attack,
        disclaimer_line=disclaimer_for(language),
    )
    return {
        "revised_draft": revised,
        "hardening_report": report,
        "unverified_additions": flags,
    }

# ============================================================
# module: platform.py (flattened)
# ============================================================
"""ProSe Pro platform layer: accounts, secure vault, billing, metering,
firm/org model, email-monitoring scaffolding, and case-law monitoring
(standing watches over the research sources, sibling to the email
watches, feeding the same notifications outbox).

Everything in this module is ADDITIVE. The anonymous endpoints in
main.py (/analyze, /draft, /adversary/*, /research) keep working exactly
as before; the platform features only activate when PLATFORM_ENABLED is
set in the environment, and every route here returns 503 while it is
off, so a server without the flag behaves byte-for-byte like the old
one (the shipped Android client treats any non-2xx billing answer as
"no server answer" and keeps its on-device behavior).

Storage: SQLite via the stdlib, schema written in portable SQL. The DB
file lives under <server>/data/platform/ by default; DATABASE_URL can
point at another sqlite:// location today, and the same schema is the
one a managed Postgres (via DATABASE_URL) will carry once a driver is
bundled — a postgres:// URL without a driver degrades the platform to
"not configured" instead of crashing the server. NOTE: Render's free
tier filesystem is ephemeral, so on Render the SQLite file is a
development stand-in; production needs DATABASE_URL on a managed
database (or a paid persistent disk).

Vault encryption: document bytes are encrypted at rest with Fernet
(AES-128-CBC + HMAC) from the `cryptography` package. The master key
comes from VAULT_ENCRYPTION_KEY (a Fernet key, or any passphrase, which
is SHA-256'd into key material); each account gets its own derived key
(HMAC-SHA256 of the master key over the account id), so one account's
ciphertext is useless under another account's key. If no key is
configured the vault REFUSES to store — it never falls back to
plaintext.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response

platform_router = APIRouter()

PLATFORM_DATA_DIR = Path(__file__).resolve().parent / "data" / "platform"  # flat layout: app.py is at repo root

_PBKDF2_ITERATIONS = 600_000
_TOKEN_TTL_DAYS = 30
_VAULT_MAX_BYTES = 25 * 1024 * 1024  # 25 MB per vault item

_SUBSCRIPTION_PRODUCTS = {"prosepro_pro_monthly", "prosepro_pro_yearly"}
_CREDIT_PRODUCTS = {"prosepro_credits_10": 10}
_PRO_TIERS = {"professional", "firm", "enterprise"}
_SEAT_ROLES = {"admin", "attorney", "staff"}


class PlatformNotConfigured(Exception):
    """Raised when a platform dependency (DB driver, vault key, provider
    credentials) is missing. Route handlers turn it into a clean 503."""


def _pf_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pf_env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def platform_enabled() -> bool:
    return _pf_env_flag("PLATFORM_ENABLED")


def _pf_require_platform() -> None:
    if not platform_enabled():
        raise HTTPException(
            status_code=503,
            detail="Platform features are not enabled on this server "
            "(set PLATFORM_ENABLED=1).",
        )


# --------------------------------------------------------------------------
# Storage layer (SQLite now; schema is the DATABASE_URL/Postgres schema)
# --------------------------------------------------------------------------

_PF_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    display_name TEXT,
    created_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vault_items (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    content_type TEXT,
    size_bytes INTEGER NOT NULL,
    ciphertext BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vault_account ON vault_items(account_id);
CREATE TABLE IF NOT EXISTS entitlements (
    account_id TEXT PRIMARY KEY,
    pro_active INTEGER NOT NULL DEFAULT 0,
    pro_source TEXT,
    pro_expires_at TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS credit_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    delta INTEGER NOT NULL,
    reason TEXT NOT NULL,
    ref TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_account ON credit_ledger(account_id);
CREATE TABLE IF NOT EXISTS purchases (
    purchase_token TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    state TEXT NOT NULL,
    raw TEXT,
    verified_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT,
    endpoint TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_account_ts ON usage_events(account_id, created_at);
CREATE TABLE IF NOT EXISTS orgs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'firm',
    billing_email TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS org_members (
    org_id TEXT NOT NULL REFERENCES orgs(id),
    account_id TEXT NOT NULL REFERENCES accounts(id),
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (org_id, account_id)
);
CREATE TABLE IF NOT EXISTS external_access (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    external_account_id TEXT NOT NULL REFERENCES accounts(id),
    scope TEXT,
    granted_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_ext_account ON external_access(external_account_id);
CREATE TABLE IF NOT EXISTS email_consents (
    account_id TEXT PRIMARY KEY,
    granted INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consent_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    granted INTEGER NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS email_connections (
    account_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL DEFAULT 'gmail',
    email_address TEXT,
    refresh_token_enc BLOB,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS email_watches (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    label TEXT NOT NULL,
    case_number TEXT,
    sender_patterns TEXT NOT NULL DEFAULT '[]',
    subject_tokens TEXT NOT NULL DEFAULT '[]',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_polled_at TEXT
);
CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    watch_id TEXT,
    provider_msg_id TEXT,
    sender TEXT,
    subject TEXT,
    received_at TEXT,
    matched_on TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'email',
    citation TEXT,
    court TEXT,
    url TEXT,
    UNIQUE (account_id, provider_msg_id)
);
CREATE TABLE IF NOT EXISTS case_watches (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id),
    query TEXT NOT NULL,
    jurisdiction TEXT,
    sources TEXT NOT NULL DEFAULT '["courtlistener"]',
    cursors TEXT NOT NULL DEFAULT '{}',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_polled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_casewatch_account ON case_watches(account_id);
"""

_pf_initialized_paths: set[str] = set()


def _pf_db_path() -> Path:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        return PLATFORM_DATA_DIR / "platform.db"
    if url.startswith("sqlite:///"):
        return Path(url[len("sqlite:///"):])
    if url.startswith("sqlite://"):
        return Path(url[len("sqlite://"):])
    if url.startswith(("postgres://", "postgresql://")):
        raise PlatformNotConfigured(
            "DATABASE_URL points at Postgres, but no Postgres driver is "
            "bundled in this build yet; the platform layer is disabled "
            "until one is added."
        )
    return Path(url)


def _pf_db() -> sqlite3.Connection:
    path = _pf_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    key = str(path)
    if key not in _pf_initialized_paths:
        conn.executescript(_PF_SCHEMA)
        # Additive migrations for databases created before a column
        # existed (CREATE TABLE IF NOT EXISTS never alters a table).
        notif_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(notifications)")
        }
        for col, decl in (
            ("kind", "TEXT NOT NULL DEFAULT 'email'"),
            ("citation", "TEXT"),
            ("court", "TEXT"),
            ("url", "TEXT"),
        ):
            if col not in notif_cols:
                conn.execute(
                    f"ALTER TABLE notifications ADD COLUMN {col} {decl}"
                )
        conn.commit()
        _pf_initialized_paths.add(key)
    return conn


def _pf_db_or_503() -> sqlite3.Connection:
    try:
        return _pf_db()
    except PlatformNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e))


# --------------------------------------------------------------------------
# Passwords + bearer tokens
# --------------------------------------------------------------------------

def _pf_b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _pf_hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${_pf_b64(salt)}${_pf_b64(dk)}"


def _pf_check_password(password: str, stored: str) -> bool:
    try:
        scheme, iters, salt_b64, dk_b64 = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(dk_b64.encode("ascii"))
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iters)
        )
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def _pf_token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _pf_issue_token(conn: sqlite3.Connection, account_id: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=_TOKEN_TTL_DAYS)
    conn.execute(
        "INSERT INTO auth_tokens (token_hash, account_id, created_at, expires_at)"
        " VALUES (?, ?, ?, ?)",
        (_pf_token_hash(token), account_id, _pf_now(), expires.isoformat()),
    )
    conn.commit()
    return token


def _pf_account_for_token(conn: sqlite3.Connection, token: str) -> dict | None:
    row = conn.execute(
        "SELECT a.* FROM auth_tokens t JOIN accounts a ON a.id = t.account_id"
        " WHERE t.token_hash = ? AND t.expires_at > ? AND a.is_active = 1",
        (_pf_token_hash(token), _pf_now()),
    ).fetchone()
    return dict(row) if row else None


def _pf_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def current_account(authorization: str | None = Header(default=None)) -> dict:
    """FastAPI dependency: resolve the Bearer token to an account row."""
    _pf_require_platform()
    token = _pf_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=401, detail="Missing bearer token; log in first."
        )
    conn = _pf_db_or_503()
    try:
        account = _pf_account_for_token(conn, token)
    finally:
        conn.close()
    if not account:
        raise HTTPException(
            status_code=401, detail="Invalid or expired session token."
        )
    return account


async def _pf_json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON."
        )
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object."
        )
    return body


def _pf_require_str(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(
            status_code=400,
            detail=f"'{key}' is required and must be a non-empty string.",
        )
    return value.strip()


# --------------------------------------------------------------------------
# Accounts: register / login / logout / me
# --------------------------------------------------------------------------

def _pf_public_account(account: dict) -> dict:
    return {
        "accountId": account["id"],
        "email": account["email"],
        "displayName": account.get("display_name"),
        "createdAt": account["created_at"],
    }


@platform_router.post("/auth/register", status_code=201)
async def auth_register(request: Request) -> dict:
    _pf_require_platform()
    body = await _pf_json_body(request)
    email = _pf_require_str(body, "email").lower()
    password = _pf_require_str(body, "password")
    display_name = body.get("display_name")
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise HTTPException(status_code=400, detail="'email' is not a valid email address.")
    if len(password) < 8:
        raise HTTPException(
            status_code=400, detail="'password' must be at least 8 characters."
        )
    conn = _pf_db_or_503()
    try:
        existing = conn.execute(
            "SELECT id FROM accounts WHERE email = ?", (email,)
        ).fetchone()
        if existing:
            raise HTTPException(
                status_code=409, detail="An account with that email already exists."
            )
        account = {
            "id": str(uuid.uuid4()),
            "email": email,
            "display_name": display_name if isinstance(display_name, str) else None,
            "created_at": _pf_now(),
        }
        conn.execute(
            "INSERT INTO accounts (id, email, password_hash, display_name, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                account["id"],
                email,
                _pf_hash_password(password),
                account["display_name"],
                account["created_at"],
            ),
        )
        conn.commit()
        token = _pf_issue_token(conn, account["id"])
    finally:
        conn.close()
    return {**_pf_public_account(account), "token": token}


@platform_router.post("/auth/login")
async def auth_login(request: Request) -> dict:
    _pf_require_platform()
    body = await _pf_json_body(request)
    email = _pf_require_str(body, "email").lower()
    password = _pf_require_str(body, "password")
    conn = _pf_db_or_503()
    try:
        row = conn.execute(
            "SELECT * FROM accounts WHERE email = ? AND is_active = 1", (email,)
        ).fetchone()
        if not row or not _pf_check_password(password, row["password_hash"]):
            raise HTTPException(
                status_code=401, detail="Email or password is incorrect."
            )
        account = dict(row)
        token = _pf_issue_token(conn, account["id"])
    finally:
        conn.close()
    return {**_pf_public_account(account), "token": token}


@platform_router.post("/auth/logout")
def auth_logout(authorization: str | None = Header(default=None)) -> dict:
    _pf_require_platform()
    token = _pf_bearer_token(authorization)
    if token:
        conn = _pf_db_or_503()
        try:
            conn.execute(
                "DELETE FROM auth_tokens WHERE token_hash = ?",
                (_pf_token_hash(token),),
            )
            conn.commit()
        finally:
            conn.close()
    return {"ok": True}


@platform_router.get("/auth/me")
def auth_me(account: dict = Depends(current_account)) -> dict:
    return _pf_public_account(account)


# --------------------------------------------------------------------------
# Secure vault: per-account encrypted document storage
# --------------------------------------------------------------------------

def _pf_master_key() -> bytes | None:
    """32 bytes of key material from VAULT_ENCRYPTION_KEY, or None.

    Accepts a ready Fernet key (base64 of 32 bytes) or any passphrase
    (SHA-256'd into 32 bytes). None means the vault is closed."""
    raw = os.environ.get("VAULT_ENCRYPTION_KEY", "").strip()
    if not raw:
        return None
    try:
        decoded = base64.urlsafe_b64decode(raw.encode("ascii"))
        if len(decoded) == 32:
            return decoded
    except Exception:
        pass
    return hashlib.sha256(raw.encode("utf-8")).digest()


def _pf_account_fernet(account_id: str):
    """A Fernet instance keyed for ONE account, or None when the vault
    is unconfigured (no env key, or the cryptography package missing)."""
    master = _pf_master_key()
    if master is None:
        return None
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        return None
    subkey = hmac.new(
        master, ("vault:" + account_id).encode("utf-8"), hashlib.sha256
    ).digest()
    return Fernet(base64.urlsafe_b64encode(subkey))


def _pf_require_fernet(account_id: str):
    fernet = _pf_account_fernet(account_id)
    if fernet is None:
        raise HTTPException(
            status_code=503,
            detail="The secure vault is not configured on this server "
            "(VAULT_ENCRYPTION_KEY is not set); refusing to store "
            "documents unencrypted.",
        )
    return fernet


def _pf_vault_store(
    conn: sqlite3.Connection,
    account_id: str,
    kind: str,
    filename: str,
    content_type: str | None,
    raw: bytes,
) -> dict:
    if len(raw) > _VAULT_MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Document exceeds the {_VAULT_MAX_BYTES // (1024 * 1024)} MB vault limit.",
        )
    fernet = _pf_require_fernet(account_id)
    item = {
        "id": str(uuid.uuid4()),
        "account_id": account_id,
        "kind": kind,
        "filename": filename,
        "content_type": content_type,
        "size_bytes": len(raw),
        "created_at": _pf_now(),
    }
    conn.execute(
        "INSERT INTO vault_items (id, account_id, kind, filename, content_type,"
        " size_bytes, ciphertext, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            item["id"],
            account_id,
            kind,
            filename,
            content_type,
            item["size_bytes"],
            fernet.encrypt(raw),
            item["created_at"],
        ),
    )
    conn.commit()
    return _pf_vault_public(item)


def _pf_vault_public(item: dict) -> dict:
    return {
        "id": item["id"],
        "kind": item["kind"],
        "filename": item["filename"],
        "contentType": item.get("content_type"),
        "sizeBytes": item["size_bytes"],
        "createdAt": item["created_at"],
    }


@platform_router.post("/vault/upload", status_code=201)
async def vault_upload(
    file: UploadFile = File(...),
    kind: str = Form("upload"),
    account: dict = Depends(current_account),
) -> dict:
    """Store an uploaded document in the caller's encrypted vault."""
    raw = await file.read()
    conn = _pf_db_or_503()
    try:
        return _pf_vault_store(
            conn,
            account["id"],
            kind if kind in {"upload", "generated"} else "upload",
            (file.filename or "document").strip() or "document",
            file.content_type,
            raw,
        )
    finally:
        conn.close()


@platform_router.post("/vault/save", status_code=201)
async def vault_save(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    """Store generated work (draft text, reports) in the caller's vault.

    Body: {filename, content_text, kind?} — kind defaults to "generated".
    """
    body = await _pf_json_body(request)
    filename = _pf_require_str(body, "filename")
    content_text = body.get("content_text")
    if not isinstance(content_text, str) or not content_text:
        raise HTTPException(
            status_code=400, detail="'content_text' must be a non-empty string."
        )
    kind = body.get("kind")
    conn = _pf_db_or_503()
    try:
        return _pf_vault_store(
            conn,
            account["id"],
            kind if kind in {"upload", "generated"} else "generated",
            filename,
            "text/plain; charset=utf-8",
            content_text.encode("utf-8"),
        )
    finally:
        conn.close()


@platform_router.get("/vault/items")
def vault_list(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        rows = conn.execute(
            "SELECT id, kind, filename, content_type, size_bytes, created_at"
            " FROM vault_items WHERE account_id = ? ORDER BY created_at DESC",
            (account["id"],),
        ).fetchall()
    finally:
        conn.close()
    return {"items": [_pf_vault_public(dict(r)) for r in rows]}


def _pf_vault_owned_row(conn: sqlite3.Connection, account_id: str, item_id: str):
    """Fetch a vault row ONLY if it belongs to this account. Another
    account's item is indistinguishable from a missing one (404)."""
    return conn.execute(
        "SELECT * FROM vault_items WHERE id = ? AND account_id = ?",
        (item_id, account_id),
    ).fetchone()


@platform_router.get("/vault/items/{item_id}")
def vault_download(item_id: str, account: dict = Depends(current_account)):
    conn = _pf_db_or_503()
    try:
        row = _pf_vault_owned_row(conn, account["id"], item_id)
        if not row:
            raise HTTPException(status_code=404, detail="Vault item not found.")
        fernet = _pf_require_fernet(account["id"])
        try:
            raw = fernet.decrypt(bytes(row["ciphertext"]))
        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Vault item could not be decrypted with this account's key.",
            )
    finally:
        conn.close()
    return Response(
        content=raw,
        media_type=row["content_type"] or "application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{row["filename"]}"'
        },
    )


@platform_router.delete("/vault/items/{item_id}")
def vault_delete(item_id: str, account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        row = _pf_vault_owned_row(conn, account["id"], item_id)
        if not row:
            raise HTTPException(status_code=404, detail="Vault item not found.")
        conn.execute(
            "DELETE FROM vault_items WHERE id = ? AND account_id = ?",
            (item_id, account["id"]),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "deleted": item_id}


# --------------------------------------------------------------------------
# Billing: Play verification + entitlement (Android client contract)
#
# Client contract (BillingServerSync.kt, flag-gated on the device):
#   POST /billing/verify     {accountId, productId, purchaseToken}
#   GET  /billing/entitlement?accountId=…
#   -> {proActive: bool, creditBalance: int, ...additive fields}
# The client treats ANY non-2xx as "no server answer" and keeps its
# on-device entitlement, so every failure path here fails safe.
# --------------------------------------------------------------------------

class PlayPurchaseVerifier:
    """Verifies purchase tokens against the Google Play Developer API.

    Credentials plug in via env vars, none of which exist yet:
      PLAY_PACKAGE_NAME            (default com.prosepro.app)
      PLAY_SERVICE_ACCOUNT_JSON    (the service-account key JSON, inline)
    With no service account configured, verify() raises
    PlatformNotConfigured and the endpoint answers 503 — the client's
    defined "no server answer" path.
    """

    def __init__(self) -> None:
        self.package_name = os.environ.get(
            "PLAY_PACKAGE_NAME", "com.prosepro.app"
        ).strip()
        self._sa_raw = os.environ.get("PLAY_SERVICE_ACCOUNT_JSON", "").strip()

    def configured(self) -> bool:
        return bool(self._sa_raw)

    def _access_token(self) -> str:
        """OAuth2 service-account JWT exchange (stdlib + cryptography)."""
        try:
            sa = json.loads(self._sa_raw)
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding
        except Exception as e:
            raise PlatformNotConfigured(
                f"PLAY_SERVICE_ACCOUNT_JSON is not usable: {e}"
            )
        now = int(datetime.now(timezone.utc).timestamp())
        header = {"alg": "RS256", "typ": "JWT"}
        claims = {
            "iss": sa["client_email"],
            "scope": "https://www.googleapis.com/auth/androidpublisher",
            "aud": "https://oauth2.googleapis.com/token",
            "iat": now,
            "exp": now + 3600,
        }
        def b64u(b: bytes) -> str:
            return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
        signing_input = (
            b64u(json.dumps(header).encode()) + "." + b64u(json.dumps(claims).encode())
        ).encode("ascii")
        key = serialization.load_pem_private_key(
            sa["private_key"].encode("utf-8"), password=None
        )
        signature = key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
        jwt_token = signing_input.decode("ascii") + "." + b64u(signature)
        form = urllib.parse.urlencode(
            {
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": jwt_token,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://oauth2.googleapis.com/token", data=form, method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))["access_token"]

    def verify(self, product_id: str, purchase_token: str) -> dict:
        """Return {state, expiryTimeMillis?} for a token, Play-shaped."""
        if not self.configured():
            raise PlatformNotConfigured(
                "Play purchase verification is not configured on this "
                "server (PLAY_SERVICE_ACCOUNT_JSON is not set)."
            )
        token = self._access_token()
        base = (
            "https://androidpublisher.googleapis.com/androidpublisher/v3/"
            f"applications/{self.package_name}/purchases"
        )
        if product_id in _SUBSCRIPTION_PRODUCTS:
            url = f"{base}/subscriptionsv2/tokens/{purchase_token}"
        else:
            url = f"{base}/products/{product_id}/tokens/{purchase_token}"
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {token}"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise PlatformNotConfigured(
                f"Play verification request failed with HTTP {e.code}."
            )


def _pf_credit_balance(conn: sqlite3.Connection, account_id: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(SUM(delta), 0) AS bal FROM credit_ledger WHERE account_id = ?",
        (account_id,),
    ).fetchone()
    return int(row["bal"])


def _pf_external_access_active(conn: sqlite3.Connection, account_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM external_access WHERE external_account_id = ?"
        " AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)"
        " LIMIT 1",
        (account_id, _pf_now()),
    ).fetchone()
    return row is not None


def _pf_entitlement_payload(conn: sqlite3.Connection, account_id: str) -> dict:
    """The client contract shape, plus additive fields the client
    ignores today (externalAccess, proSource, proExpiresAt)."""
    row = conn.execute(
        "SELECT * FROM entitlements WHERE account_id = ?", (account_id,)
    ).fetchone()
    pro_active = bool(row and row["pro_active"])
    pro_source = row["pro_source"] if row else None
    pro_expires = row["pro_expires_at"] if row else None
    if not pro_active:
        # A seat in an active Pro-tier org also carries Pro.
        org_row = conn.execute(
            "SELECT o.tier FROM org_members m JOIN orgs o ON o.id = m.org_id"
            " WHERE m.account_id = ? AND o.status = 'active' LIMIT 1",
            (account_id,),
        ).fetchone()
        if org_row and org_row["tier"] in _PRO_TIERS:
            pro_active = True
            pro_source = "org"
    return {
        "accountId": account_id,
        "proActive": pro_active,
        "creditBalance": _pf_credit_balance(conn, account_id),
        "externalAccess": _pf_external_access_active(conn, account_id),
        "proSource": pro_source,
        "proExpiresAt": pro_expires,
    }


def _pf_apply_verified_purchase(
    conn: sqlite3.Connection,
    account_id: str,
    product_id: str,
    purchase_token: str,
    play_state: dict,
) -> None:
    """Record a Play-verified purchase idempotently (by purchase token)
    and apply its entitlement effect."""
    existing = conn.execute(
        "SELECT purchase_token FROM purchases WHERE purchase_token = ?",
        (purchase_token,),
    ).fetchone()
    if existing:
        return  # already applied; verify is safe to retry
    state = (
        play_state.get("subscriptionState")
        or play_state.get("purchaseState")
        or "verified"
    )
    conn.execute(
        "INSERT INTO purchases (purchase_token, account_id, product_id, state, raw,"
        " verified_at) VALUES (?, ?, ?, ?, ?, ?)",
        (
            purchase_token,
            account_id,
            product_id,
            str(state),
            json.dumps(play_state)[:8000],
            _pf_now(),
        ),
    )
    if product_id in _SUBSCRIPTION_PRODUCTS:
        expiry = None
        line_items = play_state.get("lineItems") or []
        if line_items:
            expiry = line_items[-1].get("expiryTime")
        conn.execute(
            "INSERT INTO entitlements (account_id, pro_active, pro_source,"
            " pro_expires_at, updated_at) VALUES (?, 1, 'play', ?, ?)"
            " ON CONFLICT(account_id) DO UPDATE SET pro_active = 1,"
            " pro_source = 'play', pro_expires_at = excluded.pro_expires_at,"
            " updated_at = excluded.updated_at",
            (account_id, expiry, _pf_now()),
        )
    elif product_id in _CREDIT_PRODUCTS:
        conn.execute(
            "INSERT INTO credit_ledger (account_id, delta, reason, ref, created_at)"
            " VALUES (?, ?, 'play_purchase', ?, ?)",
            (
                account_id,
                _CREDIT_PRODUCTS[product_id],
                purchase_token,
                _pf_now(),
            ),
        )
    conn.commit()


@platform_router.post("/billing/verify")
async def billing_verify(request: Request) -> dict:
    """Verify a Play purchase token and return the account entitlement.

    Fail-safe: with no Play service account configured this answers 503,
    which the Android client is built to treat as "no server answer".
    """
    _pf_require_platform()
    body = await _pf_json_body(request)
    account_id = _pf_require_str(body, "accountId")
    product_id = _pf_require_str(body, "productId")
    purchase_token = _pf_require_str(body, "purchaseToken")
    verifier = PlayPurchaseVerifier()
    try:
        play_state = verifier.verify(product_id, purchase_token)
    except PlatformNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e))
    conn = _pf_db_or_503()
    try:
        _pf_apply_verified_purchase(
            conn, account_id, product_id, purchase_token, play_state
        )
        return _pf_entitlement_payload(conn, account_id)
    finally:
        conn.close()


@platform_router.get("/billing/entitlement")
def billing_entitlement(accountId: str) -> dict:
    """Current entitlement for an account id, in the client contract
    shape. Unknown accounts answer all-false/zero — always a 200 while
    the platform is enabled."""
    _pf_require_platform()
    conn = _pf_db_or_503()
    try:
        return _pf_entitlement_payload(conn, accountId)
    finally:
        conn.close()


@platform_router.post("/billing/rtdn")
async def billing_rtdn(request: Request) -> dict:
    """Real-time Developer Notifications receiver (plan S2, phase 2).

    Accepts and acknowledges Pub/Sub pushes so the endpoint can be
    wired in Play Console ahead of full processing; entitlement
    reconciliation from notifications lands with the Play service
    account. Returns 200 so Pub/Sub does not retry-storm."""
    _pf_require_platform()
    await request.body()
    return {"received": True, "processed": False}


# --------------------------------------------------------------------------
# Metering: authoritative per-account usage counts
# --------------------------------------------------------------------------

def record_usage_safely(authorization: str | None, endpoint: str) -> None:
    """Record one usage event for an anonymous endpoint call.

    Called from main.py's existing endpoints. NEVER raises and never
    changes a response: metering is invisible while PLATFORM_ENABLED is
    off, and best-effort while it is on. Attribution is by bearer token
    when the caller happens to send one; otherwise the event is logged
    unattributed (account_id NULL), per plan S4."""
    try:
        if not platform_enabled():
            return
        account_id = None
        token = _pf_bearer_token(authorization)
        if token:
            conn = _pf_db()
            try:
                account = _pf_account_for_token(conn, token)
                if account:
                    account_id = account["id"]
            finally:
                conn.close()
        conn = _pf_db()
        try:
            conn.execute(
                "INSERT INTO usage_events (account_id, endpoint, created_at)"
                " VALUES (?, ?, ?)",
                (account_id, endpoint, _pf_now()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


@platform_router.get("/usage/research")
def usage_research(
    month: str | None = None, account: dict = Depends(current_account)
) -> dict:
    """The account's authoritative research-call count for a month
    (default: current UTC month) — the data-volume dimension firm
    pricing bills on."""
    if month is None:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
    if len(month) != 7 or month[4] != "-":
        raise HTTPException(
            status_code=400, detail="'month' must be formatted YYYY-MM."
        )
    conn = _pf_db_or_503()
    try:
        research_count = conn.execute(
            "SELECT COUNT(*) AS n FROM usage_events WHERE account_id = ?"
            " AND endpoint = '/research' AND substr(created_at, 1, 7) = ?",
            (account["id"], month),
        ).fetchone()["n"]
        total_count = conn.execute(
            "SELECT COUNT(*) AS n FROM usage_events WHERE account_id = ?"
            " AND substr(created_at, 1, 7) = ?",
            (account["id"], month),
        ).fetchone()["n"]
    finally:
        conn.close()
    return {
        "accountId": account["id"],
        "month": month,
        "researchCalls": int(research_count),
        "totalCalls": int(total_count),
    }


# --------------------------------------------------------------------------
# Firm model: organizations, seats, and EXTERNAL collaborators
#
# External access is a DISTINCT entitlement: a grant row in
# external_access (named account, scope, optional expiry, revocable).
# It is never implied by a firm seat, and it never by itself flips
# proActive — the entitlement payload reports it separately as
# "externalAccess" so the priced add-on stays a priced add-on.
# --------------------------------------------------------------------------

def _pf_org_public(org: dict) -> dict:
    return {
        "orgId": org["id"],
        "name": org["name"],
        "tier": org["tier"],
        "billingEmail": org.get("billing_email"),
        "status": org["status"],
        "createdAt": org["created_at"],
    }


def _pf_org_role(conn: sqlite3.Connection, org_id: str, account_id: str) -> str | None:
    row = conn.execute(
        "SELECT role FROM org_members WHERE org_id = ? AND account_id = ?",
        (org_id, account_id),
    ).fetchone()
    return row["role"] if row else None


def _pf_require_org_admin(conn: sqlite3.Connection, org_id: str, account_id: str) -> dict:
    org = conn.execute("SELECT * FROM orgs WHERE id = ?", (org_id,)).fetchone()
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found.")
    if _pf_org_role(conn, org_id, account_id) != "admin":
        raise HTTPException(
            status_code=403, detail="Only an organization admin can do that."
        )
    return dict(org)


def _pf_account_by_email(conn: sqlite3.Connection, email: str) -> dict:
    row = conn.execute(
        "SELECT * FROM accounts WHERE email = ? AND is_active = 1",
        (email.lower(),),
    ).fetchone()
    if not row:
        raise HTTPException(
            status_code=404,
            detail="No ProSe Pro account exists for that email yet; "
            "the person must register first.",
        )
    return dict(row)


@platform_router.post("/orgs", status_code=201)
async def orgs_create(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    body = await _pf_json_body(request)
    name = _pf_require_str(body, "name")
    tier = body.get("tier") or "firm"
    if tier not in _PRO_TIERS | {"enterprise_custom"}:
        raise HTTPException(
            status_code=400,
            detail="'tier' must be one of: professional, firm, enterprise.",
        )
    if tier == "enterprise_custom":
        tier = "enterprise"
    billing_email = body.get("billing_email")
    org = {
        "id": str(uuid.uuid4()),
        "name": name,
        "tier": tier,
        "billing_email": billing_email if isinstance(billing_email, str) else None,
        "status": "active",
        "created_by": account["id"],
        "created_at": _pf_now(),
    }
    conn = _pf_db_or_503()
    try:
        conn.execute(
            "INSERT INTO orgs (id, name, tier, billing_email, status, created_by,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                org["id"], org["name"], org["tier"], org["billing_email"],
                org["status"], org["created_by"], org["created_at"],
            ),
        )
        conn.execute(
            "INSERT INTO org_members (org_id, account_id, role, created_at)"
            " VALUES (?, ?, 'admin', ?)",
            (org["id"], account["id"], org["created_at"]),
        )
        conn.commit()
    finally:
        conn.close()
    return {**_pf_org_public(org), "yourRole": "admin"}


@platform_router.get("/orgs/mine")
def orgs_mine(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        member_rows = conn.execute(
            "SELECT o.*, m.role FROM orgs o JOIN org_members m ON m.org_id = o.id"
            " WHERE m.account_id = ? ORDER BY o.created_at",
            (account["id"],),
        ).fetchall()
        external_rows = conn.execute(
            "SELECT o.* FROM orgs o JOIN external_access x ON x.org_id = o.id"
            " WHERE x.external_account_id = ? AND x.revoked_at IS NULL"
            " AND (x.expires_at IS NULL OR x.expires_at > ?) ORDER BY o.created_at",
            (account["id"], _pf_now()),
        ).fetchall()
    finally:
        conn.close()
    return {
        "memberOf": [
            {**_pf_org_public(dict(r)), "yourRole": r["role"]} for r in member_rows
        ],
        "externalAccessTo": [_pf_org_public(dict(r)) for r in external_rows],
    }


@platform_router.get("/orgs/{org_id}/members")
def orgs_members(org_id: str, account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        org = conn.execute("SELECT * FROM orgs WHERE id = ?", (org_id,)).fetchone()
        if not org:
            raise HTTPException(status_code=404, detail="Organization not found.")
        if not _pf_org_role(conn, org_id, account["id"]):
            raise HTTPException(
                status_code=403, detail="Only organization members can list seats."
            )
        rows = conn.execute(
            "SELECT a.id, a.email, a.display_name, m.role, m.created_at"
            " FROM org_members m JOIN accounts a ON a.id = m.account_id"
            " WHERE m.org_id = ? ORDER BY m.created_at",
            (org_id,),
        ).fetchall()
    finally:
        conn.close()
    return {
        "org": _pf_org_public(dict(org)),
        "seats": [
            {
                "accountId": r["id"],
                "email": r["email"],
                "displayName": r["display_name"],
                "role": r["role"],
                "addedAt": r["created_at"],
            }
            for r in rows
        ],
    }


@platform_router.post("/orgs/{org_id}/seats", status_code=201)
async def orgs_add_seat(
    org_id: str, request: Request, account: dict = Depends(current_account)
) -> dict:
    body = await _pf_json_body(request)
    email = _pf_require_str(body, "email")
    role = body.get("role") or "staff"
    if role not in _SEAT_ROLES:
        raise HTTPException(
            status_code=400, detail="'role' must be one of: admin, attorney, staff."
        )
    conn = _pf_db_or_503()
    try:
        _pf_require_org_admin(conn, org_id, account["id"])
        target = _pf_account_by_email(conn, email)
        existing = conn.execute(
            "SELECT 1 FROM org_members WHERE org_id = ? AND account_id = ?",
            (org_id, target["id"]),
        ).fetchone()
        if existing:
            raise HTTPException(
                status_code=409, detail="That account already holds a seat in this organization."
            )
        conn.execute(
            "INSERT INTO org_members (org_id, account_id, role, created_at)"
            " VALUES (?, ?, ?, ?)",
            (org_id, target["id"], role, _pf_now()),
        )
        conn.commit()
    finally:
        conn.close()
    return {"orgId": org_id, "accountId": target["id"], "email": target["email"], "role": role}


@platform_router.delete("/orgs/{org_id}/seats/{target_account_id}")
def orgs_remove_seat(
    org_id: str, target_account_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        _pf_require_org_admin(conn, org_id, account["id"])
        cur = conn.execute(
            "DELETE FROM org_members WHERE org_id = ? AND account_id = ?",
            (org_id, target_account_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Seat not found.")
    finally:
        conn.close()
    return {"ok": True, "orgId": org_id, "removedAccountId": target_account_id}


def _pf_external_public(row: dict) -> dict:
    return {
        "grantId": row["id"],
        "orgId": row["org_id"],
        "externalAccountId": row["external_account_id"],
        "scope": row.get("scope"),
        "grantedBy": row["granted_by"],
        "createdAt": row["created_at"],
        "expiresAt": row.get("expires_at"),
        "revokedAt": row.get("revoked_at"),
        "active": row.get("revoked_at") is None
        and (row.get("expires_at") is None or row["expires_at"] > _pf_now()),
    }


@platform_router.post("/orgs/{org_id}/external-access", status_code=201)
async def orgs_grant_external(
    org_id: str, request: Request, account: dict = Depends(current_account)
) -> dict:
    """Grant a NAMED outside account (e.g. a nonprofit partner) access
    under this org. This is the priced External Access add-on: a
    separate entitlement from any seat, scoped and optionally
    time-boxed, revocable by the org admin."""
    body = await _pf_json_body(request)
    email = _pf_require_str(body, "email")
    scope = body.get("scope")
    expires_at = body.get("expires_at")
    conn = _pf_db_or_503()
    try:
        _pf_require_org_admin(conn, org_id, account["id"])
        target = _pf_account_by_email(conn, email)
        if _pf_org_role(conn, org_id, target["id"]):
            raise HTTPException(
                status_code=409,
                detail="That account already holds a seat in this organization; "
                "external access is for people outside the firm.",
            )
        grant = {
            "id": str(uuid.uuid4()),
            "org_id": org_id,
            "external_account_id": target["id"],
            "scope": scope if isinstance(scope, str) else None,
            "granted_by": account["id"],
            "created_at": _pf_now(),
            "expires_at": expires_at if isinstance(expires_at, str) else None,
            "revoked_at": None,
        }
        conn.execute(
            "INSERT INTO external_access (id, org_id, external_account_id, scope,"
            " granted_by, created_at, expires_at, revoked_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
            (
                grant["id"], grant["org_id"], grant["external_account_id"],
                grant["scope"], grant["granted_by"], grant["created_at"],
                grant["expires_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return {**_pf_external_public(grant), "email": target["email"]}


@platform_router.get("/orgs/{org_id}/external-access")
def orgs_list_external(
    org_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        org = conn.execute("SELECT * FROM orgs WHERE id = ?", (org_id,)).fetchone()
        if not org:
            raise HTTPException(status_code=404, detail="Organization not found.")
        if not _pf_org_role(conn, org_id, account["id"]):
            raise HTTPException(
                status_code=403, detail="Only organization members can list external access."
            )
        rows = conn.execute(
            "SELECT x.*, a.email FROM external_access x"
            " JOIN accounts a ON a.id = x.external_account_id"
            " WHERE x.org_id = ? ORDER BY x.created_at",
            (org_id,),
        ).fetchall()
    finally:
        conn.close()
    return {
        "grants": [
            {**_pf_external_public(dict(r)), "email": r["email"]} for r in rows
        ]
    }


@platform_router.delete("/orgs/{org_id}/external-access/{grant_id}")
def orgs_revoke_external(
    org_id: str, grant_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        _pf_require_org_admin(conn, org_id, account["id"])
        cur = conn.execute(
            "UPDATE external_access SET revoked_at = ? WHERE id = ? AND org_id = ?"
            " AND revoked_at IS NULL",
            (_pf_now(), grant_id, org_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Active grant not found.")
    finally:
        conn.close()
    return {"ok": True, "orgId": org_id, "revokedGrantId": grant_id}


# --------------------------------------------------------------------------
# Email monitoring: consent, watch registry, matching engine, outbox
#
# With the account holder's explicit permission, after they file through
# the app we watch their mailbox for replies about that filing (court,
# clerk, opposing counsel) and drop a notification in their outbox.
# Consent is recorded per account, timestamped, with an audit trail;
# revoking consent stops all polling for the account.
#
# Provider: Gmail, behind a small interface. Credentials come from env
# (GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET) once a Google
# Cloud project exists; until then the provider reports "not_configured"
# and polling is a clean no-op — never a server error.
# --------------------------------------------------------------------------

class MailProviderBase:
    name = "base"

    def configured(self) -> bool:
        return False

    def fetch_recent(self, connection: dict, limit: int = 25) -> list[dict]:
        """Return recent messages as {provider_msg_id, sender, subject,
        received_at}. Raise PlatformNotConfigured when unusable."""
        raise PlatformNotConfigured("No mail provider is configured.")


class GmailMailProvider(MailProviderBase):
    """Gmail API provider (OAuth2 refresh-token flow, stdlib HTTP).

    Activates when GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET
    are set AND the account has connected a Google refresh token (stored
    encrypted in email_connections). Implements the Gmail API shape:
    token refresh at oauth2.googleapis.com, message list/get at
    gmail.googleapis.com/gmail/v1/users/me."""

    name = "gmail"

    def configured(self) -> bool:
        return bool(
            os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
            and os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
        )

    def _access_token(self, refresh_token: str) -> str:
        form = urllib.parse.urlencode(
            {
                "client_id": os.environ["GOOGLE_OAUTH_CLIENT_ID"],
                "client_secret": os.environ["GOOGLE_OAUTH_CLIENT_SECRET"],
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://oauth2.googleapis.com/token", data=form, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))["access_token"]
        except Exception as e:
            raise PlatformNotConfigured(f"Gmail token refresh failed: {e}")

    def fetch_recent(self, connection: dict, limit: int = 25) -> list[dict]:
        if not self.configured():
            raise PlatformNotConfigured(
                "Gmail monitoring is not configured on this server "
                "(GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET are not set)."
            )
        refresh_token = connection.get("refresh_token")
        if not refresh_token:
            raise PlatformNotConfigured(
                "This account has not connected a Gmail mailbox."
            )
        access = self._access_token(refresh_token)
        headers = {"Authorization": f"Bearer {access}"}
        list_url = (
            "https://gmail.googleapis.com/gmail/v1/users/me/messages"
            f"?maxResults={int(limit)}"
        )
        try:
            with urllib.request.urlopen(
                urllib.request.Request(list_url, headers=headers), timeout=20
            ) as resp:
                listing = json.loads(resp.read().decode("utf-8"))
            out = []
            for entry in listing.get("messages", []):
                msg_url = (
                    "https://gmail.googleapis.com/gmail/v1/users/me/messages/"
                    f"{entry['id']}?format=metadata&metadataHeaders=From"
                    "&metadataHeaders=Subject&metadataHeaders=Date"
                )
                with urllib.request.urlopen(
                    urllib.request.Request(msg_url, headers=headers), timeout=20
                ) as resp:
                    msg = json.loads(resp.read().decode("utf-8"))
                hdrs = {
                    h["name"].lower(): h["value"]
                    for h in (msg.get("payload") or {}).get("headers", [])
                }
                received = msg.get("internalDate")
                received_at = None
                if received:
                    received_at = datetime.fromtimestamp(
                        int(received) / 1000, tz=timezone.utc
                    ).isoformat()
                out.append(
                    {
                        "provider_msg_id": msg.get("id"),
                        "sender": hdrs.get("from", ""),
                        "subject": hdrs.get("subject", ""),
                        "received_at": received_at,
                    }
                )
            return out
        except PlatformNotConfigured:
            raise
        except Exception as e:
            raise PlatformNotConfigured(f"Gmail fetch failed: {e}")


def _pf_mail_provider() -> MailProviderBase:
    return GmailMailProvider()


def _pf_consent_row(conn: sqlite3.Connection, account_id: str) -> dict:
    row = conn.execute(
        "SELECT * FROM email_consents WHERE account_id = ?", (account_id,)
    ).fetchone()
    if not row:
        return {"granted": False, "updatedAt": None}
    return {"granted": bool(row["granted"]), "updatedAt": row["updated_at"]}


def _pf_message_matches(msg: dict, watch: dict) -> list[str]:
    """Return the list of match reasons (empty = no match)."""
    matched: list[str] = []
    sender_l = (msg.get("sender") or "").lower()
    subject_l = (msg.get("subject") or "").lower()
    for pattern in json.loads(watch["sender_patterns"] or "[]"):
        if pattern and pattern.lower() in sender_l:
            matched.append(f"sender:{pattern}")
    case_number = (watch.get("case_number") or "").strip().lower()
    if case_number and case_number in subject_l:
        matched.append("case_number")
    for token in json.loads(watch["subject_tokens"] or "[]"):
        if token and token.lower() in subject_l:
            matched.append(f"subject:{token}")
    return matched


def run_email_poll(account_id: str, provider: MailProviderBase | None = None) -> dict:
    """Run one polling pass for an account. Always returns a status
    dict; "not_configured" (no consent, no connection, or provider
    credentials absent) is a normal outcome, never an exception."""
    conn = _pf_db()
    try:
        consent = _pf_consent_row(conn, account_id)
        if not consent["granted"]:
            return {"status": "no_consent", "checked": 0, "notificationsCreated": 0}
        connection_row = conn.execute(
            "SELECT * FROM email_connections WHERE account_id = ?", (account_id,)
        ).fetchone()
        if not connection_row or not connection_row["refresh_token_enc"]:
            return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}
        provider = provider or _pf_mail_provider()
        if not provider.configured():
            return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}
        fernet = _pf_account_fernet(account_id)
        if fernet is None:
            return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}
        try:
            refresh_token = fernet.decrypt(
                bytes(connection_row["refresh_token_enc"])
            ).decode("utf-8")
        except Exception:
            return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}
        connection = {
            "provider": connection_row["provider"],
            "email_address": connection_row["email_address"],
            "refresh_token": refresh_token,
        }
        try:
            messages = provider.fetch_recent(connection)
        except PlatformNotConfigured:
            return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}
        watches = conn.execute(
            "SELECT * FROM email_watches WHERE account_id = ? AND active = 1",
            (account_id,),
        ).fetchall()
        created = 0
        for msg in messages:
            for watch in watches:
                matched = _pf_message_matches(msg, dict(watch))
                if not matched:
                    continue
                cur = conn.execute(
                    "INSERT OR IGNORE INTO notifications (id, account_id, watch_id,"
                    " provider_msg_id, sender, subject, received_at, matched_on,"
                    " status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                    (
                        str(uuid.uuid4()),
                        account_id,
                        watch["id"],
                        msg.get("provider_msg_id"),
                        msg.get("sender"),
                        msg.get("subject"),
                        msg.get("received_at"),
                        json.dumps(matched),
                        _pf_now(),
                    ),
                )
                created += cur.rowcount
        conn.execute(
            "UPDATE email_watches SET last_polled_at = ? WHERE account_id = ?",
            (_pf_now(), account_id),
        )
        conn.commit()
        return {
            "status": "ok",
            "checked": len(messages),
            "notificationsCreated": created,
        }
    finally:
        conn.close()


@platform_router.get("/email-watch/consent")
def email_watch_get_consent(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        consent = _pf_consent_row(conn, account["id"])
    finally:
        conn.close()
    return {"accountId": account["id"], **consent}


@platform_router.post("/email-watch/consent")
async def email_watch_set_consent(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    body = await _pf_json_body(request)
    granted = body.get("granted")
    if not isinstance(granted, bool):
        raise HTTPException(
            status_code=400, detail="'granted' is required and must be a boolean."
        )
    conn = _pf_db_or_503()
    try:
        conn.execute(
            "INSERT INTO email_consents (account_id, granted, updated_at)"
            " VALUES (?, ?, ?) ON CONFLICT(account_id) DO UPDATE SET"
            " granted = excluded.granted, updated_at = excluded.updated_at",
            (account["id"], 1 if granted else 0, _pf_now()),
        )
        conn.execute(
            "INSERT INTO consent_events (account_id, granted, source, created_at)"
            " VALUES (?, ?, 'api', ?)",
            (account["id"], 1 if granted else 0, _pf_now()),
        )
        conn.commit()
        consent = _pf_consent_row(conn, account["id"])
    finally:
        conn.close()
    return {"accountId": account["id"], **consent}


@platform_router.post("/email-watch/connect")
async def email_watch_connect(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    """Store the account's Google refresh token, encrypted at rest with
    the account's vault key. (The OAuth consent flow that produces the
    token activates with the Google Cloud project; this endpoint is the
    storage half of that handshake.)"""
    body = await _pf_json_body(request)
    refresh_token = _pf_require_str(body, "refresh_token")
    email_address = body.get("email_address")
    fernet = _pf_require_fernet(account["id"])
    conn = _pf_db_or_503()
    try:
        conn.execute(
            "INSERT INTO email_connections (account_id, provider, email_address,"
            " refresh_token_enc, updated_at) VALUES (?, 'gmail', ?, ?, ?)"
            " ON CONFLICT(account_id) DO UPDATE SET email_address ="
            " excluded.email_address, refresh_token_enc = excluded.refresh_token_enc,"
            " updated_at = excluded.updated_at",
            (
                account["id"],
                email_address if isinstance(email_address, str) else None,
                fernet.encrypt(refresh_token.encode("utf-8")),
                _pf_now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "provider": "gmail", "connected": True}


@platform_router.get("/email-watch/status")
def email_watch_status(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        consent = _pf_consent_row(conn, account["id"])
        connection = conn.execute(
            "SELECT email_address FROM email_connections WHERE account_id = ?"
            " AND refresh_token_enc IS NOT NULL",
            (account["id"],),
        ).fetchone()
        watch_count = conn.execute(
            "SELECT COUNT(*) AS n FROM email_watches WHERE account_id = ? AND active = 1",
            (account["id"],),
        ).fetchone()["n"]
    finally:
        conn.close()
    provider = _pf_mail_provider()
    return {
        "accountId": account["id"],
        "consentGranted": consent["granted"],
        "consentUpdatedAt": consent["updatedAt"],
        "mailboxConnected": connection is not None,
        "mailboxEmail": connection["email_address"] if connection else None,
        "provider": provider.name,
        "providerConfigured": provider.configured(),
        "activeWatches": int(watch_count),
    }


@platform_router.post("/email-watch/watches", status_code=201)
async def email_watch_create(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    body = await _pf_json_body(request)
    label = _pf_require_str(body, "label")
    case_number = body.get("case_number")
    sender_patterns = body.get("sender_patterns") or []
    subject_tokens = body.get("subject_tokens") or []
    if not isinstance(sender_patterns, list) or not all(
        isinstance(p, str) for p in sender_patterns
    ):
        raise HTTPException(
            status_code=400, detail="'sender_patterns' must be a list of strings."
        )
    if not isinstance(subject_tokens, list) or not all(
        isinstance(t, str) for t in subject_tokens
    ):
        raise HTTPException(
            status_code=400, detail="'subject_tokens' must be a list of strings."
        )
    conn = _pf_db_or_503()
    try:
        if not _pf_consent_row(conn, account["id"])["granted"]:
            raise HTTPException(
                status_code=403,
                detail="Email monitoring consent has not been granted for "
                "this account; grant consent before creating a watch.",
            )
        watch = {
            "id": str(uuid.uuid4()),
            "account_id": account["id"],
            "label": label,
            "case_number": case_number if isinstance(case_number, str) else None,
            "sender_patterns": json.dumps(sender_patterns),
            "subject_tokens": json.dumps(subject_tokens),
            "active": 1,
            "created_at": _pf_now(),
            "last_polled_at": None,
        }
        conn.execute(
            "INSERT INTO email_watches (id, account_id, label, case_number,"
            " sender_patterns, subject_tokens, active, created_at, last_polled_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 1, ?, NULL)",
            (
                watch["id"], watch["account_id"], watch["label"],
                watch["case_number"], watch["sender_patterns"],
                watch["subject_tokens"], watch["created_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return _pf_watch_public(watch)


def _pf_watch_public(watch: dict) -> dict:
    return {
        "watchId": watch["id"],
        "label": watch["label"],
        "caseNumber": watch.get("case_number"),
        "senderPatterns": json.loads(watch["sender_patterns"] or "[]"),
        "subjectTokens": json.loads(watch["subject_tokens"] or "[]"),
        "active": bool(watch["active"]),
        "createdAt": watch["created_at"],
        "lastPolledAt": watch.get("last_polled_at"),
    }


@platform_router.get("/email-watch/watches")
def email_watch_list(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        rows = conn.execute(
            "SELECT * FROM email_watches WHERE account_id = ? ORDER BY created_at",
            (account["id"],),
        ).fetchall()
    finally:
        conn.close()
    return {"watches": [_pf_watch_public(dict(r)) for r in rows]}


@platform_router.delete("/email-watch/watches/{watch_id}")
def email_watch_delete(
    watch_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        cur = conn.execute(
            "DELETE FROM email_watches WHERE id = ? AND account_id = ?",
            (watch_id, account["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Watch not found.")
    finally:
        conn.close()
    return {"ok": True, "deleted": watch_id}


@platform_router.post("/email-watch/poll")
def email_watch_poll(account: dict = Depends(current_account)) -> dict:
    """Run one polling pass for the caller's watches. A "not_configured"
    status (no consent / no mailbox / no Google credentials) is a
    normal 200 answer, never an error."""
    _pf_require_platform()
    try:
        return run_email_poll(account["id"])
    except PlatformNotConfigured:
        return {"status": "not_configured", "checked": 0, "notificationsCreated": 0}


@platform_router.get("/notifications")
def notifications_list(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        rows = conn.execute(
            "SELECT * FROM notifications WHERE account_id = ?"
            " ORDER BY created_at DESC",
            (account["id"],),
        ).fetchall()
    finally:
        conn.close()
    return {
        "notifications": [
            {
                "id": r["id"],
                "kind": r["kind"],
                "watchId": r["watch_id"],
                "sender": r["sender"],
                "subject": r["subject"],
                "receivedAt": r["received_at"],
                "matchedOn": json.loads(r["matched_on"] or "[]"),
                "citation": r["citation"],
                "court": r["court"],
                "url": r["url"],
                "status": r["status"],
                "createdAt": r["created_at"],
            }
            for r in rows
        ]
    }


@platform_router.post("/notifications/{notification_id}/ack")
def notifications_ack(
    notification_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        cur = conn.execute(
            "UPDATE notifications SET status = 'acknowledged' WHERE id = ?"
            " AND account_id = ?",
            (notification_id, account["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Notification not found.")
    finally:
        conn.close()
    return {"ok": True, "id": notification_id, "status": "acknowledged"}


# --------------------------------------------------------------------------
# Case-law monitoring: standing watches over the research sources
#
# Sibling of email monitoring, pointed at PUBLIC data instead of a
# private mailbox: a watch is a saved query (+ optional jurisdiction)
# over one or more case-law sources (today: CourtListener). Polling
# asks each source for its newest results; anything newer than the
# watch's per-source cursor becomes ONE notification per case in the
# same outbox the email watches use (kind = "case_law"), and the
# cursor advances. Dedupe is exact — cursor comparison does the work,
# with the outbox's UNIQUE(account_id, provider_msg_id) as a backstop
# — so a re-poll with nothing new creates zero notifications. No
# consent is required (the data is public), but a watch belongs to an
# account and its notifications land in that account's outbox only.
#
# Invocation is POST /casewatch/poll (account-scoped, like
# /email-watch/poll); a production scheduler iterates accounts and
# calls it on a cadence. Scheduling itself is a deployment step, not
# part of this module — no background job runs from here.
# --------------------------------------------------------------------------

_CASE_SOURCES = ("courtlistener",)
_CASE_POLL_LIMIT = 20


class CaseLawProviderBase:
    name = "base"

    def configured(self) -> bool:
        return False

    def search_cases(
        self, query: str, jurisdiction: str | None = None, limit: int = _CASE_POLL_LIMIT
    ) -> list[dict]:
        """Return case dicts {source_id, title, citation, court,
        date_filed, url}, newest first. Raise PlatformNotConfigured
        when the source is unusable."""
        raise PlatformNotConfigured("No case-law provider is configured.")


def _pf_parse_cl_case(item: dict) -> dict:
    """Normalize one CourtListener search result (same field handling
    as the research layer's CourtListener fetcher)."""
    title = item.get("caseName") or item.get("case_name") or "Untitled case"
    cites = item.get("citation") or []
    citation = ", ".join(cites) if isinstance(cites, list) else str(cites)
    court = item.get("court") or ""
    date_filed = (item.get("dateFiled") or "")[:10]
    if not citation:
        citation = " ".join(p for p in (court, date_filed[:4]) if p)
    path = item.get("absolute_url") or ""
    url = (
        "https://www.courtlistener.com" + path
        if path.startswith("/")
        else (path or "https://www.courtlistener.com")
    )
    source_id = item.get("cluster_id")
    if source_id is None:
        source_id = item.get("id")
    if source_id is None:
        source_id = path or title
    return {
        "source_id": str(source_id),
        "title": title,
        "citation": citation,
        "court": court,
        "date_filed": date_filed,
        "url": url,
    }


class CourtListenerCaseProvider(CaseLawProviderBase):
    """CourtListener search API (v4), newest first. The token comes
    from COURTLISTENER_API_TOKEN — the same env var the research layer
    uses, already set on the production server. Without it the
    provider reports not-configured, mirroring the Gmail provider's
    behavior: polling stays a clean 200 no-op, never an error."""

    name = "courtlistener"

    def configured(self) -> bool:
        return bool(os.environ.get("COURTLISTENER_API_TOKEN", "").strip())

    def search_cases(
        self, query: str, jurisdiction: str | None = None, limit: int = _CASE_POLL_LIMIT
    ) -> list[dict]:
        token = os.environ.get("COURTLISTENER_API_TOKEN", "").strip()
        if not token:
            raise PlatformNotConfigured(
                "CourtListener monitoring is not configured on this server "
                "(COURTLISTENER_API_TOKEN is not set)."
            )
        q = query if not jurisdiction else f"{query} {jurisdiction}"
        url = (
            "https://www.courtlistener.com/api/rest/v4/search/?"
            + urllib.parse.urlencode(
                {"q": q, "type": "o", "order_by": "dateFiled desc"}
            )
        )
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Token {token}",
                "User-Agent": "ProSePro/0.2 (case-law watch)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise PlatformNotConfigured(f"CourtListener fetch failed: {e}")
        cases = [_pf_parse_cl_case(item) for item in (payload.get("results") or [])]
        cases = cases[: int(limit)]
        # The API orders by dateFiled desc; sort defensively so the
        # cursor logic never depends on the server honoring it.
        cases.sort(key=lambda c: (c["date_filed"], c["source_id"]), reverse=True)
        return cases


def _pf_case_providers() -> dict:
    provider = CourtListenerCaseProvider()
    return {provider.name: provider}


def _pf_case_is_new(case: dict, cursor: dict | None) -> bool:
    """A case is new when it is strictly newer than the cursor, or it
    shares the cursor's newest date but its id was not seen at that
    date (a same-day case can land in a later poll)."""
    if not cursor:
        return True
    cursor_date = cursor.get("date") or ""
    if case["date_filed"] > cursor_date:
        return True
    if case["date_filed"] == cursor_date:
        return case["source_id"] not in (cursor.get("ids") or [])
    return False


def _pf_case_advance_cursor(cases: list[dict], cursor: dict | None) -> dict:
    """Fold one fetch into the cursor: the newest date seen, plus the
    ids of every case seen AT that date. Ids from an older cursor date
    are dropped — anything older than the newest date is settled."""
    newest = (cursor or {}).get("date") or ""
    for case in cases:
        if case["date_filed"] > newest:
            newest = case["date_filed"]
    ids: set[str] = set()
    if cursor and cursor.get("date") == newest:
        ids.update(cursor.get("ids") or [])
    for case in cases:
        if case["date_filed"] == newest:
            ids.add(case["source_id"])
    return {"date": newest, "ids": sorted(ids)}


def run_case_poll(account_id: str, providers: dict | None = None) -> dict:
    """Run one polling pass over an account's active case-law watches.

    Always returns a status dict; "not_configured" (no watch could be
    polled because a source has no credentials) is a normal outcome,
    never an exception — the same contract as run_email_poll."""
    providers = providers if providers is not None else _pf_case_providers()
    conn = _pf_db()
    try:
        watches = conn.execute(
            "SELECT * FROM case_watches WHERE account_id = ? AND active = 1"
            " ORDER BY created_at",
            (account_id,),
        ).fetchall()
        created_total = 0
        checked_total = 0
        any_polled = False
        watch_results = []
        for watch_row in watches:
            watch = dict(watch_row)
            try:
                sources = json.loads(watch["sources"] or "[]")
            except Exception:
                sources = []
            try:
                cursors = json.loads(watch["cursors"] or "{}")
            except Exception:
                cursors = {}
            watch_created = 0
            source_status: dict[str, str] = {}
            for source in sources:
                provider = providers.get(source)
                if provider is None or not provider.configured():
                    source_status[source] = "not_configured"
                    continue
                try:
                    cases = provider.search_cases(
                        watch["query"], watch["jurisdiction"]
                    )
                except PlatformNotConfigured:
                    source_status[source] = "not_configured"
                    continue
                any_polled = True
                checked_total += len(cases)
                cursor = cursors.get(source)
                for case in cases:
                    if not _pf_case_is_new(case, cursor):
                        continue
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO notifications (id, account_id,"
                        " watch_id, provider_msg_id, sender, subject,"
                        " received_at, matched_on, status, created_at, kind,"
                        " citation, court, url) VALUES (?, ?, ?, ?, ?, ?, ?, ?,"
                        " 'pending', ?, 'case_law', ?, ?, ?)",
                        (
                            str(uuid.uuid4()),
                            account_id,
                            watch["id"],
                            f"{source}:{watch['id']}:{case['source_id']}",
                            case["court"] or None,
                            case["title"],
                            case["date_filed"] or None,
                            json.dumps([f"source:{source}"]),
                            _pf_now(),
                            case["citation"] or None,
                            case["court"] or None,
                            case["url"],
                        ),
                    )
                    watch_created += cur.rowcount
                cursors[source] = _pf_case_advance_cursor(cases, cursor)
                source_status[source] = "ok"
            conn.execute(
                "UPDATE case_watches SET cursors = ?, last_polled_at = ?,"
                " updated_at = ? WHERE id = ?",
                (json.dumps(cursors), _pf_now(), _pf_now(), watch["id"]),
            )
            created_total += watch_created
            watch_results.append(
                {
                    "watchId": watch["id"],
                    "notificationsCreated": watch_created,
                    "sources": source_status,
                }
            )
        conn.commit()
        status = "ok" if (any_polled or not watches) else "not_configured"
        return {
            "status": status,
            "checked": checked_total,
            "notificationsCreated": created_total,
            "watches": watch_results,
        }
    finally:
        conn.close()


def _pf_case_watch_public(watch: dict) -> dict:
    try:
        cursors = json.loads(watch.get("cursors") or "{}")
    except Exception:
        cursors = {}
    return {
        "watchId": watch["id"],
        "query": watch["query"],
        "jurisdiction": watch.get("jurisdiction"),
        "sources": json.loads(watch["sources"] or "[]"),
        "active": bool(watch["active"]),
        "createdAt": watch["created_at"],
        "updatedAt": watch["updated_at"],
        "lastPolledAt": watch.get("last_polled_at"),
        "cursors": cursors,
    }


def _pf_case_watch_owned_row(
    conn: sqlite3.Connection, account_id: str, watch_id: str
):
    """Fetch a case watch ONLY if it belongs to this account. Another
    account's watch is indistinguishable from a missing one (404)."""
    return conn.execute(
        "SELECT * FROM case_watches WHERE id = ? AND account_id = ?",
        (watch_id, account_id),
    ).fetchone()


@platform_router.post("/casewatch", status_code=201)
async def case_watch_create(
    request: Request, account: dict = Depends(current_account)
) -> dict:
    body = await _pf_json_body(request)
    query = _pf_require_str(body, "query")
    jurisdiction = body.get("jurisdiction")
    if jurisdiction is not None and not isinstance(jurisdiction, str):
        raise HTTPException(
            status_code=400, detail="'jurisdiction' must be a string when provided."
        )
    sources = body.get("sources")
    if sources is None:
        sources = ["courtlistener"]
    if not isinstance(sources, list) or not all(
        isinstance(s, str) for s in sources
    ):
        raise HTTPException(
            status_code=400, detail="'sources' must be a list of strings."
        )
    sources = list(dict.fromkeys(s.strip().lower() for s in sources if s.strip()))
    if not sources:
        sources = ["courtlistener"]
    unknown = [s for s in sources if s not in _CASE_SOURCES]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown case-law source(s): {', '.join(unknown)}. "
            f"Supported: {', '.join(_CASE_SOURCES)}.",
        )
    now = _pf_now()
    watch = {
        "id": str(uuid.uuid4()),
        "account_id": account["id"],
        "query": query,
        "jurisdiction": jurisdiction,
        "sources": json.dumps(sources),
        "cursors": "{}",
        "active": 1,
        "created_at": now,
        "updated_at": now,
        "last_polled_at": None,
    }
    conn = _pf_db_or_503()
    try:
        conn.execute(
            "INSERT INTO case_watches (id, account_id, query, jurisdiction,"
            " sources, cursors, active, created_at, updated_at, last_polled_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, NULL)",
            (
                watch["id"], watch["account_id"], watch["query"],
                watch["jurisdiction"], watch["sources"], watch["cursors"],
                watch["created_at"], watch["updated_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return _pf_case_watch_public(watch)


@platform_router.get("/casewatch")
def case_watch_list(account: dict = Depends(current_account)) -> dict:
    conn = _pf_db_or_503()
    try:
        rows = conn.execute(
            "SELECT * FROM case_watches WHERE account_id = ? ORDER BY created_at",
            (account["id"],),
        ).fetchall()
    finally:
        conn.close()
    return {"watches": [_pf_case_watch_public(dict(r)) for r in rows]}


@platform_router.get("/casewatch/{watch_id}")
def case_watch_get(
    watch_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        row = _pf_case_watch_owned_row(conn, account["id"], watch_id)
        if not row:
            raise HTTPException(status_code=404, detail="Watch not found.")
    finally:
        conn.close()
    return _pf_case_watch_public(dict(row))


@platform_router.delete("/casewatch/{watch_id}")
def case_watch_delete(
    watch_id: str, account: dict = Depends(current_account)
) -> dict:
    conn = _pf_db_or_503()
    try:
        cur = conn.execute(
            "DELETE FROM case_watches WHERE id = ? AND account_id = ?",
            (watch_id, account["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Watch not found.")
    finally:
        conn.close()
    return {"ok": True, "deleted": watch_id}


@platform_router.post("/casewatch/poll")
def case_watch_poll(account: dict = Depends(current_account)) -> dict:
    """Run one polling pass for the caller's case-law watches. A
    "not_configured" status (CourtListener token absent) is a normal
    200 answer, never an error. A production scheduler iterates
    accounts and calls this on a cadence."""
    _pf_require_platform()
    try:
        return run_case_poll(account["id"])
    except PlatformNotConfigured:
        return {
            "status": "not_configured",
            "checked": 0,
            "notificationsCreated": 0,
            "watches": [],
        }

# ============================================================
# module: main.py (flattened)
# ============================================================
"""ProSe Pro API server.

Exposes:
  GET  /health           - liveness probe
  POST /analyze          - upload a legal document (.pdf/.docx/.txt), get AI analysis
  POST /draft            - draft a motion/response from an analysis + objective
  POST /adversary/round  - adversary attacks the draft (round N+1, cap 10)
  POST /adversary/harden - revise the draft against the last attack + hardening report
  POST /research         - live legal research (CourtListener, Cornell LII, web)

Round history is persisted per session under server/data/ (see app/sessions.py).
All AI output is general legal information only — never legal advice.
"""
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile


MAX_CHARS = 60_000

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

DISCLAIMER = (
    "General legal information only — not legal advice. Consult a licensed attorney."
)

app = FastAPI(
    title="ProSe Pro API",
    description="Legal document analysis, drafting, and adversary red-teaming API (general information only).",
    version="0.2.0",
)

# Platform layer (accounts, vault, billing, metering, orgs, email
# watch). All of its routes are inert (503) unless PLATFORM_ENABLED is
# set; the anonymous endpoints below are unchanged either way.
app.include_router(platform_router)


async def _json_body(request: Request) -> dict:
    """Parse the request body as a JSON object; 400 on anything else."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON."
        )
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object."
        )
    return body


def _require_str(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(
            status_code=400,
            detail=f"'{key}' is required and must be a non-empty string.",
        )
    return value.strip()


def _optional_str(body: dict, key: str, default: str | None = None) -> str | None:
    value = body.get(key, default)
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(
            status_code=400, detail=f"'{key}' must be a string when provided."
        )
    return value


def _require_draft_text(body: dict) -> str:
    value = body.get("draft_text")
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(
            status_code=422,
            detail="'draft_text' must be a non-empty string.",
        )
    return value


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/research")
async def do_research(request: Request) -> dict:
    """Live legal research across keyless public sources.

    Body: {query, jurisdiction?, language?}
    Returns retrieved sources (CourtListener case law, Cornell LII
    statutes/definitions, and general web results) with titles,
    citations, URLs, and snippets. Retrieval is best-effort: when every
    source is unreachable the result list is simply empty. Retrieved
    sources are returned in their original language; `language` selects
    the response disclaimer language and is echoed back for the client.
    """
    body = await _json_body(request)
    query = _require_str(body, "query")
    jurisdiction = _optional_str(body, "jurisdiction")
    language = normalize_language(_optional_str(body, "language", default="en"))
    try:
        data = research(query, jurisdiction)
    except ResearchError as e:
        raise HTTPException(status_code=400, detail=str(e))
    record_usage_safely(request.headers.get("authorization"), "/research")
    return {**data, "language": language, "disclaimer": disclaimer_for(language)}


@app.post("/analyze")
def analyze(
    request: Request, file: UploadFile = File(...), language: str = Form("en")
) -> dict:
    """Analyze an uploaded legal document.

    Form field name must be "file". Accepts .pdf, .docx, .txt.
    Optional form field "language" (launch-set code, default "en") makes
    the analysis come back in that language.
    """
    language = normalize_language(language)
    filename = (file.filename or "").strip()
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{filename or '(missing)'}'. "
                "Supported extensions: .pdf, .docx, .txt"
            ),
        )

    try:
        raw = file.file.read()
    except Exception:
        raise HTTPException(
            status_code=400, detail="Could not read the uploaded file."
        )

    try:
        text = extract_text(ext, raw)
    except ExtractionError as e:
        raise HTTPException(status_code=422, detail=str(e))

    truncated = len(text) > MAX_CHARS
    if truncated:
        text = text[:MAX_CHARS]

    # Research layer: seed the analysis prompt with live sources keyed to
    # the file name when it carries topical words; retrieval failure just
    # leaves the prompt on model knowledge (research_context returns "").
    seed = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    context = research_context(seed) if len(seed) >= 4 and seed.lower() != "document" else ""

    try:
        result = analyze_document_text(
            text, research_context=context, language=language
        )
    except AnalysisError as e:
        raise HTTPException(status_code=502, detail=str(e))

    # Also return retrieved sources on the document's topic so the client
    # can show them; best-effort and additive (older clients ignore it).
    topic = result["document_type"]
    if result["key_claims"]:
        topic = f"{topic} {result['key_claims'][0]}"
    try:
        found = research(topic)["results"]
    except Exception:
        found = []

    record_usage_safely(request.headers.get("authorization"), "/analyze")
    return {
        "filename": filename,
        "document_type": result["document_type"],
        "parties": result["parties"],
        "key_claims": result["key_claims"],
        "deadlines": result["deadlines"],
        "weaknesses": result["weaknesses"],
        "summary": result["summary"],
        "research": found,
        "language": language,
        "disclaimer": disclaimer_for(language),
        "truncated": truncated,
    }


_ANALYSIS_KEYS = (
    "document_type",
    "parties",
    "key_claims",
    "deadlines",
    "weaknesses",
    "summary",
)


def _require_analysis(body: dict) -> dict:
    analysis = body.get("analysis")
    if not isinstance(analysis, dict):
        raise HTTPException(
            status_code=400,
            detail="'analysis' is required and must be an object with keys: "
            + ", ".join(_ANALYSIS_KEYS),
        )
    missing = [k for k in _ANALYSIS_KEYS if k not in analysis]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"'analysis' is missing keys: {', '.join(missing)}.",
        )
    return {k: analysis[k] for k in _ANALYSIS_KEYS}


@app.post("/draft")
async def create_draft(request: Request) -> dict:
    """Draft a motion/response from a document analysis + objective.

    Body: {session_id?, analysis, objective, jurisdiction_state, court,
           facts?, language?, model?}
    A new session (round 0) is created when no session_id is given.
    """
    body = await _json_body(request)
    analysis = _require_analysis(body)
    objective = _require_str(body, "objective")
    jurisdiction_state = _require_str(body, "jurisdiction_state")
    court = _require_str(body, "court")
    facts = _optional_str(body, "facts")
    language = normalize_language(_optional_str(body, "language", default="en"))
    model = _optional_str(body, "model")

    raw_session_id = body.get("session_id")
    if raw_session_id is not None and (
        not isinstance(raw_session_id, str) or not raw_session_id.strip()
    ):
        raise HTTPException(
            status_code=400, detail="'session_id' must be a non-empty string."
        )

    # Research layer: pull live sources on the objective for this
    # jurisdiction and hand them to the drafting prompt; empty string on
    # any retrieval failure (draft then relies on model knowledge).
    context = research_context(objective, jurisdiction_state)

    try:
        draft = draft_document(
            analysis=analysis,
            objective=objective,
            jurisdiction_state=jurisdiction_state,
            court=court,
            facts=facts,
            language=language,
            model=model,
            research_context=context,
        )
    except DraftError as e:
        raise HTTPException(status_code=502, detail=str(e))

    session = get_or_create(raw_session_id)
    session["objective"] = objective
    session["jurisdiction_state"] = jurisdiction_state
    session["court"] = court
    session["language"] = language
    session["model"] = model
    add_event(
        session,
        "draft",
        0,
        {
            "objective": objective,
            "draft": draft,
            "facts": facts,
        },
    )

    record_usage_safely(request.headers.get("authorization"), "/draft")
    return {
        "session_id": session["session_id"],
        "draft": draft,
        "disclaimer": disclaimer_for(language),
        "round": 0,
    }


@app.post("/adversary/round")
async def adversary_round(request: Request) -> dict:
    """Run one adversary attack round against a draft.

    Body: {session_id, draft_text, adversary_role, jurisdiction_state,
           court, model?, request_id?}
    Rounds increment from the session's current round; exceeding
    MAX_ADVERSARY_ROUNDS (10) returns 400.

    Idempotency (defect D2): when the client supplies a request_id, it is
    persisted with the attack event. A retry carrying the same request_id
    returns the stored response verbatim — no new round is consumed and
    the model is not called again — so a response lost in transit no
    longer silently burns a round (or a credit). No request_id keeps the
    legacy behavior.
    CLIENT NOTE: the Android client should generate one stable request_id
    (e.g. a UUID) per user tap on "run adversary round" and reuse that
    same id on any retry of that tap. (Client change tracked separately;
    this server side is backward compatible.)
    """
    body = await _json_body(request)
    session_id = _require_str(body, "session_id")
    draft_text = _require_draft_text(body)
    adversary_role = _require_str(body, "adversary_role")
    jurisdiction_state = _require_str(body, "jurisdiction_state")
    court = _require_str(body, "court")
    model = _optional_str(body, "model")
    request_id = _optional_str(body, "request_id")
    if request_id is not None:
        request_id = request_id.strip() or None

    session = get_or_create(session_id)
    language = normalize_language(
        _optional_str(body, "language") or session.get("language") or "en"
    )

    if request_id:
        for event in session.get("events", []):
            if event.get("type") != "attack":
                continue
            if (event.get("data") or {}).get("request_id") == request_id:
                return {
                    "session_id": session["session_id"],
                    "round": event["round"],
                    "attack": event["data"]["attack"],
                    "disclaimer": disclaimer_for(language),
                }

    next_round = session["round"] + 1
    if next_round > MAX_ADVERSARY_ROUNDS:
        raise HTTPException(
            status_code=400, detail="maximum adversary rounds reached"
        )

    try:
        attack = attack_draft(
            draft_text=draft_text,
            adversary_role=adversary_role,
            jurisdiction_state=jurisdiction_state,
            court=court,
            model=model,
            language=language,
        )
    except AdversaryError as e:
        raise HTTPException(status_code=502, detail=str(e))

    session["jurisdiction_state"] = jurisdiction_state
    session["court"] = court
    session["language"] = language
    session["model"] = model
    add_event(
        session,
        "attack",
        next_round,
        {
            "adversary_role": adversary_role,
            "attack": attack,
            "request_id": request_id,
        },
    )

    record_usage_safely(request.headers.get("authorization"), "/adversary/round")
    return {
        "session_id": session["session_id"],
        "round": next_round,
        "attack": attack,
        "disclaimer": disclaimer_for(language),
    }


@app.post("/adversary/harden")
async def adversary_harden(request: Request) -> dict:
    """Revise a draft against the previous round's attack.

    Body: {session_id, draft_text, attack, model?}
    `attack` must be the attack object from an /adversary/round response
    (a dict with an "objections" list). Returns the revised draft plus a
    per-objection hardening report, at the session's current round number.
    """
    body = await _json_body(request)
    session_id = _require_str(body, "session_id")
    draft_text = _require_draft_text(body)
    model = _optional_str(body, "model")

    attack = body.get("attack")
    if not isinstance(attack, dict) or not isinstance(
        attack.get("objections"), list
    ):
        raise HTTPException(
            status_code=400,
            detail="'attack' must be an object with an 'objections' list "
            "(use the 'attack' object from an /adversary/round response).",
        )

    session = get_or_create(session_id)
    if session["round"] < 1:
        raise HTTPException(
            status_code=400,
            detail="No adversary round has been run for this session yet; "
            "call /adversary/round first.",
        )
    language = normalize_language(
        _optional_str(body, "language") or session.get("language") or "en"
    )

    try:
        result = harden_draft(
            draft_text=draft_text, attack=attack, model=model, language=language
        )
    except AdversaryError as e:
        raise HTTPException(status_code=502, detail=str(e))

    unverified = result.get("unverified_additions", [])
    add_event(
        session,
        "harden",
        session["round"],
        {
            "revised_draft": result["revised_draft"],
            "hardening_report": result["hardening_report"],
            "unverified_additions": unverified,
        },
    )

    record_usage_safely(request.headers.get("authorization"), "/adversary/harden")
    return {
        "session_id": session["session_id"],
        "round": session["round"],
        "revised_draft": result["revised_draft"],
        "hardening_report": result["hardening_report"],
        "unverified_additions": unverified,
        "disclaimer": disclaimer_for(language),
    }
