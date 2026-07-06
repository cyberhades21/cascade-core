"""Agent tools — web search, news fetch, Wikipedia lookup.

Called by the engine during agent evaluation to ground responses in real data.

Provider chain (first available wins):
  1. Tavily  — if TAVILY_API_KEY is set in env (real news, best quality)
  2. DuckDuckGo — ddgs package, no key needed (live web)
  3. Wikipedia  — always available, static encyclopaedia fallback

Domain scoping comes from the vertical manifest's ``search`` block: the
``region_qualifier`` string appended to queries, the DuckDuckGo ``locale``,
and optional per-agent-type ``query_templates``. Functions take the active
VerticalContext (duck-typed — this module never imports the vertical package).
"""

from __future__ import annotations

import datetime as _dt
import html as html_lib
import json
import os
import re
import urllib.parse
import urllib.request
import urllib.error
from typing import Any

_USER_AGENT = "cascade-core/1.0 (simulation research)"


def region_qualifier(name: str, region: str) -> str:
    """Return "{region} " to prepend to a search query, or "" if `name` already
    mentions the region — avoids "Region Name Region ..." duplication when an
    agent's own name already carries the region."""
    if not region:
        return ""
    return "" if region.lower() in (name or "").lower() else f"{region} "


def crisp(text: str, max_len: int = 100) -> str:
    """Truncate to at most max_len chars without cutting a word in half. Trims
    to the last whitespace boundary before the limit instead of a blind [:N]
    slice (which produces search queries ending in half a word)."""
    text = (text or "").strip()
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0]
    return cut if cut else text[:max_len]


def _clean_source_date(raw: str) -> str:
    """Return a clean YYYY-MM-DD date string, or '' if the date is unparseable
    or in the future. Future dates (from API bugs or mis-parsed relative dates)
    are silently dropped rather than passed to customer-facing output."""
    if not raw:
        return ""
    candidate = raw.strip()[:10]
    try:
        parsed = _dt.date.fromisoformat(candidate)
    except ValueError:
        for fmt in ("%a, %d %b %Y", "%d %b %Y", "%B %d, %Y"):
            try:
                parsed = _dt.datetime.strptime(raw.strip()[:20], fmt).date()
                break
            except ValueError:
                continue
        else:
            return ""
    if parsed > _dt.date.today():
        return ""
    return parsed.isoformat()


# ---------------------------------------------------------------------------
# Tier 1 — Tavily (real news, structured JSON, requires free API key)
# ---------------------------------------------------------------------------

def _tavily_search(query: str, max_results: int) -> list[dict]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        import httpx
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "topic": "news",
                "days": 30,
                "max_results": max_results,
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for r in data.get("results", []):
            snippet = (r.get("content") or r.get("snippet") or "").strip()
            if snippet:
                results.append({
                    "title": r.get("title", ""),
                    "snippet": snippet[:350],
                    "source": urllib.parse.urlparse(r.get("url", "")).netloc or "web",
                    "url": r.get("url", ""),
                    "date": _clean_source_date(r.get("published_date", "")),
                })
        return results
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Tier 2 — DuckDuckGo (live web, no key, ddgs package)
# ---------------------------------------------------------------------------

def _ddg_search(query: str, max_results: int, locale: str = "wt-wt") -> list[dict]:
    try:
        from ddgs import DDGS
        results = []
        with DDGS() as ddgs:
            # Try news search first (more current for live-event queries)
            try:
                for r in ddgs.news(query, max_results=max_results, timelimit="m", region=locale):
                    snippet = (r.get("body") or r.get("excerpt") or "").strip()
                    if snippet:
                        results.append({
                            "title": r.get("title", ""),
                            "snippet": snippet[:350],
                            "source": r.get("source") or urllib.parse.urlparse(r.get("url", "")).netloc or "web",
                            "url": r.get("url", ""),
                            "date": _clean_source_date(r.get("date", "")),
                        })
            except Exception:
                pass

            # If news returned nothing, fall back to text search
            if not results:
                for r in ddgs.text(query, max_results=max_results, region=locale):
                    snippet = (r.get("body") or "").strip()
                    if snippet:
                        results.append({
                            "title": r.get("title", ""),
                            "snippet": snippet[:350],
                            "source": urllib.parse.urlparse(r.get("href", "")).netloc or "web",
                            "url": r.get("href", ""),
                            "date": "",
                        })
        return results
    except ImportError:
        return []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Tier 3 — Wikipedia (always available, no key, encyclopaedia fallback)
# ---------------------------------------------------------------------------

def _wikipedia_search(query: str, max_results: int) -> list[dict]:
    try:
        encoded = urllib.parse.quote_plus(query)
        url = (
            f"https://en.wikipedia.org/w/api.php"
            f"?action=query&list=search&srsearch={encoded}"
            f"&format=json&srlimit={max_results}&srprop=snippet"
        )
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        results = []
        for r in data.get("query", {}).get("search", []):
            snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", r.get("snippet", ""))).strip()
            if snippet:
                page_title = urllib.parse.quote(r["title"].replace(" ", "_"))
                results.append({
                    "title": r["title"],
                    "snippet": snippet[:350],
                    "source": "Wikipedia",
                    "url": f"https://en.wikipedia.org/wiki/{page_title}",
                    "date": "",
                })
        return results
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5, locale: str = "wt-wt") -> list[dict]:
    """Search the web using the best available provider.
    Provider chain: Tavily → DuckDuckGo → Wikipedia.
    Returns list of {title, snippet, source, url, date}."""
    results = _tavily_search(query, max_results)
    if results:
        return results

    results = _ddg_search(query, max_results, locale)
    if results:
        return results

    return _wikipedia_search(query, max_results)


def _wiki_extract(title: str, sentences: int = 3) -> str:
    """Fetch the opening extract of a Wikipedia article (used for named entities)."""
    try:
        encoded = urllib.parse.quote(title)
        url = (
            f"https://en.wikipedia.org/w/api.php"
            f"?action=query&titles={encoded}&prop=extracts"
            f"&exsentences={sentences}&exintro=1&explaintext=1&format=json"
        )
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for page in data.get("query", {}).get("pages", {}).values():
            extract = page.get("extract", "").strip()
            if extract:
                return extract[:500]
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Event-context pipeline — generates a shared briefing for every agent
# ---------------------------------------------------------------------------

def _build_event_queries(ctx, stimulus: dict, provider: str | None, model: str | None) -> list[str]:
    """Use an LLM call to expand the event into 4-6 web-search queries that
    surface adjacent context — ongoing disputes, controversies, precedent.
    Falls back to deterministic queries if the LLM call fails."""
    from .provider import get_llm_response
    from .cost_tracker import annotate

    event_text = (stimulus.get("text") or "").strip()
    entity = (stimulus.get("issuing_entity") or "").strip()
    extra_ctx = (stimulus.get("scenario_context") or "").strip()
    domain = ctx.manifest.description or ctx.manifest.name
    region = ctx.manifest.search.region_qualifier

    prompt = (
        f"You are a research assistant for this domain: {domain}.\n"
        "Generate 4-6 concise web-search queries to find BACKGROUND CONTEXT for the following event.\n"
        "Focus on: adjacent ongoing disputes, recent controversies that give this event "
        "significance, silence or contradictions in the actor's behaviour, and historical precedent.\n"
        "Do NOT just restate the event. Surface what a smart analyst would want to know about the broader situation.\n\n"
        f"Event: {event_text}\n"
        f"Issuing entity: {entity or 'unknown'}\n"
        + (f"Analyst background note: {extra_ctx}\n" if extra_ctx else "")
        + "\nRespond ONLY with a JSON array of strings, e.g. [\"query 1\", \"query 2\", ...]"
    )

    try:
        with annotate(phase="event_context", agent_id=None):
            raw = get_llm_response(prompt, system="", temperature=0.3, provider=provider, model=model)
        match = re.search(r'\[[\s\S]*\]', raw)
        if match:
            queries = json.loads(match.group(0))
            queries = [q for q in queries if isinstance(q, str) and q.strip()]
            if queries:
                return queries[:6]
    except Exception:
        pass

    # Deterministic fallback
    year = _dt.date.today().year
    fallback = [f"{entity} {region_qualifier(entity, region)}{crisp(event_text)}"]
    if extra_ctx:
        fallback.append(crisp(extra_ctx))
    if region:
        fallback.append(f"{region} news {year}")
    return fallback[:6]


def _synthesize_event_briefing(ctx, snippets: list[str], stimulus: dict, provider: str | None, model: str | None) -> str:
    """Distil raw search snippets into a tight, neutral 3-5 bullet briefing that
    makes adjacent connections explicit. Falls back to joining the raw snippets."""
    from .provider import get_llm_response
    from .cost_tracker import annotate

    if not snippets:
        return ""

    raw_context = "\n".join(snippets[:10])
    event_text = (stimulus.get("text") or "").strip()
    domain = ctx.manifest.description or ctx.manifest.name

    prompt = (
        f"You are an analyst for this domain: {domain}. Given the following raw web-search snippets and the event below, "
        "write a concise EVENT BACKGROUND BRIEFING of 3-5 bullet points.\n"
        "Rules:\n"
        "- Surface connections between the event and adjacent issues (ongoing disputes, "
        "actor contradictions, live controversies)\n"
        "- Be factual and neutral — no editorialising\n"
        "- Make implicit connections explicit\n"
        "- Each bullet: one clear sentence, max 25 words\n"
        "- Total output: under 200 words\n\n"
        f"Event: {event_text}\n\n"
        f"Search results:\n{raw_context}\n\n"
        "Respond ONLY with the bullet list (no preamble, no JSON)."
    )

    try:
        with annotate(phase="event_context", agent_id=None):
            result = get_llm_response(prompt, system="", temperature=0.2, provider=provider, model=model)
        result = result.strip()
        if result:
            return result
    except Exception:
        pass

    # Raw-snippet fallback
    return "\n".join(snippets[:5])


def fetch_event_context(ctx, stimulus: dict) -> dict:
    """Fetch a shared EVENT BACKGROUND BRIEFING for a simulation.

    Steps:
      1. LLM expands the stimulus into 4-6 background research queries.
      2. Queries are run through the web_search() provider chain.
      3. LLM synthesises the deduped results into a briefing.

    Each step has a safe fallback so the simulation never blocks on failure.

    Returns:
      {
        "briefing": str,           # the shared briefing injected into all agent prompts
        "sources": list[dict],     # [{source, url, date, title}] deduped
        "queries": list[str],      # the queries used
        "raw_headlines": list[dict],
        "retrieved": bool,
      }
    """
    event_provider = os.getenv("CASCADE_EVENT_LLM_PROVIDER", "").strip() or None
    event_model = os.getenv("CASCADE_EVENT_LLM_MODEL", "").strip() or None
    locale = ctx.manifest.search.locale

    result: dict[str, Any] = {
        "briefing": "",
        "sources": [],
        "queries": [],
        "raw_headlines": [],
        "retrieved": False,
    }

    # Step 1: expand queries
    queries = _build_event_queries(ctx, stimulus, event_provider, event_model)
    result["queries"] = queries

    # Step 2: search + dedupe
    snippets: list[str] = []
    seen_urls: set[str] = set()

    for q in queries:
        try:
            for r in web_search(q, max_results=3, locale=locale):
                if not r.get("snippet") or r.get("source") == "error":
                    continue
                date_tag = f" [{r['date'][:10]}]" if r.get("date") else ""
                snippets.append(f"[{r['source']}{date_tag}] {r['snippet'][:250]}")
                result["raw_headlines"].append({
                    "query": q,
                    "title": r.get("title", ""),
                    "snippet": r.get("snippet", ""),
                    "url": r.get("url", ""),
                    "date": r.get("date", ""),
                })
                url = r.get("url", "")
                if url and url not in seen_urls:
                    result["sources"].append({
                        "source": r.get("source", ""),
                        "url": url,
                        "date": (r.get("date") or "")[:10],
                        "title": r.get("title", "")[:160],
                    })
                    seen_urls.add(url)
        except Exception:
            continue

    # Cap sources
    result["sources"] = result["sources"][:6]
    result["retrieved"] = bool(snippets)

    # Step 3: synthesise briefing
    if snippets:
        result["briefing"] = _synthesize_event_briefing(ctx, snippets, stimulus, event_provider, event_model)

    return result


def search_agent_context(ctx, agent_name: str, agent_type: str, stimulus_text: str) -> str:
    """Backwards-compatible wrapper: returns only the text block. Prefer
    `search_agent_context_with_sources()` for callers that want citation URLs."""
    text, _sources = search_agent_context_with_sources(ctx, agent_name, agent_type, stimulus_text)
    return text


def search_agent_context_with_sources(
    ctx, agent_name: str, agent_type: str, stimulus_text: str,
) -> tuple[str, list[dict]]:
    """Per-agent grounding search: "what has THIS specific entity said recently?"

    Query shapes come from the vertical manifest's ``search.query_templates``
    ({agent_type: template}), rendered with {name}, {region}, {stim}, {year};
    types without a template use a generic name+region+stimulus query. Also
    returns the deduped source list so the report can render a per-agent
    Sources footnote — turns "trust me" into "verify me".
    """
    year = _dt.date.today().year
    name = (agent_name or "").strip()
    stim = crisp(stimulus_text)
    region = ctx.manifest.search.region_qualifier
    locale = ctx.manifest.search.locale
    reg = region_qualifier(name, region)

    template = ctx.manifest.search.query_templates.get(agent_type, "")
    queries: list[str] = []
    if template:
        try:
            queries.append(template.format(name=name, region=region, stim=stim, year=year))
        except (KeyError, IndexError):
            pass
    if not queries:
        queries.append(f"{name} {reg}{stim}")
    queries.append(f"{name} {reg}statement news {year}")

    snippets: list[str] = []
    sources: list[dict] = []
    seen_urls: set[str] = set()

    for q in queries[:2]:
        for r in web_search(q, max_results=3, locale=locale):
            if not r.get("snippet") or r["source"] == "error":
                continue
            date_tag = f" [{r['date'][:10]}]" if r.get("date") else ""
            snippets.append(f"[{r['source']}{date_tag}] {r['snippet'][:250]}")
            url = r.get("url", "")
            if url and url not in seen_urls:
                sources.append({
                    "source": r.get("source", ""),
                    "url": url,
                    "date": (r.get("date") or "")[:10],
                    "title": r.get("title", "")[:160],
                })
                seen_urls.add(url)

    # For named search-enabled entities, also pull their Wikipedia article intro.
    if agent_name and ctx.type_config(agent_type).search_enabled:
        extract = _wiki_extract(agent_name)
        if extract:
            snippets.append(f"[Wikipedia: {agent_name}] {extract[:300]}")
            wiki_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(agent_name.replace(' ', '_'))}"
            if wiki_url not in seen_urls:
                sources.append({
                    "source": "Wikipedia",
                    "url": wiki_url,
                    "date": "",
                    "title": agent_name,
                })

    return "\n".join(snippets[:4]), sources[:4]
