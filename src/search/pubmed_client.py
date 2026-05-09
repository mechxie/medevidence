"""
MedEvidence
src/search/pubmed_client.py

PubMed API integration using NCBI E-utilities.
Free, no API key required (email recommended by NCBI policy).

Fetches paper abstracts for a given search query and returns
structured paper records ready for LLM extraction.

Author: S Xie
"""

import json
import time
import hashlib
import yaml
import httpx
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from rich.console import Console

console = Console()

# NCBI E-utilities base URL
NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


# ── Paper Schema ──────────────────────────────────────────────────────────────

@dataclass
class Paper:
    """
    Structured representation of a PubMed paper.
    This is the unit of data that flows through the pipeline.
    """
    pubmed_id: str
    title: str
    abstract: str
    authors: list
    journal: str
    year: Optional[int]
    doi: Optional[str]
    query_source: str           # which sub-query retrieved this paper
    full_text: str              # title + abstract combined for LLM input


# ── Config Loader ─────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Cache Utilities ───────────────────────────────────────────────────────────

def _cache_key(query: str, max_results: int) -> str:
    """Generates a cache filename from query + params."""
    content = f"{query}_{max_results}"
    return hashlib.md5(content.encode()).hexdigest()[:12]


def _load_cache(cache_dir: Path, cache_key: str) -> Optional[list]:
    """Loads cached search results if available."""
    cache_file = cache_dir / f"{cache_key}.json"
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            data = json.load(f)
        return [Paper(**p) for p in data]
    return None


def _save_cache(cache_dir: Path, cache_key: str, papers: list) -> None:
    """Saves search results to cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in papers], f, indent=2)


# ── PubMed Search ─────────────────────────────────────────────────────────────

def search_pubmed_ids(
    query: str,
    max_results: int,
    email: str,
) -> list:
    """
    Step 1: Search PubMed for a query and return a list of PubMed IDs.
    Uses the esearch endpoint.
    """
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "tool": "medevidence",
        "email": email,
    }

    try:
        response = httpx.get(
            f"{NCBI_BASE}/esearch.fcgi",
            params=params,
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        ids = data.get("esearchresult", {}).get("idlist", [])
        return ids

    except Exception as e:
        console.print(f"[red]PubMed search error: {e}[/red]")
        return []


def fetch_paper_details(
    pubmed_ids: list,
    email: str,
    query_source: str,
) -> list:
    """
    Step 2: Fetch full paper details (title, abstract, metadata)
    for a list of PubMed IDs.
    Uses the efetch endpoint with XML parsing.
    """
    if not pubmed_ids:
        return []

    params = {
        "db": "pubmed",
        "id": ",".join(pubmed_ids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool": "medevidence",
        "email": email,
    }

    try:
        response = httpx.get(
            f"{NCBI_BASE}/efetch.fcgi",
            params=params,
            timeout=30.0,
        )
        response.raise_for_status()
        papers = _parse_pubmed_xml(response.text, query_source)
        return papers

    except Exception as e:
        console.print(f"[red]PubMed fetch error: {e}[/red]")
        return []


def _parse_pubmed_xml(xml_text: str, query_source: str) -> list:
    """
    Parses PubMed XML response into Paper objects.
    Uses Python's built-in xml.etree for zero extra dependencies.
    """
    import xml.etree.ElementTree as ET

    papers = []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        console.print(f"[red]XML parse error: {e}[/red]")
        return []

    for article in root.findall(".//PubmedArticle"):
        try:
            # PubMed ID
            pmid_el = article.find(".//PMID")
            pubmed_id = pmid_el.text if pmid_el is not None else "unknown"

            # Title
            title_el = article.find(".//ArticleTitle")
            title = (
                "".join(title_el.itertext())
                if title_el is not None else ""
            )

            # Abstract — handle structured abstracts with multiple sections
            abstract_texts = []
            for abstract_text in article.findall(".//AbstractText"):
                label = abstract_text.get("Label", "")
                text = "".join(abstract_text.itertext())
                if label:
                    abstract_texts.append(f"{label}: {text}")
                else:
                    abstract_texts.append(text)
            abstract = " ".join(abstract_texts)

            # Skip papers with no abstract — not useful for extraction
            if not abstract.strip():
                continue

            # Authors
            authors = []
            for author in article.findall(".//Author"):
                last = author.findtext("LastName", "")
                fore = author.findtext("ForeName", "")
                if last:
                    authors.append(f"{last} {fore}".strip())

            # Journal
            journal_el = article.find(".//Journal/Title")
            journal = journal_el.text if journal_el is not None else ""

            # Year
            year = None
            year_el = article.find(".//PubDate/Year")
            if year_el is not None:
                try:
                    year = int(year_el.text)
                except ValueError:
                    pass

            # DOI
            doi = None
            for id_el in article.findall(".//ArticleId"):
                if id_el.get("IdType") == "doi":
                    doi = id_el.text
                    break

            # Combined full text for LLM
            full_text = f"Title: {title}\n\nAbstract: {abstract}"

            papers.append(Paper(
                pubmed_id=pubmed_id,
                title=title,
                abstract=abstract,
                authors=authors[:5],        # cap at 5 authors
                journal=journal,
                year=year,
                doi=doi,
                query_source=query_source,
                full_text=full_text,
            ))

        except Exception as e:
            console.print(f"[yellow]Warning — skipped paper: {e}[/yellow]")
            continue

    return papers


# ── Main Search Function ──────────────────────────────────────────────────────
def sanitise_query(query: str) -> str:
    """
    Sanitises a PubMed query to prevent overly strict
    MeSH-only searches that return zero results.

    Removes field tags like [Mesh], [Title], [Abstract]
    and Boolean operators that cause empty result sets
    when used incorrectly.
    """
    import re

    # Remove MeSH and field tags — e.g. [Mesh], [Title/Abstract]
    query = re.sub(r'\[[\w\s/]+\]', '', query)

    # Remove parentheses
    query = re.sub(r'[()]', '', query)

    # Replace AND/OR/NOT with spaces
    query = re.sub(r'\b(AND|OR|NOT)\b', ' ', query)

    # Collapse multiple spaces
    query = re.sub(r'\s+', ' ', query).strip()

    return query


def search_papers(
    query: str,
    config: dict,
    use_cache: bool = True,
) -> list:
    """
    Main entry point for paper search.

    Searches PubMed for a query, fetches paper details,
    and returns a list of Paper objects.

    Caches results locally to avoid repeated API calls
    during development and debugging.

    Args:
        query:      Search query string
        config:     Config dict from config.yaml
        use_cache:  Whether to use cached results

    Returns:
        List of Paper objects
    """
    max_results = config["pubmed"]["max_results_per_query"]
    email = config["pubmed"]["email"]
    cache_dir = Path(config["paths"]["searches"])
    should_cache = config["pipeline"]["cache_searches"] and use_cache

    # Sanitise query to prevent MeSH-only failures
    query = sanitise_query(query)

    # Check cache first
    if should_cache:
        key = _cache_key(query, max_results)
        cached = _load_cache(cache_dir, key)
        if cached:
            console.print(
                f"[dim]  Cache hit: {len(cached)} papers "
                f"for '{query[:50]}...'[/dim]"
                if len(query) > 50
                else f"[dim]  Cache hit: {len(cached)} papers "
                f"for '{query}'[/dim]"
            )
            return cached

    # Search PubMed
    console.print(f"[dim]  Searching PubMed: '{query[:60]}'[/dim]")

    pubmed_ids = search_pubmed_ids(query, max_results, email)

    if not pubmed_ids:
        console.print(f"[yellow]  No results for: {query}[/yellow]")
        return []

    # Small delay to respect NCBI rate limits (max 3 requests/second)
    time.sleep(0.4)

    # Fetch paper details
    papers = fetch_paper_details(pubmed_ids, email, query_source=query)

    console.print(
        f"[dim]  Retrieved {len(papers)} papers "
        f"with abstracts[/dim]"
    )

    # Save to cache
    if should_cache and papers:
        key = _cache_key(query, max_results)
        _save_cache(cache_dir, key, papers)

    return papers


def deduplicate_papers(papers: list) -> list:
    """
    Removes duplicate papers across multiple queries.
    Deduplicates by PubMed ID — keeps first occurrence.
    """
    seen_ids = set()
    unique = []
    for paper in papers:
        if paper.pubmed_id not in seen_ids:
            seen_ids.add(paper.pubmed_id)
            unique.append(paper)
    return unique


# ── Test Function ─────────────────────────────────────────────────────────────

def test_pubmed_connection(config: dict) -> bool:
    """
    Tests PubMed API connection with a simple query.

    Usage:
        python src/search/pubmed_client.py
    """
    console.print("\n[bold cyan]MedEvidence — PubMed Connection Test[/bold cyan]")

    test_query = "artificial intelligence total knee replacement"
    console.print(f"[cyan]Test query:[/cyan] {test_query}")

    papers = search_papers(
        query=test_query,
        config=config,
        use_cache=False,
    )

    if papers:
        console.print(
            f"[bold green]PubMed test passed — "
            f"{len(papers)} papers retrieved[/bold green]"
        )
        console.print(f"\n[bold]First result:[/bold]")
        console.print(f"  Title:   {papers[0].title[:80]}...")
        console.print(f"  Journal: {papers[0].journal}")
        console.print(f"  Year:    {papers[0].year}")
        console.print(f"  PMID:    {papers[0].pubmed_id}\n")
        return True
    else:
        console.print("[bold red]PubMed test failed — no papers returned[/bold red]\n")
        return False


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    test_pubmed_connection(config)