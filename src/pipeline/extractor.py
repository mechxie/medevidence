"""
MedEvidence
src/pipeline/extractor.py

Extracts structured evidence fields from each paper abstract
using an LLM. Produces a structured evidence record per paper.

Author: S Xie
"""

import json
import re
import yaml
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from rich.console import Console
from rich.progress import track
from src.core.model_client import get_client, load_config

console = Console()


# ── Evidence Record Schema ────────────────────────────────────────────────────

@dataclass
class EvidenceRecord:
    """
    Structured evidence extracted from a single paper.
    This is the atomic unit of the evidence database.
    """
    # Paper identity
    pubmed_id: str
    title: str
    year: Optional[int]
    journal: str
    query_source: str

    # Evidence classification
    study_type: Optional[str]
    evidence_level: Optional[str]
    sample_size: Optional[int]
    population: Optional[str]

    # Intervention
    intervention: Optional[str]
    comparator: Optional[str]

    # Findings
    key_finding: Optional[str]
    effect_size: Optional[str]
    clinical_relevance_score: Optional[int]
    limitation: Optional[str]

    # Product intelligence
    product_signal: Optional[str]
    supports_adoption: Optional[bool]

    # Extraction metadata
    extraction_success: bool
    extraction_error: Optional[str]


# ── Prompt Loader ─────────────────────────────────────────────────────────────

def load_prompt(path: str = "prompts/extract_prompt.txt") -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ── JSON Parser ───────────────────────────────────────────────────────────────

def parse_json_response(raw: str) -> dict:
    """Robustly parses JSON from LLM response."""
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    matches = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    matches = re.findall(r"\{[\s\S]*\}", raw)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse JSON from LLM response")


# ── Single Paper Extractor ────────────────────────────────────────────────────

def extract_single_paper(
    paper,
    product_question: str,
    config: dict,
    client,
) -> EvidenceRecord:
    """
    Extracts structured evidence from a single paper.

    Args:
        paper:            Paper object from pubmed_client
        product_question: Original product question for context
        config:           Config dict
        client:           Initialised model client

    Returns:
        EvidenceRecord with extracted fields
    """
    system_prompt = load_prompt()

    user_message = f"""Extract structured evidence from this paper.
The evidence should be evaluated in the context of this product question:
"{product_question}"

PAPER:
{paper.full_text}

Return ONLY valid JSON."""

    try:
        raw_response = client.complete(system_prompt, user_message)
        data = parse_json_response(raw_response)

        return EvidenceRecord(
            # Paper identity
            pubmed_id=paper.pubmed_id,
            title=paper.title,
            year=paper.year,
            journal=paper.journal,
            query_source=paper.query_source,

            # Evidence classification
            study_type=data.get("study_type"),
            evidence_level=data.get("evidence_level"),
            sample_size=data.get("sample_size"),
            population=data.get("population"),

            # Intervention
            intervention=data.get("intervention"),
            comparator=data.get("comparator"),

            # Findings
            key_finding=data.get("key_finding"),
            effect_size=data.get("effect_size"),
            clinical_relevance_score=data.get("clinical_relevance_score"),
            limitation=data.get("limitation"),

            # Product intelligence
            product_signal=data.get("product_signal"),
            supports_adoption=data.get("supports_adoption"),

            # Metadata
            extraction_success=True,
            extraction_error=None,
        )

    except Exception as e:
        # Return a partial record on failure
        # Pipeline continues — never crash on single paper
        return EvidenceRecord(
            pubmed_id=paper.pubmed_id,
            title=paper.title,
            year=paper.year,
            journal=paper.journal,
            query_source=paper.query_source,
            study_type=None,
            evidence_level=None,
            sample_size=None,
            population=None,
            intervention=None,
            comparator=None,
            key_finding=None,
            effect_size=None,
            clinical_relevance_score=None,
            limitation=None,
            product_signal=None,
            supports_adoption=None,
            extraction_success=False,
            extraction_error=str(e),
        )


# ── Batch Extractor ───────────────────────────────────────────────────────────

def extract_all_papers(
    papers: list,
    product_question: str,
    config: dict,
) -> list:
    """
    Extracts structured evidence from all papers.

    Args:
        papers:           List of Paper objects
        product_question: Original product question
        config:           Config dict

    Returns:
        List of EvidenceRecord objects
    """
    if not papers:
        console.print("[yellow]No papers to extract.[/yellow]")
        return []

    console.print(
        f"\n[bold cyan]Extracting evidence from "
        f"{len(papers)} papers...[/bold cyan]"
    )

    # Initialise client once — reuse across all papers
    client = get_client(config)
    records = []
    failed = 0

    for paper in track(papers, description="  Extracting papers..."):
        record = extract_single_paper(
            paper=paper,
            product_question=product_question,
            config=config,
            client=client,
        )
        records.append(record)
        if not record.extraction_success:
            failed += 1

    # Summary
    successful = len(records) - failed
    console.print(
        f"[green]Extraction complete: "
        f"{successful}/{len(records)} successful[/green]"
    )
    if failed > 0:
        console.print(f"[yellow]Failed: {failed} papers[/yellow]")

    return records


def save_extractions(
    records: list,
    output_path: Path,
    question_slug: str,
) -> Path:
    """
    Saves extracted evidence records to JSON.

    Args:
        records:       List of EvidenceRecord objects
        output_path:   Directory to save to
        question_slug: Short identifier for the question

    Returns:
        Path to saved file
    """
    output_path.mkdir(parents=True, exist_ok=True)
    file_path = output_path / f"{question_slug}_extractions.json"

    data = [asdict(r) for r in records]
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    console.print(f"[dim]Extractions saved: {file_path}[/dim]")
    return file_path


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.search.pubmed_client import search_papers

    config = load_config()

    # Test with a single query
    test_question = (
        "What is the evidence for AI-assisted surgical planning "
        "in total knee replacement?"
    )
    test_query = "artificial intelligence total knee replacement planning"

    console.print("\n[bold cyan]Testing paper extractor...[/bold cyan]")
    papers = search_papers(test_query, config)

    if papers:
        # Test extraction on first 3 papers only
        test_papers = papers[:3]
        records = extract_all_papers(test_papers, test_question, config)

        console.print("\n[bold]Sample extraction result:[/bold]")
        if records:
            r = records[0]
            console.print(f"  Title:      {r.title[:60]}...")
            console.print(f"  Study type: {r.study_type}")
            console.print(f"  Evidence:   {r.evidence_level}")
            console.print(f"  Finding:    {r.key_finding}")
            console.print(f"  Signal:     {r.product_signal}")
    else:
        console.print("[red]No papers retrieved for test.[/red]")