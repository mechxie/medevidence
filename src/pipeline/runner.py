"""
MedEvidence
src/pipeline/runner.py

Full pipeline orchestrator.

Runs the complete evidence intelligence pipeline:
  1. Decompose product question into search queries
  2. Search PubMed for each query
  3. Deduplicate papers across queries
  4. Extract structured evidence from each paper
  5. Save results for synthesis in Step 3

Author: S Xie
"""

import json
import re
import yaml
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.core.model_client import load_config, get_client
from src.search.pubmed_client import search_papers, deduplicate_papers
from src.pipeline.decomposer import decompose_question
from src.pipeline.extractor import extract_all_papers, save_extractions

console = Console()


# ── Question Slug ─────────────────────────────────────────────────────────────

def make_slug(question: str) -> str:
    """
    Creates a short filesystem-safe slug from a question.
    Used for naming output files.
    """
    slug = question.lower()
    slug = re.sub(r"[^a-z0-9\s]", "", slug)
    slug = re.sub(r"\s+", "_", slug.strip())
    return slug[:50]


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(
    product_question: str,
    config: dict,
    evidence_depth: str = None,
) -> dict:
    """
    Runs the full MedEvidence pipeline for a product question.

    Args:
        product_question: The PM's clinical product question
        config:           Config dict from config.yaml
        evidence_depth:   quick / standard / deep (overrides config)

    Returns:
        Pipeline result dict containing:
          - question metadata
          - decomposition result
          - papers retrieved
          - evidence records
          - file paths for downstream synthesis
    """
    start_time = datetime.now()
    depth = evidence_depth or config["pipeline"]["default_depth"]
    depth_config = config["pipeline"]["evidence_depth"][depth]

    slug = make_slug(product_question)
    extracted_dir = Path(config["paths"]["extracted"])
    briefs_dir = Path(config["paths"]["briefs"])

    # ── Header ──
    console.print("\n[bold green]" + "=" * 60)
    console.print(" MedEvidence — Clinical Evidence Intelligence")
    console.print("[bold green]""=" * 60 + "[/bold green]")
    console.print(f"\n  [cyan]Question:[/cyan] {product_question}")
    console.print(f"  [cyan]Depth:[/cyan]    {depth}")
    console.print(
        f"  [cyan]Plan:[/cyan]     "
        f"{depth_config['queries']} queries × "
        f"{depth_config['papers_per_query']} papers\n"
    )

    # ── Step 1: Decompose ──
    console.print("[bold]Step 1 of 3 — Decomposing question[/bold]")
    decomposition = decompose_question(
        product_question=product_question,
        config=config,
        max_queries=depth_config["queries"],
    )

    # ── Step 2: Search PubMed ──
    console.print("\n[bold]Step 2 of 3 — Searching PubMed[/bold]")

    # Override papers per query from depth config
    search_config = config.copy()
    search_config["pubmed"] = config["pubmed"].copy()
    search_config["pubmed"]["max_results_per_query"] = (
        depth_config["papers_per_query"]
    )

    all_papers = []
    for i, search_query in enumerate(decomposition.queries, 1):
        console.print(
            f"\n  Query {i}/{len(decomposition.queries)}: "
            f"[cyan]{search_query.dimension}[/cyan]"
        )
        papers = search_papers(
            query=search_query.query,
            config=search_config,
        )
        all_papers.extend(papers)

    # Deduplicate
    unique_papers = deduplicate_papers(all_papers)
    console.print(
        f"\n  [green]Total unique papers: {len(unique_papers)} "
        f"(from {len(all_papers)} retrieved)[/green]"
    )

    if not unique_papers:
        console.print(
            "[red]No papers retrieved. "
            "Check your PubMed queries and internet connection.[/red]"
        )
        return {}

    # ── Step 3: Extract Evidence ──
    console.print("\n[bold]Step 3 of 3 — Extracting evidence[/bold]")
    records = extract_all_papers(
        papers=unique_papers,
        product_question=product_question,
        config=config,
    )

    # Save extractions
    extractions_path = save_extractions(
        records=records,
        output_path=extracted_dir,
        question_slug=slug,
    )

    # ── Save Pipeline Metadata ──
    elapsed = (datetime.now() - start_time).seconds
    metadata = {
        "question": product_question,
        "slug": slug,
        "domain": decomposition.domain,
        "evidence_depth": depth,
        "model_provider": config["model"]["provider"],
        "timestamp": start_time.isoformat(),
        "elapsed_seconds": elapsed,
        "queries_generated": len(decomposition.queries),
        "papers_retrieved": len(all_papers),
        "papers_unique": len(unique_papers),
        "papers_extracted": len(records),
        "extractions_path": str(extractions_path),
        "queries": [
            {
                "query": q.query,
                "dimension": q.dimension,
                "rationale": q.rationale,
            }
            for q in decomposition.queries
        ],
    }

    metadata_path = briefs_dir / f"{slug}_metadata.json"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # ── Summary ──
    _print_pipeline_summary(metadata, records)

    return {
        "metadata": metadata,
        "decomposition": decomposition,
        "papers": unique_papers,
        "records": records,
        "extractions_path": extractions_path,
        "metadata_path": metadata_path,
        "slug": slug,
    }


# ── Summary Display ───────────────────────────────────────────────────────────

def _print_pipeline_summary(metadata: dict, records: list) -> None:
    """Prints a clean pipeline summary table."""

    console.print(f"\n[bold green]{'=' * 60}[/bold green]")
    console.print("[bold green] Pipeline Complete[/bold green]")
    console.print(f"[bold green]{'=' * 60}[/bold green]\n")

    # Stats table
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold", width=30)
    table.add_column("Value", width=20)

    table.add_row("Model provider", metadata["model_provider"])
    table.add_row("Evidence depth", metadata["evidence_depth"])
    table.add_row("Queries generated", str(metadata["queries_generated"]))
    table.add_row("Papers retrieved", str(metadata["papers_retrieved"]))
    table.add_row("Unique papers", str(metadata["papers_unique"]))
    table.add_row("Papers extracted", str(metadata["papers_extracted"]))
    table.add_row("Time elapsed", f"{metadata['elapsed_seconds']}s")

    console.print(table)

    # Evidence level breakdown
    if records:
        level_counts = {}
        study_counts = {}
        adoption_support = 0
        relevance_scores = []

        for r in records:
            if r.extraction_success:
                level = r.evidence_level or "unknown"
                level_counts[level] = level_counts.get(level, 0) + 1

                study = r.study_type or "unknown"
                study_counts[study] = study_counts.get(study, 0) + 1

                if r.supports_adoption is True:
                    adoption_support += 1

                if r.clinical_relevance_score:
                    relevance_scores.append(r.clinical_relevance_score)

        console.print("\n[bold cyan]Evidence Level Breakdown[/bold cyan]")
        for level, count in sorted(level_counts.items()):
            bar = "█" * count
            console.print(f"  {level:<12} {bar} ({count})")

        if relevance_scores:
            avg_relevance = sum(relevance_scores) / len(relevance_scores)
            console.print(
                f"\n  [bold]Avg clinical relevance:[/bold] "
                f"{avg_relevance:.1f}/10"
            )

        console.print(
            f"  [bold]Papers supporting adoption:[/bold] "
            f"{adoption_support}/{len(records)}"
        )

    console.print(
        f"\n  [bold]Extractions saved:[/bold] "
        f"{metadata['extractions_path']}"
    )
    console.print(
        f"  [bold]Ready for synthesis[/bold] — "
        f"run Step 3 synthesiser next\n"
    )


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()

    question = (
        "What is the evidence for AI-assisted surgical planning "
        "in total knee replacement?"
    )

    result = run_pipeline(
        product_question=question,
        config=config,
        evidence_depth="standard",
    )