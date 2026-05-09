"""
MedEvidence
src/pipeline/synthesiser.py

Synthesises structured evidence records into a
PM-ready clinical evidence brief.

Takes all extracted evidence records from Step 2
and produces:
  - Structured JSON evidence brief
  - Human-readable markdown report
  - Key findings with confidence ratings
  - Evidence gaps framed as product opportunities
  - Recommended next steps for product team

Author: S Xie
"""

import json
import re
import yaml
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from src.core.model_client import get_client, load_config

console = Console()


# ── Evidence Brief Schema ─────────────────────────────────────────────────────

@dataclass
class KeyFinding:
    finding: str
    supporting_papers: int
    confidence: str             # high / moderate / low


@dataclass
class ContestedFinding:
    topic: str
    positions: list


@dataclass
class EvidenceGap:
    gap: str
    product_opportunity: str


@dataclass
class KeyPaper:
    pubmed_id: str
    title: str
    reason: str


@dataclass
class EvidenceBrief:
    """
    Complete structured evidence brief.
    This is the final output of the MedEvidence pipeline.
    """
    # Question metadata
    product_question: str
    domain: str
    generated_at: str
    model_provider: str

    # Evidence base
    total_papers_reviewed: int
    papers_by_evidence_level: dict
    papers_by_study_type: dict

    # Synthesis
    executive_summary: str
    evidence_strength: str          # strong / moderate / weak / insufficient
    evidence_strength_rationale: str
    adoption_signal: str            # strong / moderate / weak / mixed

    # Findings
    key_findings: list              # list of KeyFinding
    contested_findings: list        # list of ContestedFinding
    evidence_gaps: list             # list of EvidenceGap

    # Actions
    recommended_next_steps: list
    key_papers: list                # list of KeyPaper

    # Stats
    avg_clinical_relevance: float
    papers_supporting_adoption: int
    papers_against_adoption: int


# ── Prompt Loader ─────────────────────────────────────────────────────────────

def load_prompt(path: str = "prompts/synthesise_prompt.txt") -> str:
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

    raise ValueError("Could not parse JSON from synthesis response")


# ── Evidence Record Loader ────────────────────────────────────────────────────

def load_extractions(extractions_path: str) -> list:
    """
    Loads extracted evidence records from JSON file.
    Filters to successful extractions only.
    """
    with open(extractions_path, encoding="utf-8") as f:
        data = json.load(f)

    # Filter to successful extractions with content
    records = [
        r for r in data
        if r.get("extraction_success")
        and r.get("key_finding")
    ]

    console.print(
        f"[dim]Loaded {len(records)} valid evidence records "
        f"from {len(data)} total[/dim]"
    )
    return records


# ── Context Builder ───────────────────────────────────────────────────────────

def build_synthesis_context(
    records: list,
    min_relevance: int = 5,
    max_papers: int = 20,
) -> str:
    """
    Builds the synthesis context string from evidence records.

    Filters by minimum relevance score and caps at max_papers
    to stay within LLM context limits.

    Sorts by clinical relevance score descending so the most
    relevant papers are always included within the cap.
    """
    # Filter by minimum relevance
    filtered = [
        r for r in records
        if (r.get("clinical_relevance_score") or 0) >= min_relevance
    ]

    if not filtered:
        # Relax filter if too strict
        filtered = records
        console.print(
            "[yellow]Relevance filter relaxed — "
            "using all available records[/yellow]"
        )

    # Sort by relevance descending
    filtered.sort(
        key=lambda r: r.get("clinical_relevance_score") or 0,
        reverse=True,
    )

    # Cap at max_papers
    selected = filtered[:max_papers]

    console.print(
        f"[dim]Synthesis context: {len(selected)} papers selected "
        f"(from {len(records)} extracted, "
        f"min relevance={min_relevance})[/dim]"
    )

    # Build context string
    lines = []
    for i, r in enumerate(selected, 1):
        lines.append(f"PAPER {i}")
        lines.append(f"  PMID:         {r.get('pubmed_id', 'unknown')}")
        lines.append(f"  Title:        {r.get('title', '')[:100]}")
        lines.append(f"  Year:         {r.get('year', 'unknown')}")
        lines.append(f"  Journal:      {r.get('journal', '')[:60]}")
        lines.append(f"  Study type:   {r.get('study_type', 'unknown')}")
        lines.append(f"  Evidence level: {r.get('evidence_level', 'unknown')}")
        lines.append(f"  Sample size:  {r.get('sample_size', 'not stated')}")
        lines.append(f"  Population:   {r.get('population', 'not stated')}")
        lines.append(f"  Intervention: {r.get('intervention', 'not stated')}")
        lines.append(f"  Comparator:   {r.get('comparator', 'none')}")
        lines.append(f"  Key finding:  {r.get('key_finding', '')}")
        lines.append(f"  Effect size:  {r.get('effect_size', 'not stated')}")
        lines.append(f"  Limitation:   {r.get('limitation', '')}")
        lines.append(f"  Product signal: {r.get('product_signal', '')}")
        lines.append(
            f"  Supports adoption: {r.get('supports_adoption', 'unclear')}"
        )
        lines.append(
            f"  Relevance score: {r.get('clinical_relevance_score', 'N/A')}/10"
        )
        lines.append("")

    return "\n".join(lines)


# ── Compute Stats ─────────────────────────────────────────────────────────────

def compute_evidence_stats(records: list) -> dict:
    """
    Computes aggregate statistics across all evidence records.
    Used for the brief header and display.
    """
    level_counts = {}
    study_counts = {}
    relevance_scores = []
    supporting = 0
    against = 0

    for r in records:
        # Evidence level
        level = r.get("evidence_level") or "unknown"
        level_counts[level] = level_counts.get(level, 0) + 1

        # Study type
        study = r.get("study_type") or "unknown"
        study_counts[study] = study_counts.get(study, 0) + 1

        # Relevance
        score = r.get("clinical_relevance_score")
        if score is not None:
            relevance_scores.append(score)

        # Adoption signal
        adoption = r.get("supports_adoption")
        if adoption is True:
            supporting += 1
        elif adoption is False:
            against += 1

    avg_relevance = (
        sum(relevance_scores) / len(relevance_scores)
        if relevance_scores else 0.0
    )

    return {
        "level_counts": level_counts,
        "study_counts": study_counts,
        "avg_relevance": avg_relevance,
        "supporting": supporting,
        "against": against,
    }


# ── Core Synthesiser ──────────────────────────────────────────────────────────

def synthesise(
    product_question: str,
    records: list,
    config: dict,
    domain: str = "healthcare AI",
) -> EvidenceBrief:
    """
    Core synthesis function.

    Takes all evidence records and produces a structured
    evidence brief using the LLM.

    Args:
        product_question: Original PM product question
        records:          List of extracted evidence record dicts
        config:           Config dict
        domain:           Clinical domain for context

    Returns:
        EvidenceBrief dataclass
    """
    console.print(
        "\n[bold cyan]Synthesising evidence brief...[/bold cyan]"
    )

    # Build context
    context = build_synthesis_context(records)
    stats = compute_evidence_stats(records)

    # Build synthesis prompt
    system_prompt = load_prompt()
    user_message = f"""Synthesise the following clinical evidence into a
product intelligence brief.

PRODUCT QUESTION:
{product_question}

CLINICAL DOMAIN:
{domain}

EVIDENCE BASE ({len(records)} papers):
{context}

Return ONLY valid JSON — no commentary, no markdown."""

    # Call LLM
    client = get_client(config)
    console.print(
        f"[dim]Calling {client.provider_name()} for synthesis...[/dim]"
    )

    raw_response = client.complete(system_prompt, user_message)

    # Parse response
    try:
        data = parse_json_response(raw_response)
    except ValueError as e:
        console.print(f"[red]Synthesis parse error: {e}[/red]")
        console.print("[yellow]Generating fallback brief...[/yellow]")
        data = _fallback_brief(product_question, records, stats)

    # Build EvidenceBrief
    key_findings = [
        KeyFinding(
            finding=f.get("finding", ""),
            supporting_papers=f.get("supporting_papers", 0),
            confidence=f.get("confidence", "low"),
        )
        for f in data.get("key_findings", [])
    ]

    contested = [
        ContestedFinding(
            topic=c.get("topic", ""),
            positions=c.get("positions", []),
        )
        for c in data.get("contested_findings", [])
    ]

    gaps = [
        EvidenceGap(
            gap=g.get("gap", ""),
            product_opportunity=g.get("product_opportunity", ""),
        )
        for g in data.get("evidence_gaps", [])
    ]

    key_papers = [
        KeyPaper(
            pubmed_id=p.get("pubmed_id", ""),
            title=p.get("title", ""),
            reason=p.get("reason", ""),
        )
        for p in data.get("key_papers", [])
    ]

    brief = EvidenceBrief(
        product_question=product_question,
        domain=domain,
        generated_at=datetime.now().isoformat(),
        model_provider=config["model"]["provider"],
        total_papers_reviewed=len(records),
        papers_by_evidence_level=stats["level_counts"],
        papers_by_study_type=stats["study_counts"],
        executive_summary=data.get("executive_summary", ""),
        evidence_strength=data.get("evidence_strength", "insufficient"),
        evidence_strength_rationale=data.get(
            "evidence_strength_rationale", ""
        ),
        adoption_signal=data.get("adoption_signal", "mixed"),
        key_findings=key_findings,
        contested_findings=contested,
        evidence_gaps=gaps,
        recommended_next_steps=data.get("recommended_next_steps", []),
        key_papers=key_papers,
        avg_clinical_relevance=stats["avg_relevance"],
        papers_supporting_adoption=stats["supporting"],
        papers_against_adoption=stats["against"],
    )

    console.print("[bold green]Synthesis complete.[/bold green]")
    return brief


def _fallback_brief(
    product_question: str,
    records: list,
    stats: dict,
) -> dict:
    """
    Generates a minimal fallback brief if LLM synthesis fails.
    Ensures the pipeline always produces output.
    """
    findings = [
        r.get("key_finding", "")
        for r in records[:5]
        if r.get("key_finding")
    ]

    return {
        "executive_summary": (
            f"Evidence review identified {len(records)} papers. "
            f"Automated synthesis failed — manual review recommended."
        ),
        "evidence_strength": "insufficient",
        "evidence_strength_rationale": "Synthesis error — see raw extractions",
        "adoption_signal": "mixed",
        "key_findings": [
            {"finding": f, "supporting_papers": 1, "confidence": "low"}
            for f in findings
        ],
        "contested_findings": [],
        "evidence_gaps": [],
        "recommended_next_steps": ["Review raw extractions manually"],
        "key_papers": [],
    }


# ── Save Outputs ──────────────────────────────────────────────────────────────

def save_brief_json(
    brief: EvidenceBrief,
    output_dir: Path,
    slug: str,
) -> Path:
    """Saves the evidence brief as structured JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{slug}_brief.json"

    # Convert dataclass to dict recursively
    data = asdict(brief)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    console.print(f"[dim]Brief JSON saved: {file_path}[/dim]")
    return file_path


def save_brief_markdown(
    brief: EvidenceBrief,
    output_dir: Path,
    slug: str,
) -> Path:
    """
    Saves the evidence brief as a clean markdown report.
    This is the shareable PM document.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{slug}_brief.md"

    lines = []

    # Header
    lines.append("# Clinical Evidence Intelligence Brief")
    lines.append("")
    lines.append(f"**Question:** {brief.product_question}")
    lines.append(f"**Domain:** {brief.domain}")
    lines.append(
        f"**Generated:** "
        f"{brief.generated_at[:10]}"
    )
    lines.append(f"**Model:** {brief.model_provider}")
    lines.append(f"**Papers reviewed:** {brief.total_papers_reviewed}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Evidence strength banner
    strength_emoji = {
        "strong": "🟢",
        "moderate": "🟡",
        "weak": "🟠",
        "insufficient": "🔴",
    }
    emoji = strength_emoji.get(brief.evidence_strength, "⚪")
    lines.append(
        f"## {emoji} Evidence Strength: "
        f"{brief.evidence_strength.upper()}"
    )
    lines.append(f"*{brief.evidence_strength_rationale}*")
    lines.append("")

    # Adoption signal
    adoption_emoji = {
        "strong": "✅",
        "moderate": "🔶",
        "weak": "⚠️",
        "mixed": "↔️",
    }
    a_emoji = adoption_emoji.get(brief.adoption_signal, "❓")
    lines.append(
        f"**Adoption Signal:** {a_emoji} "
        f"{brief.adoption_signal.upper()}"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Executive summary
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(brief.executive_summary)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Evidence base
    lines.append("## Evidence Base")
    lines.append("")
    lines.append(
        f"| Metric | Value |"
    )
    lines.append("|---|---|")
    lines.append(
        f"| Total papers reviewed | {brief.total_papers_reviewed} |"
    )
    lines.append(
        f"| Papers supporting adoption | "
        f"{brief.papers_supporting_adoption} |"
    )
    lines.append(
        f"| Papers against adoption | "
        f"{brief.papers_against_adoption} |"
    )
    lines.append(
        f"| Avg clinical relevance | "
        f"{brief.avg_clinical_relevance:.1f}/10 |"
    )
    lines.append("")

    # Evidence by level
    if brief.papers_by_evidence_level:
        lines.append("**Evidence by Level:**")
        lines.append("")
        for level, count in sorted(
            brief.papers_by_evidence_level.items()
        ):
            lines.append(f"- {level}: {count} papers")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Key findings
    lines.append("## Key Findings")
    lines.append("")
    for i, finding in enumerate(brief.key_findings, 1):
        confidence_badge = {
            "high": "🟢",
            "moderate": "🟡",
            "low": "🟠",
        }.get(finding.confidence, "⚪")

        lines.append(
            f"### {i}. {finding.finding}"
        )
        lines.append(
            f"{confidence_badge} **Confidence:** {finding.confidence} "
            f"| **Supporting papers:** {finding.supporting_papers}"
        )
        lines.append("")

    lines.append("---")
    lines.append("")

    # Contested findings
    if brief.contested_findings:
        lines.append("## Contested Findings")
        lines.append("")
        for c in brief.contested_findings:
            lines.append(f"### {c.topic}")
            for position in c.positions:
                lines.append(f"- {position}")
            lines.append("")
        lines.append("---")
        lines.append("")

    # Evidence gaps and product opportunities
    if brief.evidence_gaps:
        lines.append("## Evidence Gaps — Product Opportunities")
        lines.append("")
        for i, gap in enumerate(brief.evidence_gaps, 1):
            lines.append(f"### Gap {i}: {gap.gap}")
            lines.append(
                f"**Product Opportunity:** {gap.product_opportunity}"
            )
            lines.append("")
        lines.append("---")
        lines.append("")

    # Recommended next steps
    if brief.recommended_next_steps:
        lines.append("## Recommended Next Steps for Product Team")
        lines.append("")
        for step in brief.recommended_next_steps:
            lines.append(f"- {step}")
        lines.append("")
        lines.append("---")
        lines.append("")

    # Key papers
    if brief.key_papers:
        lines.append("## Key Papers")
        lines.append("")
        for paper in brief.key_papers:
            lines.append(
                f"- **PMID {paper.pubmed_id}** — {paper.title[:80]}"
            )
            lines.append(f"  *{paper.reason}*")
            lines.append("")
        lines.append("---")
        lines.append("")

    # Footer
    lines.append(
        "*Generated by MedEvidence — "
        "Clinical Evidence Intelligence for Product Teams*"
    )
    lines.append(
        "*This brief is for product planning purposes only. "
        "Always consult qualified clinical experts before "
        "making clinical or regulatory decisions.*"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    console.print(f"[dim]Brief markdown saved: {file_path}[/dim]")
    return file_path


# ── Display ───────────────────────────────────────────────────────────────────

def display_brief(brief: EvidenceBrief) -> None:
    """Prints a rich summary of the evidence brief to console."""

    console.print(
        "\n[bold green]" + "=" * 60 + "[/bold green]"
    )
    console.print(
        "[bold green] Evidence Brief Complete[/bold green]"
    )
    console.print(
        "[bold green]" + "=" * 60 + "[/bold green]\n"
    )

    # Header panel
    console.print(Panel(
        f"[bold]{brief.product_question}[/bold]\n\n"
        f"[cyan]Evidence Strength:[/cyan] {brief.evidence_strength.upper()}\n"
        f"[cyan]Adoption Signal:[/cyan]   {brief.adoption_signal.upper()}\n"
        f"[cyan]Papers Reviewed:[/cyan]   {brief.total_papers_reviewed}\n"
        f"[cyan]Avg Relevance:[/cyan]     {brief.avg_clinical_relevance:.1f}/10",
        title="[bold cyan]MedEvidence Brief[/bold cyan]",
        border_style="cyan",
    ))

    # Executive summary
    console.print("\n[bold cyan]Executive Summary[/bold cyan]")
    console.print(brief.executive_summary)

    # Key findings
    if brief.key_findings:
        console.print("\n[bold cyan]Key Findings[/bold cyan]")
        for i, f in enumerate(brief.key_findings, 1):
            colour = {
                "high": "green",
                "moderate": "yellow",
                "low": "orange3",
            }.get(f.confidence, "white")
            console.print(
                f"  [bold]{i}.[/bold] {f.finding}"
            )
            console.print(
                f"     [{colour}]Confidence: {f.confidence}[/{colour}] "
                f"| Papers: {f.supporting_papers}"
            )

    # Evidence gaps
    if brief.evidence_gaps:
        console.print("\n[bold cyan]Evidence Gaps → Product Opportunities[/bold cyan]")
        for gap in brief.evidence_gaps:
            console.print(f"  [yellow]Gap:[/yellow] {gap.gap}")
            console.print(
                f"  [green]Opportunity:[/green] "
                f"{gap.product_opportunity}\n"
            )

    # Next steps
    if brief.recommended_next_steps:
        console.print(
            "\n[bold cyan]Recommended Next Steps[/bold cyan]"
        )
        for step in brief.recommended_next_steps:
            console.print(f"  → {step}")


# ── Full Synthesis Runner ─────────────────────────────────────────────────────

def run_synthesis(
    product_question: str,
    extractions_path: str,
    config: dict,
    domain: str = "healthcare AI",
    slug: str = None,
) -> EvidenceBrief:
    """
    Full synthesis runner.
    Loads extractions, synthesises, saves outputs, displays results.

    Args:
        product_question:  Original PM question
        extractions_path:  Path to extractions JSON from M2
        config:            Config dict
        domain:            Clinical domain
        slug:              File naming slug

    Returns:
        EvidenceBrief
    """
    briefs_dir = Path(config["paths"]["briefs"])

    if slug is None:
        import re as _re
        slug = _re.sub(r'\s+', '_', product_question.lower())[:50]
        slug = _re.sub(r'[^a-z0-9_]', '', slug)

    console.print(
        "\n[bold green]" + "=" * 60 + "[/bold green]"
    )
    console.print(
        "[bold green] MedEvidence — Synthesis Layer[/bold green]"
    )
    console.print(
        "[bold green]" + "=" * 60 + "[/bold green]"
    )
    console.print(
        f"\n  [cyan]Question:[/cyan] {product_question[:70]}"
    )
    console.print(
        f"  [cyan]Extractions:[/cyan] {extractions_path}\n"
    )

    # Load records
    records = load_extractions(extractions_path)

    if not records:
        console.print(
            "[red]No valid evidence records found. "
            "Run Step 2 pipeline first.[/red]"
        )
        return None

    # Synthesise
    brief = synthesise(
        product_question=product_question,
        records=records,
        config=config,
        domain=domain,
    )

    # Save outputs
    json_path = save_brief_json(brief, briefs_dir, slug)
    md_path = save_brief_markdown(brief, briefs_dir, slug)

    # Display
    display_brief(brief)

    console.print(f"\n  [bold]JSON brief:[/bold]     {json_path}")
    console.print(f"  [bold]Markdown brief:[/bold] {md_path}\n")

    return brief


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import glob

    config = load_config()

    # Find most recent extractions file
    extraction_files = sorted(
        glob.glob("data/extracted/*_extractions.json")
    )

    if not extraction_files:
        console.print(
            "[red]No extraction files found. "
            "Run the pipeline first:[/red]"
        )
        console.print("  python run_pipeline.py")
    else:
        latest = extraction_files[-1]
        console.print(f"[dim]Using extractions: {latest}[/dim]")

        question = (
            "What is the evidence for AI-assisted surgical planning "
            "in total knee replacement?"
        )

        run_synthesis(
            product_question=question,
            extractions_path=latest,
            config=config,
            domain="Orthopaedic Surgery / Surgical AI",
        )