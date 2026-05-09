"""
MedEvidence
src/pipeline/decomposer.py

Takes a product question and decomposes it into
targeted PubMed search queries using an LLM.

Each query targets a distinct evidence dimension:
efficacy / safety / benchmarks / adoption / comparative

Author: S Xie
"""

import json
import re
import yaml
from pathlib import Path
from dataclasses import dataclass
from rich.console import Console
from src.core.model_client import get_client, load_config

console = Console()


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class SearchQuery:
    """A single decomposed search query with context."""
    query: str
    dimension: str
    rationale: str


@dataclass
class DecompositionResult:
    """Full decomposition result for a product question."""
    product_question: str
    domain: str
    queries: list          # list of SearchQuery


# ── Prompt Loader ─────────────────────────────────────────────────────────────

def load_prompt(path: str = "prompts/decompose_prompt.txt") -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ── JSON Parser ───────────────────────────────────────────────────────────────

def parse_json_response(raw: str) -> dict:
    """
    Robustly parses JSON from LLM response.
    Handles markdown code blocks and extra commentary.
    """
    # Strategy 1 — direct parse
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2 — extract from code block
    matches = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    # Strategy 3 — find outermost braces
    matches = re.findall(r"\{[\s\S]*\}", raw)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not parse JSON from response: {raw[:200]}")


# ── Decomposer ────────────────────────────────────────────────────────────────

def decompose_question(
    product_question: str,
    config: dict,
    max_queries: int = None,
) -> DecompositionResult:
    """
    Decomposes a product question into targeted PubMed search queries.

    Args:
        product_question: The PM's clinical product question
        config:           Config dict from config.yaml
        max_queries:      Override max queries from config

    Returns:
        DecompositionResult with list of SearchQuery objects
    """
    max_q = max_queries or config["pubmed"]["max_queries"]
    system_prompt = load_prompt()

    user_message = f"""Decompose this product question into {max_q} targeted
PubMed search queries.

PRODUCT QUESTION:
{product_question}

Remember: return ONLY valid JSON, no other text."""

    console.print(
        f"\n[bold cyan]Decomposing question into search queries...[/bold cyan]"
    )
    console.print(f"[dim]Question: {product_question[:80]}[/dim]")

    client = get_client(config)
    raw_response = client.complete(system_prompt, user_message)

    # Parse response
    try:
        data = parse_json_response(raw_response)
    except ValueError as e:
        console.print(f"[red]Decomposition parse error: {e}[/red]")
        # Fallback — use question directly as single query
        return DecompositionResult(
            product_question=product_question,
            domain="unknown",
            queries=[
                SearchQuery(
                    query=product_question,
                    dimension="general",
                    rationale="Fallback — used original question as query",
                )
            ],
        )

    # Build result
    queries = []
    for q in data.get("queries", [])[:max_q]:
        queries.append(SearchQuery(
            query=q.get("query", ""),
            dimension=q.get("dimension", ""),
            rationale=q.get("rationale", ""),
        ))

    result = DecompositionResult(
        product_question=product_question,
        domain=data.get("domain", "unknown"),
        queries=queries,
    )

    # Display results
    console.print(
        f"[green]Generated {len(queries)} search queries[/green]"
    )
    console.print(f"[cyan]Domain identified:[/cyan] {result.domain}\n")

    for i, q in enumerate(queries, 1):
        console.print(f"  [bold]{i}. {q.dimension}[/bold]")
        console.print(f"     Query: {q.query}")
        console.print(f"     Why:   {q.rationale}\n")

    return result


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()

    test_question = (
        "What is the evidence for AI-assisted surgical planning "
        "in total knee replacement?"
    )

    result = decompose_question(test_question, config)
    console.print(f"\n[bold]Decomposition complete.[/bold]")
    console.print(f"Domain: {result.domain}")
    console.print(f"Queries generated: {len(result.queries)}")