"""
MedEvidence — Full Pipeline Entry Point
Runs all three stages:
  1. Decompose question
  2. Search and extract evidence
  3. Synthesise evidence brief

Run from project root:
  python run_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.model_client import load_config
from src.pipeline.runner import run_pipeline
from src.pipeline.synthesiser import run_synthesis


if __name__ == "__main__":

    config = load_config()

    # ── Your product question goes here ──
    question = (
        "What is the evidence for computer assisted surgical planning in orthopaedic surgery?"
    )

    # ── Stage 1 + 2: Decompose, Search, Extract ──
    pipeline_result = run_pipeline(
        product_question=question,
        config=config,
        evidence_depth="standard",
    )

    if not pipeline_result:
        print("Pipeline failed — check errors above.")
        sys.exit(1)

    # ── Stage 3: Synthesise ──
    brief = run_synthesis(
        product_question=question,
        extractions_path=str(pipeline_result["extractions_path"]),
        config=config,
        domain=pipeline_result["metadata"].get("domain", "healthcare AI"),
        slug=pipeline_result["slug"],
    )