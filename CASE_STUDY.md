# Case Study — MedEvidence

Author: S Xie
Read time: 7 minutes

---

## The Problem I Set Out to Solve

Product managers at healthcare AI companies spend significant
time gathering clinical evidence before making product decisions.

The workflow looks like this:

  1. Identify a clinical question relevant to the product area
  2. Search PubMed manually — multiple queries, multiple iterations
  3. Read abstracts and extract key findings by hand
  4. Synthesise across papers into a coherent picture
  5. Write up findings for a product review or business case

This process takes hours to days for a single product question.
It is repeated for every new product area, every competitive
analysis, every market entry decision.

The output is inconsistent — different PMs extract different
things from the same papers. There is no structured format,
no evidence strength rating, no gap analysis.

I built MedEvidence to automate this workflow.

---

## Why This Project for This Role

I am targeting PM roles at Google Health, Microsoft Health and
Life Sciences, and similar organisations. These roles require:

- Evidence-based product decision making
- Ability to synthesise complex clinical information quickly
- Understanding of AI system design and trade-offs
- Credibility with clinical and scientific stakeholders

This project demonstrates all four directly.

It also demonstrates something more subtle: I understand the
PM workflow from the inside. I have done this evidence gathering
manually in my own company. I know exactly what is painful
about it and what a good output looks like.

---

## Key Product Decisions

### Decision 1 — Product Question as Input, Not Search Query

Most literature review tools ask users to enter a search query.
MedEvidence asks for a product question.

This is a deliberate product decision. A PM thinks in product
questions — "What is the evidence for X in Y population?" —
not in PubMed search syntax. The system handles the translation.

This required building a decomposition layer that converts
natural language product questions into targeted search queries.
The LLM is doing real work here — not just formatting a query
but reasoning about what evidence dimensions matter for the
specific product question.

### Decision 2 — Five Evidence Dimensions

The decomposer generates five queries targeting distinct
evidence dimensions: efficacy, safety, benchmarks, adoption,
and comparative effectiveness.

This is a product design decision, not a technical one.
A PM needs evidence across all five dimensions to make a
complete product decision. A tool that only returns efficacy
papers gives an incomplete picture.

The five dimensions map directly to the questions a PM asks
in a product review meeting:
- Does it work? (efficacy)
- Is it safe? (safety)
- How well does it perform technically? (benchmarks)
- Are people actually using it? (adoption)
- Is it better than alternatives? (comparative)

### Decision 3 — Product Signal as a First-Class Field

Every paper extraction includes a product_signal field —
a one-sentence framing of the finding from a PM perspective.

This is the most important field in the extraction schema
and the one most tools miss entirely. A PM does not just
need to know what a paper found. They need to know what
it means for their product decision.

Asking the LLM to generate a product signal for every paper
forces the system to translate clinical evidence into product
language. This is exactly what a PM does manually today.

### Decision 4 — Evidence Gaps as Product Opportunities

The synthesis layer explicitly frames evidence gaps as
product opportunities rather than just limitations.

A gap in the evidence base is not just a weakness in the
literature. It is a signal about where the market is
underdeveloped, where real-world evidence is needed, and
where a new product could create genuine value.

Framing gaps as opportunities is a product thinking decision.
It changes the output from a research summary into a
strategic planning tool.

### Decision 5 — Multi-Model Architecture

The system supports Ollama (local), OpenAI, and Anthropic
with a single config switch.

This was a deliberate architecture decision driven by three
product requirements:
- Development speed: free local model for iteration
- Production quality: GPT-4o for best synthesis output
- Privacy: local model for sensitive product contexts

The abstract base class pattern means every pipeline component
calls client.complete() — nothing else changes when the
provider switches. This is production-grade architecture,
not a demo hack.

---

## What I Built

A four-stage Python pipeline with a Streamlit dashboard.

Stage 1 — Decomposer
Takes a product question and generates five targeted PubMed
search queries across distinct evidence dimensions using an LLM.
Prompt versioned externally for clean iteration.

Stage 2 — PubMed Search
Queries PubMed E-utilities API for each decomposed query.
Deduplicates papers across queries. Caches results locally
to avoid repeated API calls during development.
Zero cost — PubMed API is free.

Stage 3 — Extractor
Extracts 16 structured fields from each paper abstract using
an LLM. Includes study type, evidence level, sample size,
key finding, effect size, clinical relevance score, limitation,
product signal, and adoption support signal.
Graceful failure — pipeline never crashes on a single paper.

Stage 4 — Synthesiser
Synthesises across all extracted papers into a structured
evidence brief. Produces evidence strength rating, key findings
with confidence levels, contested findings, evidence gaps
framed as product opportunities, and recommended next steps.
Outputs structured JSON and downloadable markdown report.

Dashboard
Four-page Streamlit dashboard: run pipeline from UI with
live progress, evidence brief with tabbed layout, paper
explorer with multi-dimensional filters, and export page
for markdown and JSON downloads.

---

## Results

Sample question: What is the evidence for computer-assisted
surgical planning in total knee replacement?

- 38 unique papers retrieved across 5 evidence dimensions
- Evidence strength: Moderate
- Adoption signal: Moderate
- 4 key findings identified with confidence ratings
- 3 evidence gaps framed as product opportunities
- Pipeline runtime: approximately 4 minutes on local Llama 3.1

Key finding from the brief:
Computer-assisted surgery improves mechanical alignment accuracy
in TKR with moderate evidence strength. Long-term outcome data
beyond 5 years is sparse — representing a real-world evidence
opportunity for companies building surgical analytics platforms.

---

## What I Would Do Next

If I had more time:
1. Implement formal extraction evaluation against expert labels
2. Add full text retrieval via PubMed Central open access
3. Build comparison mode — run same question across time periods
4. Add GRADE evidence quality appraisal methodology
5. Implement scheduled monitoring for new evidence on saved questions

If this were a real product:
1. User authentication and saved question history
2. Team collaboration and shared brief library
3. Integration with Notion, Confluence, Google Docs
4. Expert reviewer assignment workflow for high-stakes briefs
5. API endpoint for programmatic access by other tools

---

## What This Project Taught Me

Two things stand out.

First, the hardest part of building an AI product is not
the AI. It is the product design — deciding what the input
should be, what the output should look like, and what
decisions the user needs to make along the way.

The decision to ask for a product question rather than a
search query took five minutes to make and ten minutes to
implement. But it completely changes the user experience
and the value of the tool.

Second, model selection is a product decision. Choosing
Llama 3.1 for development and GPT-4o for production is not
a technical preference. It is a decision about cost, privacy,
quality, and deployment context. Every AI PM needs to be
able to make and articulate that decision clearly.

---

Full code available at:
github.com/yourusername/medevidence