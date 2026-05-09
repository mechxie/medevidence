# MedEvidence

Clinical Evidence Intelligence for Product Teams.
An AI pipeline that transforms a product question into a structured
evidence brief — searching PubMed, extracting structured data from
papers, and synthesising findings into a PM-ready report.

Built as a health AI portfolio project demonstrating end-to-end
AI product thinking, multi-model architecture, and responsible
AI design for life sciences and healthcare product roles.

---

## The Problem

Product managers at healthcare AI companies make decisions about
what to build based on clinical evidence. But gathering that
evidence is slow, manual, and inconsistent.

A PM asking "What is the evidence for computer-assisted surgical
planning in total knee replacement?" faces:

- Hours of manual PubMed searching
- Inconsistent extraction of key findings across papers
- No structured synthesis of evidence strength or gaps
- No clear framing of evidence gaps as product opportunities

This process happens repeatedly across every new product area,
every competitive analysis, every business case.

MedEvidence automates it.

---

## The Solution

A four-stage AI pipeline:

1. Decompose  — LLM breaks product question into 5 targeted search queries
2. Search     — PubMed API retrieves relevant papers for each query
3. Extract    — LLM extracts 16 structured fields from each paper abstract
4. Synthesise — LLM synthesises across all papers into a structured brief

Output is a PM-ready evidence brief with:
- Evidence strength rating (strong / moderate / weak / insufficient)
- Key findings with confidence ratings
- Contested findings
- Evidence gaps framed as product opportunities
- Recommended next steps for the product team
- Downloadable markdown report

---

## Demo

Run the dashboard locally:

    streamlit run src/dashboard/app.py

Dashboard opens at http://localhost:8501

Or run the pipeline from the command line:

    python run_pipeline.py

---

## Results

Sample run: "What is the evidence for computer-assisted surgical
planning in total knee replacement?"

| Metric                        | Value          |
|-------------------------------|----------------|
| Queries generated             | 5              |
| Papers retrieved              | 47             |
| Unique papers                 | 38             |
| Papers successfully extracted | 36             |
| Evidence strength             | Moderate       |
| Adoption signal               | Moderate       |
| Key findings identified       | 4              |
| Evidence gaps identified      | 3              |
| Pipeline runtime              | ~4 minutes     |
| Model used                    | Llama 3.1 8B   |

---

## Architecture

    +-------------------------------------------------------------+
    |                     Input Layer                             |
    |                                                             |
    |  Product question (natural language)                        |
    |  Evidence depth: quick / standard / deep                    |
    |  Model provider: ollama / openai / anthropic                |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                   Decomposition Layer                       |
    |                                                             |
    |  LLM breaks question into 5 targeted PubMed queries         |
    |  Each query targets a distinct evidence dimension:          |
    |  efficacy / safety / benchmarks / adoption / comparative    |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                     Search Layer                            |
    |                                                             |
    |  PubMed E-utilities API (free, no key required)             |
    |  Fetches abstracts for each query                           |
    |  Deduplication across queries                               |
    |  Local caching to avoid repeated API calls                  |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                   Extraction Layer                          |
    |                                                             |
    |  LLM extracts 16 structured fields per paper:               |
    |  study type, evidence level, sample size, population,       |
    |  intervention, comparator, key finding, effect size,        |
    |  clinical relevance score, limitation, product signal,      |
    |  supports adoption                                          |
    |  Graceful failure — pipeline never crashes on single paper  |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                   Synthesis Layer                           |
    |                                                             |
    |  LLM synthesises across all extracted papers                |
    |  Evidence strength rating with rationale                    |
    |  Key findings with confidence levels                        |
    |  Contested findings identified                              |
    |  Evidence gaps framed as product opportunities              |
    |  Recommended next steps for product team                    |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                    Output Layer                             |
    |                                                             |
    |  Structured JSON evidence brief                             |
    |  Downloadable markdown report                               |
    |  Interactive Streamlit dashboard                            |
    +-------------------------------------------------------------+

---

## Multi-Model Architecture

MedEvidence supports three model providers with a single
config switch — no code changes required.

Switch provider in configs/config.yaml:

    model:
      provider: "ollama"      # or openai or anthropic

| Provider       | Model              | Cost      | Privacy        |
|----------------|--------------------|-----------|----------------|
| Ollama (local) | Llama 3.1 8B       | Free      | Fully local    |
| OpenAI         | GPT-4o             | ~$0.01/run| Data to OpenAI |
| Anthropic      | Claude Sonnet      | ~$0.01/run| Data to Anthropic |

Recommendation:
- Development and debugging: ollama
- Production quality output:  openai or anthropic
- Privacy-sensitive contexts: ollama

---

## Extracted Fields Per Paper

| Field                    | Type    | Example                          |
|--------------------------|---------|----------------------------------|
| Study type               | String  | RCT                              |
| Evidence level           | String  | high                             |
| Sample size              | Integer | 142                              |
| Population               | String  | Patients undergoing primary TKR  |
| Intervention             | String  | Computer-assisted navigation     |
| Comparator               | String  | Conventional instrumentation     |
| Key finding              | String  | CAS improved HKA alignment       |
| Effect size              | String  | 94% within 3 degrees vs 78%      |
| Clinical relevance score | Integer | 8/10                             |
| Limitation               | String  | Single centre, short follow-up   |
| Product signal           | String  | Strong case for CAS adoption     |
| Supports adoption        | Boolean | True                             |

---

## Evidence Brief Output

Each pipeline run produces:

1. Structured JSON brief (data/briefs/*_brief.json)
2. Markdown report    (data/briefs/*_brief.md)

The markdown report includes:
- Evidence strength banner
- Executive summary
- Key findings with confidence ratings
- Contested findings
- Evidence gaps framed as product opportunities
- Recommended next steps
- Key papers with PubMed links

---

## Tech Stack

| Component       | Technology              | Reason                          |
|-----------------|-------------------------|---------------------------------|
| Language        | Python 3.11             | Core build language             |
| LLM local       | Llama 3.1 8B via Ollama | Free, local, privacy-preserving |
| LLM API         | GPT-4o / Claude Sonnet  | Production quality synthesis    |
| Search API      | PubMed E-utilities      | Free, no key, authoritative     |
| HTTP client     | httpx                   | Async-ready, clean API          |
| Data validation | Python dataclasses      | Schema enforcement              |
| Dashboard       | Streamlit               | Fast, clean, demoable           |
| Charts          | Plotly                  | Interactive visualisation       |
| Config          | YAML                    | Provider switch without code    |
| Output          | JSON + Markdown         | Structured and shareable        |

---

## Project Structure

    medevidence/
    |
    +-- README.md                      <- This file
    +-- MODEL_CARD.md                  <- Responsible AI documentation
    +-- CASE_STUDY.md                  <- Full project case study
    +-- run_pipeline.py                <- CLI entry point
    +-- requirements.txt               <- Python dependencies
    |
    +-- configs/
    |   +-- config.yaml                <- Model provider switch
    |
    +-- prompts/
    |   +-- decompose_prompt.txt       <- Question decomposition prompt
    |   +-- extract_prompt.txt         <- Per-paper extraction prompt
    |   +-- synthesise_prompt.txt      <- Evidence synthesis prompt
    |
    +-- src/
    |   +-- core/
    |   |   +-- model_client.py        <- Unified model interface
    |   +-- search/
    |   |   +-- pubmed_client.py       <- PubMed API integration
    |   +-- pipeline/
    |   |   +-- decomposer.py          <- Question decomposer
    |   |   +-- extractor.py           <- Paper extractor
    |   |   +-- runner.py              <- Pipeline orchestrator
    |   |   +-- synthesiser.py         <- Evidence synthesiser
    |   +-- dashboard/
    |       +-- app.py                 <- Streamlit dashboard
    |
    +-- data/
    |   +-- searches/                  <- Cached PubMed results
    |   +-- extracted/                 <- Per-paper extractions JSON
    |   +-- briefs/                    <- Evidence briefs JSON + MD
    |
    +-- docs/
        +-- interview_guide.md         <- Interview preparation

---

## Running the Project

Prerequisites:
- Python 3.11+
- Ollama installed and running (https://ollama.com)
- 8GB+ RAM recommended for Llama 3.1

Setup:
```bash
git clone https://github.com/yourusername/medevidence
cd medevidence
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
ollama pull llama3.1
```
Run from command line:

```bash
python run_pipeline.py
```

Run dashboard:

```bash
streamlit run src/dashboard/app.py
```

Switch to OpenAI for better synthesis quality:
Edit configs/config.yaml and set provider to openai.
Add OPENAI_API_KEY to .env file.

---

## Clinical and Ethical Considerations

For Research and Planning Use Only
This tool is designed for product planning, market research,
and evidence gathering by product teams. It is not a clinical
decision support tool and should not be used to inform
individual patient care decisions.

Evidence Quality
Extraction quality depends on abstract completeness.
Papers without abstracts are excluded automatically.
All synthesis outputs should be reviewed by a qualified
clinical expert before use in regulatory or clinical contexts.

Data Privacy
The default Ollama deployment processes all data locally.
No paper content or queries leave the machine.
API-based deployment requires appropriate data handling
agreements if used with proprietary clinical data.

Hallucination Risk
LLMs can misinterpret or misrepresent paper findings.
All key findings should be verified against source papers
before use in formal documents or presentations.
PubMed links are provided for every paper to enable
rapid verification.

---

## Limitations

| Limitation              | Detail                                              |
|-------------------------|-----------------------------------------------------|
| Abstract only           | Full text not retrieved — findings may be incomplete|
| English language only   | PubMed search returns English abstracts primarily   |
| LLM extraction errors   | Small models may misclassify study types or findings|
| No quality appraisal    | Does not perform formal GRADE or CASP assessment    |
| Static snapshot         | Results reflect PubMed at time of search            |
| Not peer reviewed       | Synthesis is AI-generated, not expert reviewed      |

---

## Roadmap

If Given More Time:
- Full text retrieval via PubMed Central open access
- Formal GRADE evidence quality appraisal
- Multi-language support
- Citation network visualisation
- Comparison across multiple product questions
- Scheduled monitoring for new evidence on saved questions

If This Were a Real Product:
- User authentication and saved question history
- Team collaboration features
- Integration with Notion, Confluence, Google Docs
- Regulatory evidence package builder mode
- Expert reviewer assignment for high-stakes briefs
- API endpoint for programmatic access

---

## Related Documents

| Document       | Purpose                                              |
|----------------|------------------------------------------------------|
| MODEL_CARD.md  | Responsible AI documentation                        |
| CASE_STUDY.md  | Full project case study with product decisions      |

---

## Author

Shuqiao Xie, PhD
Medtech founder · Surgical AI researcher · AI Product Leader
London, UK

LinkedIn: https://linkedin.com/in/yourprofile
GitHub:   https://github.com/yourusername

---

## Licence

MIT Licence

---

Built as a health AI portfolio project — May 2026
