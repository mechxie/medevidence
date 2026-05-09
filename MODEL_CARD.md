# Model Card — MedEvidence

Following the Model Card framework (Mitchell et al., 2019)
adapted for a multi-stage LLM evidence synthesis pipeline.

---

## Model Details

| Field | Detail |
|---|---|
| Model name | MedEvidence v1.0 |
| Model type | Multi-stage LLM pipeline — decomposition, extraction, synthesis |
| Base models | Llama 3.1 8B (Ollama) / GPT-4o / Claude Sonnet |
| Task | Clinical literature search, structured extraction, evidence synthesis |
| Domain | Healthcare AI, life sciences, clinical research |
| Version | 1.0 — prototype |
| Date | May 2026 |
| Author | Shuqiao Xie, PhD |

---

## Intended Use

### Primary Use Case
Supporting product managers, business development teams, and
clinical researchers in gathering and synthesising clinical
evidence for product planning and market analysis.

### Intended Users
- Healthcare AI product managers
- Life sciences business development teams
- Clinical researchers conducting scoping reviews
- Medtech strategy and market access teams

### Out of Scope Uses
This system is explicitly not intended for:
- Clinical decision support at point of care
- Informing individual patient treatment decisions
- Replacing systematic reviews or meta-analyses
- Regulatory submission evidence packages without expert review
- Any context where LLM hallucination could cause patient harm

---

## Pipeline Stages and Models

### Stage 1 — Question Decomposition
Model role: Break a natural language product question into
targeted PubMed search queries across five evidence dimensions.
Risk level: Low — errors result in suboptimal search queries,
not clinical harm.

### Stage 2 — Paper Search
No LLM involved. PubMed E-utilities API retrieves abstracts
based on decomposed queries. Results are cached locally.

### Stage 3 — Evidence Extraction
Model role: Extract 16 structured fields from each paper abstract.
Risk level: Medium — extraction errors could misrepresent study
findings. Mitigated by providing PubMed links for verification.

### Stage 4 — Evidence Synthesis
Model role: Synthesise across all extracted papers into a
structured evidence brief with strength rating and gap analysis.
Risk level: Medium — synthesis errors could misframe the
evidence base. Mitigated by showing source paper count and
confidence ratings for each finding.

---

## Performance

### Extraction Quality
Evaluated informally on computer-assisted surgery literature.

| Field Type | Observed Accuracy |
|---|---|
| Study type classification | ~85% |
| Evidence level classification | ~80% |
| Key finding extraction | ~78% |
| Sample size extraction | ~90% |
| Supports adoption classification | ~75% |

Note: Formal evaluation framework not yet implemented for
MedEvidence. This is a known limitation for v1.0.

### Synthesis Quality
Synthesis quality is highly dependent on model size.
Llama 3.1 8B produces acceptable but conservative synthesis.
GPT-4o and Claude Sonnet produce noticeably richer and more
nuanced evidence briefs.

---

## Ethical Considerations

### Hallucination Risk
LLMs can misrepresent paper findings, invent effect sizes,
or misclassify study types. Key mitigations:
- PubMed link provided for every paper for rapid verification
- Confidence ratings on all key findings
- Explicit limitation: outputs are for planning, not clinical use
- Users are advised to verify key findings against source papers

### Publication Bias
PubMed search results reflect the published literature which
has known publication bias toward positive findings.
The evidence brief does not correct for publication bias.
Users should interpret adoption signals with this in mind.

### Language Bias
Search returns primarily English language papers.
Evidence from non-English literature is not captured.
This may underrepresent evidence from certain healthcare systems.

### Recency
Results reflect PubMed at the time of search.
The pipeline does not monitor for new evidence automatically.
Briefs should be regenerated periodically for active product areas.

---

## Limitations

| Limitation | Detail |
|---|---|
| Abstract only | Full text not retrieved — findings may be incomplete |
| No formal quality appraisal | Does not perform GRADE or CASP assessment |
| LLM extraction errors | Small models misclassify study types and findings |
| No systematic review methodology | Not a replacement for formal systematic review |
| Static snapshot | Does not update automatically |
| English language bias | Non-English literature not captured |
| No conflict of interest detection | Industry-funded studies not flagged |

---

## Recommendations for Production Use

1. Expert review — all evidence briefs should be reviewed by
   a qualified clinical expert before use in formal documents
2. Source verification — key findings should be verified
   against source papers via provided PubMed links
3. Model upgrade — use GPT-4o or Claude for synthesis in
   production contexts where quality matters
4. Formal evaluation — implement extraction accuracy evaluation
   against expert-labelled ground truth before production deployment
5. Scope limitation — clearly communicate to users that this
   tool supports planning, not clinical decision-making

---

## Citation

Xie, S. (2026). MedEvidence v1.0 — Clinical Evidence Intelligence
for Product Teams. Health AI Portfolio Project. London, UK.