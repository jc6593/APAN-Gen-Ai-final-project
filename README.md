# ReviewLens

**Evidence-grounded Voice-of-Customer intelligence for laptop product teams**
*APAN 5560 · Applied Generative AI · Group 10*

ReviewLens converts customer reviews into **prioritized, source-linked product findings**. It shows which strengths and concerns recur within a fixed review sample, how many **distinct reviews** support each finding, and the exact customer quotations behind it. Findings that cannot be safely mapped to a business category remain visible rather than being forced into a conclusion.

**Scope:** a research and decision-support demo—not a shopping recommender, automatic product-improvement recommender, market-wide ranking, or real-time inference service.

![ReviewLens product report showing ranked findings, review counts and abstained signals](docs/assets/reviewlens_product_report.jpg)

## Start here — run the demo

The repository includes the **precomputed, hash-verified `demo_bundle_v2/`**. **No model weights, Apple Silicon, Amazon review downloads, or LLM inference are required to view the web demo.** Docker is the simplest way to try it.

```bash
git clone https://github.com/jc6593/APAN-Gen-Ai-final-project.git
cd APAN-Gen-Ai-final-project
docker build -t reviewlens .
docker run --rm --name reviewlens-web -p 8000:8000 reviewlens
```

Once the server starts, open:

- **[ReviewLens dashboard](http://localhost:8000/)** — browse products, inspect findings, compare two laptops
- **[Interactive API documentation](http://localhost:8000/docs)** — FastAPI / Swagger UI
- **[Health endpoint](http://localhost:8000/health)** — serving and bundle metadata

The links above are **local addresses**; start the container on your own machine first. Stop it with `Ctrl+C`. The expected health metadata includes `featured_laptops_v2` and `product_count: 12`.

<details>
<summary><strong>Alternative: run the API without Docker</strong></summary>

Requires Python and the small serving dependencies, **not** the MLX models:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The default bundle is `demo_bundle_v2/`. Set `REVIEWLENS_BUNDLE_DIR` explicitly only if intentionally serving a different bundle.

</details>

## What the demo does

| Workflow | What to inspect |
|---|---|
| **Choose a product** | A frozen catalog of **12 laptop families** across **7 brands** and **3 operating systems**. |
| **Product findings** | Strengths and frictions ranked by the number of *distinct supporting reviews*, not raw model mentions. |
| **Source evidence** | Open a finding to inspect its original quote, review ID and rating. |
| **Unmapped signals** | See source-verified observations the system did **not** force into a category. |
| **Compare two products** | Compare any of **66 pairs** on aligned issue dimensions, using **20 frozen reviews per product**; positive and negative support are displayed separately. |
| **Decision brief** | Copy a concise, evidence-linked summary for further human investigation. |

The catalog contains **300 frozen demo reviews**: six products with 30 reviews and six with 20. Comparisons use the same 20-review prefix for each product, rather than comparing unequal sample sizes. They are **directional descriptions of convenience cohorts**, not head-to-head product-quality rankings.

<details>
<summary><strong>Additional screenshots: catalog and equal-sample product comparison</strong></summary>

**Product catalog**
![ReviewLens product catalog showing 12 laptop families and frozen review counts](docs/assets/reviewlens_catalog.jpg)

**Acer Aspire 5 Slim vs. Apple MacBook Air M2 (2022)**
![ReviewLens equal-sample comparison aligned on issue dimensions](docs/assets/reviewlens_comparison.jpg)

</details>

## Key quantitative results

The final comparison uses a **locked, internal 15-review Acer cohort**. Evidence-first v1.5 is compared with the earlier one-stage **Layer 2 v3 baseline** on the same evaluation cohort.

| Metric on the locked 15 reviews | One-stage v3 baseline | Evidence-first v1.5 | Change |
|---|---:|---:|---:|
| **Strict review-level finding precision** | 29/52 = **55.8%** | 23/30 = **76.7%** | **+20.9 percentage points** |
| **Source evidence support (human-reviewed)** | 43/52 = **82.7%** | 30/30 = **100%** | **+17.3 percentage points** |
| **Full-tuple recall** | 32/60 = **53.3%** | 25/60 = **41.7%** | **−7/60 (≈−11.7 pp)** |
| **Review parse success** | 14/15 | 15/15 | +1 review |

**Interpretation:** Evidence-first returned fewer findings, with a higher proportion judged correct and supported by their quoted source, **but it missed more independently annotated findings**. The project's predefined improvement gate **did not pass** because recall fell. The correct conclusion is a **precision–recall trade-off**, not universal superiority.

**Why recall fell:** On those 15 reviews, 81 atomic observations survived deterministic checks; 33 were mapped and 48 remained unmapped. Human review found **23 appropriate abstentions** and **25 missed opportunities to map useful observations**.

Separately, adapter fine-tuning of the 4-bit **Qwen3-1.7B** improved aspect-level micro-F1 from approximately **0.31 to 0.51** on **800 held-out SemEval laptop test sentences** (about **+0.20 absolute F1**). This is an aspect-extraction result, *not* the end-to-end Amazon finding precision above.

**Evaluation limitations:** n=15 is a small, internal validation cohort from one laptop family; these numbers are descriptive, not statistical significance claims. The separate Acer display cohort and the other 11 transfer-product demos have **not** received equivalent independent accuracy evaluation.

**Authoritative results and protocol:** [`final_evaluation.json`](docs/evaluation/final_evaluation.json) · [`selection_manifest.json`](docs/evaluation/selection_manifest.json) · [`run_manifest.json`](docs/evaluation/run_manifest.json) · [`completion_manifest.json`](docs/evaluation/completion_manifest.json) · [Evaluation README](docs/evaluation/README.md)

## Method: evidence first, category second

The earlier v3 baseline performed review-level extraction, categorization and interpretation in one generation. The final system separates the decisions:

```text
Customer review (title, body, source IDs)
                 │
                 ▼
  Layer 1: 4-bit Qwen3-1.7B + fine-tuned adapter
  Sentence-level aspect and sentiment clues
                 │
                 ▼
  Layer 2: Qwen3-4B — atomic observation extraction
  One observation + cited source quote; no category yet
                 │
                 ▼
  Python: deterministic source verification
  Exact quotation, title/body location and offsets
                 │
                 ▼
  Layer 2: constrained normalization OR abstention
  Fixed category/issue taxonomy; preserve original evidence
                 │
                 ▼
  Python: deduplicate by review and aggregate
  Prioritized findings + separately preserved unmapped signals
                 │
                 ▼
  Frozen SHA-256 bundle → FastAPI / Docker / web dashboard
```

The crucial distinction is between **quotation integrity** and **semantic correctness**. Python establishes that an excerpt exists at the cited location and enforces structural and boundary rules; **a genuine quote does not by itself prove that the inferred category or sentiment is correct**. That is why the project reports separate human assessments of finding precision and source support, and retains an abstention path for ambiguous observations.

An optional DeBERTa NLI diagnostic exists but is **advisory only**; it does not determine which claims are accepted in the final pipeline. The application does **not** use an external LLM API at serving time.

For detailed design decisions and historical experiments, see [`EVIDENCE_FIRST.md`](EVIDENCE_FIRST.md). That document discusses earlier frozen development/holdout stages; **the final v1.5 result is the locked summary linked above**.

## Data scope and reproducibility

| Stage | Size | Purpose |
|---|---:|---|
| SemEval 2014 Laptop | 2,587 train / 457 validation / 800 test | Domain-adapt Layer 1 and evaluate aspect extraction. |
| Amazon Reviews 2023 Electronics | **18,227,164 records screened** | Catalog discovery only; **not** 18.2M LLM inferences. |
| Qualified laptop review pool | **549 reviews / 12 families** | Verified review availability after filtering and product-family selection. |
| Frozen demo cohorts | **300 reviews** | Portable product dashboard and 66 comparisons. |
| Locked Acer evaluation cohort | **15 reviews** | Internal baseline vs. Evidence-first comparison; different purpose from the demo. |

Product families and model revisions are pinned in [`configs/demo/featured_laptops_v2.json`](configs/demo/featured_laptops_v2.json). The source repository deliberately excludes raw Amazon text, model weights, local adapters, and historical inference caches; the **serving bundle is shipped**. This separation lets a grader run the demo without reproducing time-consuming Apple Silicon inference.

### Run portable tests (no model weights required)

```bash
python -m pip install -r requirements-api.txt
python -m unittest \
  tests.test_api \
  tests.test_demo_bundle \
  tests.test_laptop_batch \
  tests.test_laptop_cli \
  tests.test_shipped_demo_bundle -v
python -m compileall reviewlens_ef app noteboks/15_review_analysis.py
```

These are the tests intended to run from a lightweight clone. The **complete** suite requires ignored raw/prepared datasets and some historical outputs, so it may fail in a clean checkout:

```bash
python -m unittest discover -s tests -v
```

### Optional: regenerate the demo on the development machine

**Not required for grading the portable web app.** Requires Apple Silicon, the existing `reviewlens` MLX environment, both pinned Hugging Face model revisions, the locally trained Layer 1 adapter, and prepared source reviews.

```bash
python noteboks/15_review_analysis.py \
  --mode laptop-demo-precompute \
  --demo-config configs/demo/featured_laptops_v2.json \
  --show 0
```

This command appends/resumes compatible caches and exports `demo_bundle_v2/`. Avoid `--force` or `--limit` when rebuilding the frozen bundle. Incompatible caches are rejected using configuration fingerprints; the bundle manifest binds exported product reports to SHA-256 hashes.

### Serving architecture

**Offline:** sequential 4-bit MLX inference on an M4 Pro / 24 GB Mac loads Layer 1 and Layer 2 in separate stages.
**Online:** Python 3.11-slim Docker image serves only the frozen JSON bundle via FastAPI and static HTML/CSS/JS; it does **not** load models or perform live inference.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service and bundle integrity metadata |
| `GET` | `/api/products` | Product catalog |
| `GET` | `/api/products/{product_id}/report` | Cohort summary and product brief |
| `GET` | `/api/products/{product_id}/findings` | Ranked findings |
| `GET` | `/api/products/{product_id}/findings/{finding_id}/evidence` | Source quotations and review references |
| `GET` | `/api/products/{product_id}/signals` | Verified but unmapped observations |
| `POST` | `/api/compare` | Equal-cohort, aligned product comparison |
| `GET` | `/api/methodology` | Scope and limitations |

Example:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/products
curl -X POST http://localhost:8000/api/compare \
  -H 'Content-Type: application/json' \
  -d '{"left_product_id":"acer_aspire5","right_product_id":"apple_macbook_air_b0b4f9h4df"}'
```

## Repository guide

```text
app/                    FastAPI service, schemas and static interface
configs/catalogs/       Review discovery contracts
configs/demo/           Frozen product cohort and model configuration
configs/products/       Allowed laptop families and ASINs
configs/taxonomies/     Versioned business category and issue taxonomy
reviewlens_ef/           Evidence-first extraction, checks, mapping, batch jobs
noteboks/               Historical and unified analysis CLI (spelling preserved)
demo_bundle_v2/          Shipped SHA-256-verified demo outputs (no weights)
docs/evaluation/         Locked internal evaluation and manifests
tests/                   Portable and data-dependent tests
```

## Guide for APAN 5560 graders

The course requires a project description and data, methodology, quantitative results, lessons, and individual contributions. The repository provides the implementation and evaluation artifacts; the **final report and three-slide presentation are submitted separately through the course platform**.

| Grading topic | Fastest place to check |
|---|---|
| **Problem and data** | [Data scope](#data-scope-and-reproducibility) above; Final Report §1 |
| **Approach** | [Evidence-first method](#method-evidence-first-category-second) above; Final Report §2 |
| **Quantitative results** | [Key results](#key-quantitative-results) above; [`final_evaluation.json`](docs/evaluation/final_evaluation.json); Final Report §3 |
| **Lessons learned** | [Trade-off interpretation](#key-quantitative-results) above; Final Report §4 |
| **Individual contributions** | Final Report §5 |
| **Runnable demo and code** | [Start here](#start-here--run-the-demo), [`app/`](app/), [`reviewlens_ef/`](reviewlens_ef/) |

**Research conclusion:** Evidence-first improves finding-level precision and source support on the locked internal Acer cohort, while reducing full-tuple recall. The contribution is an **auditable, conservative decision-support workflow with an inspectable product interface**, not a claim that one model universally outperforms another.

### Data and model references

- SemEval 2014 Task 4: Pontiki et al. (2014), *Aspect Based Sentiment Analysis*.
- Amazon Reviews 2023 Electronics: Hou et al. (2024), McAuley Lab dataset.
- Models: [`Qwen3-1.7B-MLX-4bit`](https://huggingface.co/Qwen/Qwen3-1.7B-MLX-4bit) and [`Qwen3-4B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit).
