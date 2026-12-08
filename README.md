# Strata: AI-Powered Data Science Assistant

<p align="center"><img src="frontend/src/assets/brand/strata-logo-outlined.svg" alt="Strata logo" width="560"></p>

[![tests](https://github.com/PrajwalSathyanarayana/strata/actions/workflows/tests.yml/badge.svg)](https://github.com/PrajwalSathyanarayana/strata/actions/workflows/tests.yml)

Upload a CSV or Excel file and get a data science report: exploratory analysis, anomaly detection, charts,
plain-language insights, what to test next and which models to try, as a web page, a PDF and a re-check notebook.

> Status: v1.0.0. The analysis engine, accounts, website and evaluation are complete and tested.
>
> **Live site: [strata-phi-neon.vercel.app](https://strata-phi-neon.vercel.app/)**

## What a report contains

- **Spotted in your data:** dates, long-tailed columns and rare outcomes worth knowing about first
- **Insights:** key findings first, then data quality, relationships, unusual values and trends, each with a plain
  headline, the technical details and the charts that show it
- **What to test next:** ideas the findings point to, each with a way to check it
- **Models to try:** models suited to this file, with cautions such as columns that would leak the answer, or a
  clear "not ready for a model" when the data can't support one
- **Downloads:** a PDF in the website's layout with the same charts, and a Jupyter notebook that re-computes every
  finding

## How it works

```mermaid
flowchart LR
    subgraph S1["1 · Your file"]
        direction TB
        A["Upload<br/>CSV / Excel"] --> B["Read and clean"] --> C["File check"]
    end
    subgraph S2["2 · Analysis"]
        direction TB
        D["Column scan"] --> E["Statistical tools"] --> F["Charts"]
    end
    subgraph S3["3 · AI agents"]
        direction TB
        G["Planner agent"] --> H["Insight agent"] --> I["Review agents"] --> J["Suggestions agent"]
    end
    subgraph S4["4 · Your report"]
        direction TB
        K["Report page"] --> L["PDF"] --> M["Notebook"]
    end
    S1 --> S2 --> S3 --> S4

    classDef offline fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef online fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef output fill:#FFF8E1,stroke:#F9A825,color:#5D4037
    class A,B,C,D,E,F offline
    class G,H,I,J online
    class K,L,M output

```

**Green:** steps that run offline (reading the file and every calculation). **Blue:** AI agents.
**Orange:** what you get at the end.

| Step | Code |
|---|---|
| Read and clean | [file_handler.py](backend/utils/file_handler.py) |
| File check | [file_check.py](backend/agents/file_check.py) |
| Column scan, Planner agent | [planner.py](backend/agents/planner.py) |
| Statistical tools | [orchestrator.py](backend/agents/orchestrator.py), [tools/](backend/tools) |
| Charts | [visualization_analyzer.py](backend/tools/visualization_analyzer.py) |
| Insight agent | [insight_generator.py](backend/agents/insight_generator.py) |
| Review agents | [insight_screener.py](backend/agents/insight_screener.py), [critic.py](backend/agents/critic.py) |
| Suggestions agent | [hypothesis.py](backend/agents/hypothesis.py) |
| PDF | [report_builder.py](backend/utils/report_builder.py) |
| Notebook | [notebook_generator.py](backend/tools/notebook_generator.py) |

| Agent | What it does |
|---|---|
| Planner agent | Decides what matters in this file: the columns to focus on, a column worth predicting, readable names |
| Insight agent | Writes the findings worth knowing, in plain and technical words |
| Review agents | Check every finding's wording against the data and remove anything off-topic |
| Suggestions agent | Proposes what to test next and which models suit this file |

## Design choices

- **Numbers you can trust:** every figure in a report comes from the data and can be re-checked with the
  included notebook.
- **Every agent's answer is checked** before it is used, and an agent that fails never stops the report: each step
  has a fallback, so a report always comes out.
- **Safe with uploaded content:** text inside a file is treated as data, never as instructions.
- **Private by default:** each user sees only their own reports, and downloads use links that expire after an hour.
- **Safe to run in public:** report limits per user and a monthly spending cap.

## Evaluation

Strata is measured on **25 real, openly licensed datasets** (23 from the UCI Machine Learning Repository, Palmer
Penguins, and Titanic), not on data made up to suit it:

- **Answer keys worked out by pandas** with fixed rules written before any Strata run, plus quirks stated in each
  dataset's own documentation (such as `-200` meaning missing in Air Quality), each checked on the file
- **10 fault copies:** real files with one known problem planted (missing values, placeholders, typing-slip
  outliers, mixed units, a copy of the target, a rare outcome, day-first dates, duplicate rows, and more), two of
  them problems Strata has no check for, so the test isn't built around the tool
- **What is scored:** reading each file correctly, refusing an oversized file, finding the target without being
  told it, the facts a good report must mention, planted problems found, consistency across repeated runs,
  number accuracy and insight quality (DeepEval, with Claude Haiku as judge), and cost and time
- **A blind comparison** with Claude Opus using its own code-execution tool on the same file, on 12 datasets,
  judged in both orders, with a human check of the judge

**Results** (Strata vs Claude Opus 5.5 with code execution, the same files):

| Measure | Strata | Claude |
|---|---|---|
| Must-find facts stated, 12 datasets (blind fact check) | **83.6%** (56/67) | 52.2% (35/67) |
| Same facts across 3 runs of a file (overlap, 1.0 = identical) | **0.947** | 0.640 |
| Number accuracy (DeepEval Faithfulness, 11 files; a tie) | 0.989 | 0.974 |
| Documented target found without being told | **9/9** | 8/9 |
| Planted problems stated, 10 fault copies | 8/10 | **10/10** |
| Preferred in a blind side-by-side judgement, 12 pairs | 0 | **8** (4 ties) |
| Median time per report | 109 s | **52 s** |

On all 24 analysed datasets Strata found the documented target 21/21 times, at a median $0.21 a report. The
full results, what Strata missed and why, and how each number was measured are in
**[eval/RESULTS.md](eval/RESULTS.md)**. The datasets, planted faults, rules and metrics are listed in
**[eval/README.md](eval/README.md)**, and every file can be rebuilt exactly with the commands there.

## Stack

| Area | Technology |
|---|---|
| Backend | FastAPI, Python 3.12 |
| Data analysis | pandas, numpy, scipy, scikit-learn |
| AI | LLM-based agents with structured, validated outputs |
| Validation | Pydantic v2 |
| Charts | Plotly (the PDF embeds the same charts as vector graphics) |
| PDF and notebook | fpdf2 with pypdf, nbformat |
| Accounts and storage | Supabase: Auth, Postgres with row level security, private storage |
| Frontend | React, TypeScript, Vite, Tailwind |
| CI | GitHub Actions on Windows and Linux: every test and smoke script on each push |

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/preview` | Reads a chosen file (no AI) and returns every column's verdict as a target and only the questions this file needs. Keeps the file for an hour |
| POST | `/api/analyze` | Starts an analysis from the preview (or a file). A column that can't be predicted is refused here, before anything runs. Answers at once with a report ID |
| GET | `/api/status/{report_id}` | Progress, then the report and signed download links |
| GET | `/api/download/{report_id}/{file}` | `report.pdf` or `notebook.ipynb`, only with a signed, unexpired link |
| GET | `/api/health` | Health check |

The interactive API page is at `/docs` when the server runs.

## Setup

```bash
git clone https://github.com/PrajwalSathyanarayana/strata.git
cd strata

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

pip install -r requirements-dev.txt
python -c "import plotly.io as pio; pio.get_chrome()"   # headless Chrome for the PDF's charts

cp .env.example .env           # then fill in the values
```

## Running

```bash
python -m uvicorn backend.app:app --reload --port 5000
```

## Tests

```bash
python -m pytest tests/ -q                       # unit and regression tests (no real AI calls)
python -m scripts.smoke.smoke_insight_generator  # one module's smoke script, printing expected vs actual
```

Tests use a scripted stand-in for the AI, so they are free and run offline. Each module also has a smoke script
in `scripts/smoke/`; a few accept `--live` for a real, paid run.

## Project structure

```
strata/
├── backend/
│   ├── app.py                       app setup: routes, upload size limit, background jobs
│   ├── config.py                    every setting and limit in one place
│   ├── agents/
│   │   ├── planner.py               column scan and the planner agent
│   │   ├── planner_context.py       what the planner reads, safely prepared
│   │   ├── orchestrator.py          runs the tools in parallel within safety limits
│   │   ├── file_check.py            which columns can be predicted, and the questions a file needs
│   │   ├── insight_context.py       the facts the insight agent works from
│   │   ├── insight_generator.py     the insight agent
│   │   ├── insight_checks.py        checks on every insight before it is used
│   │   ├── insight_screener.py      review agent: removes off-topic or injected text
│   │   ├── critic.py                review agent: checks wording against the data
│   │   ├── critic_checks.py         checks on the reviewer's rewrites
│   │   ├── hypothesis.py            the suggestions agent: what to test, which models
│   │   ├── hypothesis_checks.py     checks on every suggestion
│   │   ├── model_choices.py         models available in the installed scikit-learn
│   │   └── model_readiness.py       whether a file can support a model
│   ├── tools/
│   │   ├── dataset_inspector.py     shape, column types, summary statistics
│   │   ├── missing_value_analyzer.py
│   │   ├── outlier_analyzer.py
│   │   ├── correlation_analyzer.py  relationships, with the right measure per column type
│   │   ├── visualization_analyzer.py  the report's charts
│   │   └── notebook_generator.py    the re-check notebook
│   ├── routes/                      preview, analyze, status, download, account, health
│   ├── models/                      data models, including the public report the website receives
│   ├── db/
│   │   ├── base.py                  the accounts database interface
│   │   ├── fake.py                  in-memory version used by the tests
│   │   └── records.py               profiles, reports and settings
│   ├── utils/
│   │   ├── file_handler.py          reads CSV and Excel: encodings, separators, units
│   │   ├── llm_client.py            the single place that calls the AI
│   │   ├── token_manager.py         keeps every AI input within its budget
│   │   ├── job_runner.py            background analyses
│   │   ├── report_builder.py        the PDF report
│   │   ├── chart_export.py          charts as vector graphics for the PDF
│   │   ├── column_labels.py         readable column names for charts
│   │   ├── accounts.py              who is calling, and their report limits
│   │   ├── usage_limits.py          report limits, the monthly budget, refunds
│   │   ├── signup_guard.py          sign-up protections and the bot check
│   │   ├── report_store.py          saved reports and short-lived previews
│   │   ├── signed_links.py          download links that expire after an hour
│   │   └── metrics_log.py           per-report timings and costs (no file contents)
│   └── assets/                      fonts (with their licences) and the throwaway-email list
├── frontend/                        the website: React, TypeScript, Vite, Tailwind
│   ├── public/                      browser-tab icon
│   └── src/
│       ├── app/                     entry point, routes, providers
│       ├── pages/                   one file per page
│       ├── features/                each page's parts: upload, home, analyze, auth, report (account... to come)
│       ├── api/                     calls to the API, every answer checked with Zod
│       ├── components/              shared pieces: top bar, footer, logo, light/dark switch
│       ├── lib/                     helpers (light/dark choice, screen size)
│       ├── styles/                  colour tokens for light and dark
│       └── assets/brand/            logo, mark and chatbot icon
├── samples/                         the sample reports' datasets (made-up data)
├── supabase/
│   └── migrations/                  database schema with row level security
├── scripts/
│   ├── analyze_file.py              runs one file through the whole system (developer tool)
│   ├── generate_sample_data.py      builds the small test datasets
│   ├── generate_example_data.py     builds the four made-up datasets behind the sample reports
│   ├── make_frontend_fixtures.py    saves finished reports as test data for the website
│   └── smoke/                       one smoke script per module, printing expected vs actual
├── eval/                            the evaluation: dataset list, answer keys, fault copies, runs (see eval/README.md)
├── tests/                           unit and regression tests, and the sample datasets
├── legal/                           privacy policy and terms of service
└── .github/
    └── workflows/                   continuous integration
```
