# Agentic AI Evaluation Platform

An end-to-end Python and Streamlit platform for benchmarking AI agents on **response time**, **actual token consumption**, **concept accuracy**, **lexical precision/recall/F1**, **reliability**, and **multi-agent ranking**, with automated CSV, chart, and PDF report generation.

## System Architecture

```mermaid
flowchart TD
    Q["questions.json (Benchmark Questions + Key Concepts)"] --> E["evaluator.py (Single-Agent Evaluation)"]
    Q --> CA["compare_agents.py (Multi-Agent Evaluation)"]
    ENV[".env / Streamlit Secrets (OPENROUTER_API_KEY)"] --> AG["agent.py (OpenRouter Client + 3 Agent Profiles)"]
    AG --> E
    AG --> CA
    E --> PR["performance_results.csv"]
    E --> EH["evaluation_history.csv"]
    CA --> AC["agent_comparison.csv"]
    AC --> CS["comparison_agent.py (Ranking + Charts)"]
    CS --> ACS["agent_comparison_summary.csv"]
    CS --> EH
    CS --> PNG1["agent_*_comparison.png & accuracy_score.png"]
    PR --> REP["report.py (PDF & Chart Generator)"]
    ACS --> REP
    REP --> PDF["performance_report.pdf"]
    PR --> UI["dashboard.py (Streamlit Web Dashboard + Live Playground)"]
    AC --> UI
    ACS --> UI
    EH --> UI
    PDF --> UI
    AG --> UI
```

## Implemented Modules

- **[agent.py](agent.py)**: OpenRouter Chat Completions integration with `time.perf_counter()` latency timing, actual token extraction (`prompt_tokens`, `completion_tokens`, `total_tokens`), optional USD cost extraction, exponential-backoff retries, and three distinct agent profiles (`Concise Agent`, `Detailed Agent`, `Structured Analyst`).
- **[evaluator.py](evaluator.py)**: Evaluates `questions.json` against the default agent, computes word-level Precision/Recall/F1, Concept Accuracy, Pass Rate (`>= 60%`), Quality Score (`0–100`), Reliability (`success_rate`), and appends run summaries to `evaluation_history.csv`.
- **[compare_agents.py](compare_agents.py)**: Benchmarks all three OpenRouter agent profiles on identical questions and exports per-question results to `agent_comparison.csv`.
- **[comparison_agent.py](comparison_agent.py)**: Aggregates per-agent metrics, computes a transparent composite score and rank, logs run history, and saves `agent_comparison_summary.csv` plus comparison charts.
- **[report.py](report.py)**: Generates `performance_report.pdf` (Executive Summary, Response Time, Accuracy vs F1, Actual Token Consumption, and Multi-Agent Ranking) and PNG charts.
- **[dashboard.py](dashboard.py)**: Interactive 6-tab Streamlit dashboard (`Overview & Ranking`, `Multi-Agent Comparison`, `Accuracy & Metrics`, `Side-by-Side Responses`, `Token & Latency Analysis`, `History & Reports`) plus a **Live Agent Playground** in the sidebar.
- **[main.py](main.py)**: Orchestrates the full pipeline (`evaluator.py` -> `compare_agents.py` -> `comparison_agent.py` -> `report.py` -> `test_evaluator.py`).
- **[test_evaluator.py](test_evaluator.py)**: Unit tests covering metric math, accuracy scoring, dataset schema, mocked OpenRouter calls, error handling, and ranking logic.

## Evaluation Formulas

- **Concept Accuracy**: Fraction of expected domain `key_concepts` matched in the agent's answer (`Pass` if `>= 60%`).
- **Word-Level Precision / Recall / F1**: Multiset token overlap (`Counter`) between generated and expected answers.
- **Quality Score (`0–100`)**: `0.60 × Concept Accuracy + 0.25 × Recall + 0.15 × Conciseness`.
- **Composite Agent Score (`0–100`)**: `0.45 × Accuracy + 0.20 × Quality + 0.15 × Speed Efficiency + 0.10 × Token Efficiency + 0.10 × Reliability`.

## Local Setup & Execution (Windows PowerShell)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (copy .env.example to .env and add your key)
Copy-Item .env.example .env

# 4. Run full evaluation pipeline + tests
python main.py

# 5. Launch the Streamlit dashboard
streamlit run dashboard.py
```

## Cloud Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`.gitignore` excludes `.env` and `.venv`).
2. Open [share.streamlit.io](https://share.streamlit.io), select `ankithar-06/agentic-ai-evaluation`, branch `main`, and main file `dashboard.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   OPENROUTER_API_KEY = "your_key_here"
   OPENROUTER_MODEL = "openrouter/free"
   ```
4. Deploy and test the live URL.

## Limitations & Future Enhancements

- **Concept Matching vs. Semantic Embeddings**: Current concept accuracy uses deterministic keyword/stem matching; integrating embedding similarity or an LLM-as-a-Judge rubric would capture deeper semantic paraphrases.
- **Free-Tier Model Routing**: `openrouter/free` routes dynamically across available free models per request, which introduces natural latency variance across runs.
- **Dataset Scale**: `questions.json` currently contains 6 curated benchmark questions for fast live evaluation; supporting larger domain-specific JSON/CSV uploads in the UI is a natural next step.
