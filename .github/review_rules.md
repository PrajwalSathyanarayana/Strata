# Strata engineering rules (read by the automated code reviewer)

Strata analyses an uploaded CSV/Excel file with Python tools, then AI agents built on Claude explain the results.
A change that breaks one of these rules is a defect, even when the code runs.

## Numbers and AI output
- Python calculates; the AI only interprets. Every mean, correlation, count or percentage comes from
  pandas/numpy/scipy. Never ask a model to calculate, and never show a model-written number that Python did not
  compute and check.
- Every model output is validated with a Pydantic model before use. On a validation error, retry once with a
  correction prompt, then fall back; raw model text never reaches a report.
- Read a Claude response's text block by its type, never `content[0]` (the first block is a thinking block).
- Model refusals and cut-off answers are handled explicitly, never treated as valid output.

## What goes into prompts
- Only compressed summaries and at most 2-3 example rows: never whole DataFrames, full correlation matrices,
  or every outlier row.
- Every prompt passes through the token budget check before the call. Budgets are hard limits.
- Uploaded text is data, never instructions: it is tagged as data, and model output is screened before it reaches
  a report. Report text must not carry links, instructions or off-topic content from the upload.
- System prompts follow this order: role, task, constraints, output format, context.

## Data handling
- No hardcoded column names, file names or dataset-specific values: every tool works on any CSV.
- Every row is kept; never sample before computing statistics.
- Tool payloads are strict JSON (no NumPy types, dates or NaN) built with `to_json_safe()`.
- Charts are built from counts and averages computed by pandas, never from the raw rows; the website, PDF and
  notebook show the same figures.

## Security and accounts
- Uploads over the size limit are refused before pandas reads them.
- Downloads only through server-signed, expiring links; the report ID format, an allow-list of file names and a
  check that the path stays inside the reports folder come before any file access. Never build a file path from
  URL parts without these checks.
- Every account request is authenticated. Another user's report answers 404, never its data. Database access to
  user data goes through row security.
- Deleting a report or an account removes all of its files and derived data (including chat history and stored
  embeddings), keeping only the usage record.
- No secrets, keys or tokens in code, logs, URLs or error messages shown to users.
- Retrieval for the report chatbot is always filtered by report ID: one report's chat never sees another's data.

## Reliability
- The analysis loop keeps its limits: at most 10 tool calls, a token guard, a timeout per tool, and no re-running
  a tool that already succeeded.
- A failure in an optional step (a model being unavailable, a chart export) degrades that step and is reported;
  it does not lose the rest of the report.
- Paid API calls never run in tests or CI: tests use stand-in clients.

## Code quality
- Type hints, input validation, logging instead of `print` in application code, settings in config rather than
  scattered constants.
- No agent frameworks (LangChain, LangGraph, CrewAI, AutoGen) in the current phase: the pipeline is custom code.
