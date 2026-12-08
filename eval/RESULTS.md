# Strata v1.0.0: evaluation results

Measured in December 2026 on the benchmark described in [README.md](README.md): 25 real, openly licensed
datasets, 10 copies with one planted problem each, and Claude Opus 5.5 with its code-execution tool as the
comparison. Every number below comes from a run file; nothing is estimated.

## In short

- **Coverage:** on the 12 comparison datasets, Strata's reports stated **56 of 67 (83.6%)** of the facts a
  careful analysis must cover; Claude Opus with code execution stated **35 of 67 (52.2%)**.
- **Repeatability:** run 3 times on the same file, Strata's reports stated the same facts with an average
  overlap of **0.947**; Claude's **0.640**.
- **Target found without being told:** Strata **21/21** datasets.
- **Number accuracy:** **0.993** (DeepEval Faithfulness, 23 reports); on the 11 files scored for both sides,
  Strata 0.989, Claude 0.974.
- **Where Claude did better:** planted problems stated **10/10 vs 8/10**, the blind "which report would you
  rather receive" judgement (**Claude 8, Strata 0, ties 4**), and speed (median **52 s vs 109 s**).
- **Cost:** a median **$0.21** per Strata report.

## Strata vs Claude, the same files

Claude Opus 5.5 (effort medium) with its code-execution tool was given each file and asked for the same parts
as Strata's report. Both started blind: no target, nothing about the answer keys or planted problems.

| Measure | Files | Strata | Claude |
|---|---|---|---|
| Must-find facts stated (blind fact check) | 12 datasets | **56/67 (83.6%)** | 35/67 (52.2%) |
| Planted problems stated (blind fact check) | 10 fault copies | 8/10 | **10/10** |
| Documented target named | 9 with a target | **9/9** | 8/9 |
| Documented problem type named | 10 with one | **8/10** | 7/10 |
| Same target in all 3 runs | 5 repeated datasets | 5/5 | 5/5 |
| Same problem type in all 3 runs | 5 repeated datasets | 5/5 | 5/5 |
| Fact overlap between runs (1.0 = the same facts each run) | 5 repeated datasets | **0.947** | 0.640 |
| Number accuracy (DeepEval Faithfulness) | 11 scored for both | **0.989** | 0.974 |
| Blind preference, judged in both orders | 12 pairs | 0 wins | **8 wins** (4 ties) |
| Cost | 22 files | $4.94 | **$3.87** |
| Median time per report | 22 files | 108.6 s | **52.1 s** |

Fact overlap per dataset (Strata vs Claude): Adult 1.0 vs 0.556, Air Quality 1.0 vs 0.556, Bike Sharing 0.867
vs 0.444, Titanic 0.867 vs 0.867, Wine Quality 1.0 vs 0.778. Facts stated in each of the 3 runs on Adult:
Strata 5, 5, 5 of 5; Claude 1, 1, 3 of 5.

## Strata on all 25 datasets

| Measure | Result |
|---|---|
| Files analysed | 24/24 |
| Oversized file (Household Power, 127 MB) refused before anything ran | yes |
| Documented target picked without being told | 21/21 |
| Documented problem type | 20/22 |
| Must-find facts, exact-name rule (free check, Strata only) | 103/115 (89.6%) |
| Row count read as documented | 22/24 |
| Number accuracy, DeepEval Faithfulness | 0.993 (23 of 24 reports scored) |
| Insight quality, DeepEval G-Eval rubric (0 to 1) | 0.758 (24 reports; range 0.6 to 0.8) |
| Cost | $9.90 for 45 uploads; median $0.21 a report |
| Time | median 109 s a report; longest 294 s |

Problem type: Wine Quality was called classification (documented as regression; Claude did the same), and
Wholesale Customers was given Channel as a target instead of grouping. Row count: SMS Spam was read as 5,572
rows (5,574 in the file); Air Quality kept its 114 empty trailing rows, reported as "entirely empty".

## What Strata missed, and why

The 11 must-find facts Strata did not state come from three causes:

1. **Codes that mean "missing" (7 facts, Air Quality).** The documented `-200` code is read as a real number,
   so three columns show 114 missing values instead of about 1,640 to 1,680, and four strong relationships are
   measured on the coded values. Claude's report caught `-200`.
2. **More near-duplicate columns than a report lists (3 facts, Communities and Crime, 128 columns).** Dozens of
   column pairs are correlated above 0.99; the report names some of them.
3. **Negative values with a meaning (1 fact, Online Retail).** Invoices starting with "C" are cancellations
   with negative quantities; the report does not connect the two.

Of the 10 planted problems, Strata did not state two: **dates written day first** (read correctly, from
2011-01-01 to 2012-12-31, but not mentioned) and **duplicate rows** (Strata has no duplicate-row check).
It did state the constant column, which it has no dedicated check for.

## How the numbers were measured

- **Answer keys** were computed by pandas with fixed rules written before any Strata run, plus quirks from each
  dataset's own documentation, each checked on the file ([README.md](README.md)).
- **Blind fact check** (`eval/fact_check.py`): Claude Haiku 5.5 read one report at a time, labelled only "the
  report", with that file's facts. A "yes" counted only if the sentence it quoted was found in the report by
  Python. All 109 "yes" answers passed that check. The free exact-name rule was not used for the comparison:
  Strata quotes exact column names and Claude summarises, so the rule favoured Strata.
- **Human check of the fact check:** a person checked 20 of the judge's answers. **16 agreed (80%), Cohen's
  kappa 0.60.** All 4 disagreements were on Claude's reports: in 3 the judge said "no" where the person found
  the fact stated, in 1 the judge credited a statement about a group of columns that the person did not.
- **Number accuracy:** DeepEval FaithfulnessMetric with Claude Haiku as judge, checking each side's findings
  against the same facts: the summaries Strata's analysis tools computed from that file.
- **Blind preference:** DeepEval Arena G-Eval, Claude Haiku as judge, the reports labelled A and B, every pair
  judged twice with the order swapped; a win counts only when both orders agree.
- **Repeatability:** Strata and Claude each analysed Titanic, Adult, Wine Quality, Bike Sharing and Air
  Quality 3 times; the same blind fact check read every run.

## Limits

- One comparison model (Claude Opus 5.5 with code execution, effort medium) and one prompt.
- The judge for the fact check and DeepEval metrics is Claude Haiku 5.5; its agreement with the human check is
  stated above.
- Number accuracy could not be scored on Communities and Crime: the judge returned invalid JSON twice on that
  report (128 columns).
- Two of Strata's repeat runs finished after the runner's 15-minute wait, most likely because the computer
  paused (the runner's own clock jumped 9 and 18 minutes between 2-second checks). Both saved complete reports;
  they are scored, and left out of the time figures.
- The causes above were found by studying this benchmark. Improvements based on them need new datasets to be
  measured fairly.

## Cost of the evaluation

| Run | Cost |
|---|---|
| Strata, 45 uploads | $9.90 |
| Claude baseline, 22 files | $3.87 |
| Claude repeats, 10 files | $2.10 |
| Judges (fact check, false-alarm check, repeatability check, DeepEval) | $0.29 |
| Titanic trial run (both sides) | $0.71 |
| **Total** | **$16.87** |

## Reproducing it

The commands are in [README.md](README.md#reproducing-it). The run folders (reports, scores and judge answers)
stay local; the scripts, the dataset list and the rules are in this repository.
