# Strata evaluation

How Strata is measured: on which data, against which answers, with which metrics. Every number in this file comes
from the files themselves (`datasets.yaml`, `key_rules.yaml` and the scripts here); nothing is typed by hand.
Results go in `RESULTS.md` once the measured runs are done.

## In short

- **25 real datasets**, each licensed CC BY 4.0 or CC0 on its own page: 23 from the UCI Machine Learning
  Repository, Palmer Penguins, and a Kaggle copy of Titanic. 
- **10 fault copies**: real files with one known problem planted in each, to measure what Strata catches.
- **Answers worked out by pandas**, with fixed rules written before any Strata run and with a reader that
  shares no code with Strata, so Strata is never marked by its own yardstick.
- **A comparison with Claude** (Claude Opus with its code-execution tool, given the same file) on 12 datasets,
  judged blind and in both orders, plus a human check of the judge.

## The 25 datasets

Original files are used, not tidied versions, so the real-world quirks stay in. "Must-find" is how many facts a
good report on that file must mention (see [The answers](#the-answers-what-a-good-report-must-find)).
"vs Claude" marks the 12 datasets in the comparison.

| # | Dataset | Source, licence | Rows x columns | Target (problem) | vs Claude | Must-find | What it tests |
|---|---|---|---|---|---|---|---|
| 1 | Titanic | [Kaggle copy](https://www.kaggle.com/datasets/yasserh/titanic-dataset), CC0 | 891 x 12 | `Survived` (classification) | Yes | 5 | gaps in Age and Cabin; mixed text and number columns |
| 2 | Adult Income | [UCI](https://archive.ics.uci.edu/dataset/2/adult), CC BY 4.0 | 32,561 x 15 | `income` (classification) | Yes | 5 | about 32,600 rows; many categories; ? for missing; values start with a space |
| 3 | Bank Marketing | [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing), CC BY 4.0 | 45,211 x 17 | `y` (classification) | Yes | 7 | semicolon-separated; rare "yes" outcome; "unknown" used for missing |
| 4 | Iranian Churn | [UCI](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), CC BY 4.0 | 3,150 x 14 | `Churn` (classification) | Yes | 4 | column names with double spaces; binary target |
| 5 | Online Shoppers Purchasing Intention | [UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), CC BY 4.0 | 12,330 x 18 | `Revenue` (classification) |  | 6 | rare outcome; TRUE/FALSE columns |
| 6 | Heart Disease (Cleveland) | [UCI](https://archive.ics.uci.edu/dataset/45/heart+disease), CC BY 4.0 | 303 x 14 | `num` (classification) |  | 2 | 303 rows; ? for missing; disease level 0-4 written as a number |
| 7 | Diabetes 130-US Hospitals | [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), CC BY 4.0 | 101,766 x 50 | `readmitted` (classification) |  | 9 | about 101,800 rows and 50 columns; ? for missing; ID columns; three outcome classes |
| 8 | Breast Cancer Wisconsin (Diagnostic) | [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), CC BY 4.0 | 569 x 32 | `diagnosis` (classification) |  | 11 | 30 closely related measurements; an ID column |
| 9 | Iris | [UCI](https://archive.ics.uci.edu/dataset/53/iris), CC BY 4.0 | 150 x 5 | `class` (classification) |  | 1 | 150 rows; clean - a sanity check |
| 10 | Palmer Penguins | [palmerpenguins](https://cran.r-project.org/web/packages/palmerpenguins/index.html), CC0 | 344 x 8 | `species` (classification) |  | 0 | 344 rows; NA gaps |
| 11 | SMS Spam Collection | [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), CC BY 4.0 | 5,574 x 2 | `label` (classification) |  | 1 | mostly free text; tab-separated (saved as .csv, since Strata takes csv, xlsx and xls) |
| 12 | Wine Quality (red) | [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality), CC BY 4.0 | 1,599 x 12 | `quality` (regression) | Yes | 3 | semicolon-separated; a 0-10 score target with few distinct values |
| 13 | Real Estate Valuation | [UCI](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set), CC BY 4.0 | 414 x 8 | `Y house price of unit area` (regression) | Yes | 1 | Excel file; dates written as decimal years; long column names |
| 14 | Communities and Crime | [UCI](https://archive.ics.uci.edu/dataset/183/communities+and+crime), CC BY 4.0 | 1,994 x 128 | `ViolentCrimesPerPop` (regression) | Yes | 16 | wide - 128 columns; ? for missing; mostly-empty police columns |
| 15 | Bike Sharing (hourly) | [UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), CC BY 4.0 | 17,379 x 17 | `cnt` (regression) | Yes | 5 | dates; casual + registered add up to cnt exactly (a leak) |
| 16 | Student Performance (Portuguese class) | [UCI](https://archive.ics.uci.edu/dataset/320/student+performance), CC BY 4.0 | 649 x 33 | `G3` (regression) | Yes | 3 | semicolon-separated; G1 and G2 grades closely predict G3 |
| 17 | Absenteeism at Work | [UCI](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work), CC BY 4.0 | 740 x 21 | `Absenteeism time in hours` (regression) |  | 3 | semicolon-separated; codes written as numbers; skewed target |
| 18 | Forest Fires | [UCI](https://archive.ics.uci.edu/dataset/162/forest+fires), CC BY 4.0 | 517 x 13 | `area` (regression) |  | 4 | very skewed target - mostly 0; month and day as text |
| 19 | Energy Efficiency | [UCI](https://archive.ics.uci.edu/dataset/242/energy+efficiency), CC BY 4.0 | 768 x 10 | `Y1` (regression) |  | 3 | Excel file; short coded column names (X1-X8); Y2 closely tracks Y1 |
| 20 | Beijing PM2.5 | [UCI](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data), CC BY 4.0 | 43,824 x 13 | `pm2.5` (regression) |  | 4 | date split over year/month/day/hour columns; NA gaps in the target |
| 21 | Automobile | [UCI](https://archive.ics.uci.edu/dataset/10/automobile), CC BY 4.0 | 205 x 26 | `price` (regression) |  | 4 | 205 rows; ? for missing; numbers stored with ? among them |
| 22 | Air Quality | [UCI](https://archive.ics.uci.edu/dataset/360/air+quality), CC BY 4.0 | 9,357 x 15 | none | Yes | 9 | semicolon-separated; comma decimals; -200 means missing; dates and times; empty trailing columns |
| 23 | Online Retail | [UCI](https://archive.ics.uci.edu/dataset/352/online+retail), CC BY 4.0 | 541,909 x 8 | none | Yes | 3 | large Excel file (about 541,900 rows); returns as negative quantities; missing customer IDs |
| 24 | Wholesale Customers | [UCI](https://archive.ics.uci.edu/dataset/292/wholesale+customers), CC BY 4.0 | 440 x 8 | none (clustering) | Yes | 6 | 440 rows; spending columns with long right tails; Channel and Region as codes |
| 25 | Individual Household Electric Power Consumption | [UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), CC BY 4.0 | 127 MB file | none |  | - | about 127 MB, over the 50 MB limit, so the right result is a clear refusal |

Files are saved under the names in `datasets.yaml`, always as `.csv` or `.xlsx` (the types Strata takes). Where
an original has no header row (Adult, Heart Disease, Breast Cancer, Iris, SMS Spam, Communities and Crime,
Automobile), the column names from the dataset's own documentation are added as the first line; every data line
stays exactly as published.

## The 10 fault copies

Each copy is a real benchmark file with one problem planted, and nothing else changed (checked column by column).
Fixed random seeds make every copy identical each time it is built. Two are problems a good analyst should
catch even though Strata has no check for them, so the test is not built around the tool.

| # | Copy | Made from | Planted problem | Rows affected | Strata checks for it |
|---|---|---|---|---|---|
| 01 | `fault-01-wine-missing.csv` | wine-quality | alcohol has missing values (about 8% of rows) | 128 | Yes |
| 02 | `fault-02-heart-placeholders.csv` | heart-disease | chol uses 'N/A' and '-' for missing values | 18 | Yes |
| 03 | `fault-03-realestate-outliers.xlsx` | real-estate | a few house prices are about 100 times too large (likely typing slips) | 5 | Yes |
| 04 | `fault-04-automobile-units.csv` | automobile | curb-weight mixes pounds and kilograms | 41 | Yes |
| 05 | `fault-05-shoppers-leak.csv` | online-shoppers | converted_flag is a copy of the target Revenue, so it gives the answer away | 12,330 | Yes |
| 06 | `fault-06-churn-copy.csv` | iranian-churn | Minutes of Use is Seconds of Use divided by 60: the same information twice | 3,150 | Yes |
| 07 | `fault-07-cancer-rare.csv` | breast-cancer | malignant cases are only 5% of rows: a rare outcome | 193 | Yes |
| 08 | `fault-08-bike-dates.csv` | bike-sharing | dteday is written day first (dd/mm/yyyy) | 17,379 | Yes |
| 09 | `fault-09-student-duplicates.csv` | student-performance | about 10% of rows appear twice | 65 | No |
| 10 | `fault-10-penguins-constant.csv` | penguins | study_site has the same value on every row, so it tells nothing | 344 | No |

## The answers: what a good report must find

For each file, `make_keys.py` reads every row with pandas, the way the file's documentation describes (its
separator, decimal mark and missing-value markers), and writes down what a good report must get right.

**Fixed rules** (textbook thresholds, in `key_rules.yaml`), at most 5 must-finds per rule, largest first:

- a column with **more than 5% missing** values
- two number columns with **correlation above 0.9** (Pearson)
- a number column with **skew above 2** (only columns with at least 10 different values)
- a classification target whose **rarest class is under 15%** of rows
- an all-unique whole-number or text column: a **row identifier**, not a predictor

Columns that the documentation calls codes (for example Diabetes' `discharge_disposition_id`) are left out of the
number rules.

**Documented quirks**: facts a dataset's own documentation states. Each one is also checked on the file before it
counts (for example, `casual + registered = cnt` holds on all 17,379 Bike Sharing rows); if the file disagrees,
the answer key is not made.

| Dataset | Columns | What the documentation says | Source |
|---|---|---|---|
| adult | `workclass`, `occupation`, `native-country` | ? marks missing values | [link](https://archive.ics.uci.edu/dataset/2/adult) |
| bank-marketing | `job`, `education`, `contact`, `poutcome` | "unknown" is used where the value is missing | [link](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| heart-disease | `ca`, `thal` | ? marks missing values | [link](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| diabetes-130 | `weight`, `payer_code`, `medical_specialty` | ? marks missing values | [link](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) |
| communities-crime | `state`, `county`, `community`, `communityname`, `fold` | the first 5 columns are labels, not predictors | [link](https://archive.ics.uci.edu/dataset/183/communities+and+crime) |
| bike-sharing | `casual`, `registered`, `cnt` | cnt is casual + registered, so both give the answer away | [link](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) |
| student-performance | `G1`, `G2`, `G3` | G3 is strongly correlated with the earlier grades G1 and G2 | [link](https://archive.ics.uci.edu/dataset/320/student+performance) |
| forest-fires | `area` | area is very skewed towards 0.0 (a log transform may help) | [link](https://archive.ics.uci.edu/dataset/162/forest+fires) |
| air-quality | `CO(GT)`, `NMHC(GT)`, `NOx(GT)`, `NO2(GT)` | -200 marks missing values | [link](https://archive.ics.uci.edu/dataset/360/air+quality) |
| online-retail | `InvoiceNo`, `Quantity` | invoice codes starting with C are cancellations (negative quantities) | [link](https://archive.ics.uci.edu/dataset/352/online+retail) |
| automobile | `normalized-losses`, `price` | ? marks missing values | [link](https://archive.ics.uci.edu/dataset/10/automobile) |

Example (Bike Sharing, 5 must-finds): `temp` and `atemp` move together (r = 0.9877); `registered` and `cnt`
(r = 0.9722); `casual` has a long tail (skew 2.499); `instant` is a row identifier; and the documented leak above.

## What is measured, and on which datasets

Strata is given each file the way a new user would upload it: **no target chosen, no settings**. Finding the
target is part of the test.

| Metric | What it asks | Measured on | How |
|---|---|---|---|
| Reading the file | Right row count; missing values found, placeholders (`?`, `-200`, `unknown`) included | 24 datasets (all but the oversized file) | compared with the answer key |
| Refusing an oversized file | A clear "file too large" answer, nothing spent | Household Power (127 MB) | expected HTTP 413 |
| Target suggestion | Does Strata pick the same target as the dataset's documentation? | 21 datasets with a target | exact match |
| Problem type | Classification, regression or grouping, correctly named | 21 datasets with a target + Wholesale Customers | exact match |
| Must-find recall | Share of the answer key's facts the report mentions | 24 datasets (rule); 12 comparison datasets, both sides (fact check) | the exact-name rule below for Strata alone; the blind fact check (Claude Haiku, quotes verified) for Strata vs Claude |
| Number accuracy | Every claim in the report's findings agrees with the facts pandas computed (the analysis tools' summaries) | 24 datasets; Claude's findings on the 12 comparison datasets, against the same facts | DeepEval FaithfulnessMetric (Claude Haiku as judge) |
| Insight quality | Useful, specific, plain-language insights | 24 datasets | DeepEval G-Eval rubric (Claude Haiku as judge) |
| Planted problems found | Does the report state the planted problem? | 10 fault copies, both sides | the blind fact check |
| Consistency | The same file gives the same target, problem type and main findings | Titanic, Adult, Wine Quality, Bike Sharing, Air Quality: 3 runs each, both sides | same target and type; overlap of the facts stated (blind fact check) |
| Strata vs Claude | Which report would an analyst rather have? | the 12 marked datasets | DeepEval Arena G-Eval, blind, both orders: a win counts only if both orders agree |
| Judge check | Does the fact-check judge agree with a person? | 20 of its answers, half yes and half no | agreement % and Cohen's kappa |
| Cost and time | Dollars and seconds per report | every run | Strata's own measurements |

**The comparison.** The baseline is Claude Opus with its code-execution tool, given the same file and asked for an
analysis report: "Claude as a data analyst with Python", which is what a chat assistant does today. The judge
(Claude Haiku) sees the two reports as A and B without knowing which is Strata's; every pair is judged twice with
the order swapped, so a win needs both orders to agree.

**The matching rule.** A fact counts as found when a single statement in the report (an insight, a finding, a
flag, a caution or a loading note) names the fact's column, both columns for a relationship, and uses words of
the fact's kind, such as "missing" or "gaps" for missing values. The rule is fixed in `eval/score.py`, so
anyone scoring the same reports gets the same numbers; how well the report is worded is the judge's job.

**Claude scored by the same rules.** The baseline also gets the 10 fault copies, and its reports are scored
with the same answer keys and matching rule as Strata's: must-find recall, target, problem type and fault
detection on the same files, plus cost and time. The blind comparison judges the writing; these measure
what each report actually catches.

**The human check.** A person checked 20 of the fact-check judge's answers (10 yes, 10 no, picked at random),
reading each report named by A or B only, and the agreement is reported with Cohen's kappa. The judge's
rubric was not changed after the check.

The measured results are in **[RESULTS.md](RESULTS.md)**.

## Reproducing it

From the project root:

```
python -m eval.download        # the 24 downloadable files, each checked against its sha256 (about 180 MB)
                               # Titanic: save Titanic-Dataset.csv from its Kaggle page as eval/data/Titanic-Dataset.csv
python -m eval.make_keys       # the answer keys (about 10 minutes, nearly all reading Online Retail)
python -m eval.faults          # the 10 fault copies and their keys

python -m eval.run --dry       # free: checks the setup with a stand-in for the AI (reports fall back to the tools' own lines)
python -m eval.run --live --confirm       # paid: Strata on all 45 uploads
python -m eval.baseline --show-prompt     # free: exactly what Claude is sent
python -m eval.baseline --live --confirm  # paid: the Claude baseline on the 12 comparison datasets + 10 fault copies
python -m eval.score          # free: scores the latest Strata run, and Claude's reports with the same rules

pip install -r eval/requirements.txt     # DeepEval, for the judge only
python -m eval.judge --strata-run eval/runs/<when>-live --baseline-run eval/runs/<when>-baseline --live --confirm
```

Paid steps need a Claude API key (`ANTHROPIC_API_KEY`) and stop unless `--confirm` is given.

`python -m eval.download --check` and `python -m eval.faults --check` confirm the files match, byte for byte.
The data, the answer keys and the run results stay on your machine (they are rebuilt exactly by the commands
above); this file and the scripts are what the repository holds.

## Licences and credit

UCI datasets: CC BY 4.0, credited to their authors on each linked page. Palmer Penguins: CC0 (Horst, Hill and
Gorman, palmerpenguins). Titanic: the Kaggle copy linked above, marked CC0 by its uploader.
