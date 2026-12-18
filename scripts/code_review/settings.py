"""Settings for the Gemini code reviewer: models, limits, and which files are never sent for review."""
from typing import Tuple

# Newest free model first; the stable one takes over when it is unavailable or rate-limited
PRIMARY_MODEL = "gemini-4-hydrogen"
FALLBACK_MODEL = "gemini-3.8-flash"

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
REQUEST_TIMEOUT_SECONDS = 120

# Busy servers (503), timeouts and rate limits usually clear within a minute: each model gets up to 3 tries,
# waiting this long before each one
RETRY_WAITS_SECONDS: Tuple[float, ...] = (0, 20, 40)

# The whole review must finish inside this, so the CI job (20-minute limit) always ends with an honest summary
REVIEW_TIME_BUDGET_SECONDS = 12 * 60
MAX_OUTPUT_TOKENS = 32768

# Characters of prompt per request. Large changes are split into batches below this: smaller requests come back
# faster and are less often dropped by a busy free tier (roughly 3-4 characters per token for code)
MAX_BATCH_CHARS = 80_000
MAX_FINDINGS_PER_BATCH = 25

# Files nobody writes by hand, or data rather than code: reviewing them only uses up the free allowance
SKIP_PATTERNS: Tuple[str, ...] = (
    "*package-lock.json", "*.lock", "*.ipynb", "*.min.js", "*.map",
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.ico", "*.svg", "*.pdf", "*.woff", "*.woff2",
    "*.csv", "*.xlsx", "*.xls", "*.parquet",
    "examples/*", "eval/data/*", "eval/answer_keys/*", "eval/runs/*", "tests/sample_data/*",
)

# The project rules the reviewer checks against: the first of these that exists is used
RULES_FILES: Tuple[str, ...] = (".github/review_rules.md", "CLAUDE.md")

# Hidden markers in our GitHub comments, so a new push updates them instead of posting duplicates
SUMMARY_MARKER = "<!-- strata-gemini-review -->"
FINDING_MARKER = "<!-- strata-finding:{fingerprint} -->"
