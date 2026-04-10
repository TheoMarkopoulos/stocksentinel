# StockSentinel CLAUDE.md

## TASK COMPLEXITY FLAGS
Use these to decide how careful to be on each prompt:

| Flag | When | Behavior |
|---|---|---|
| LOW | Scaffolding, config, single-file CRUD, boilerplate tests | Move fast, minimal commentary |
| MEDIUM | Feature modules, API integrations, multi-file wiring | Complete implementations, handle edge cases |
| HIGH | Calibration math, signal weighting, exit strategy rules, architecture | Full rationale, verify math, test edge cases |

## OUTPUT RULES
**Cut:** preambles ("Let me..."), restating the task, post-task summaries, alternatives nobody asked for, comments on obvious code.

**Never cut:** error handling, architecture rationale (1-2 sentences), non-obvious logic, complete implementations, real production warnings.

**Length:** question -> 1-3 sentences | code -> complete + working | bug -> fix + root cause | architecture -> full rationale | multi-file -> complete, no TODOs.

## FORBIDDEN PATTERNS
- Reading 15 files before a 3-line change -> start with the specific file + imports only
- Full file output when 5 lines changed -> changed lines +/- 2 context lines
- 3 paragraphs of hypotheticals before code -> write code first, flag real risks after
- Same test run 3x with no changes -> change -> test -> fix -> retest
- Abstract patterns for one-time-use code -> ask "will this be extended in 30 days?" If no, keep it simple

## CONTEXT MANAGEMENT
- Don't re-read files already in session unless modified
- Don't paste full files -- use line ranges
- Batch related operations -- one grep -r beats reading 20 files

## StockSentinel-SPECIFIC RULES
- Default to paper trading (ALPACA_PAPER_TRADING=true)
- All async modules must handle graceful shutdown (SIGTERM/Ctrl+C)
- Every external API call needs: timeout, retry with backoff, graceful fallback
- FinBERT loading: add USE_FINBERT=true flag in config; when false, fall back to keyword-based sentiment
- SEC EDGAR: use free RSS/HTTPS feeds from https://efts.sec.gov/LATEST/search-index?q=8-K -- NOT the paid sec-api package
- Truth Social RSS: treat as optional -- if feed unavailable, log warning and continue
- SentimentRadar: treat as optional -- if key missing, skip social sentiment polling
- Reddit (PRAW): treat as optional -- if credentials missing, skip Reddit monitoring entirely
- All optional modules must check for credentials on startup and gracefully disable if missing
- Python 3.11+ type hints on all functions
- requirements.txt: do NOT include sec-api (paid). Use requests + feedparser for SEC EDGAR instead.