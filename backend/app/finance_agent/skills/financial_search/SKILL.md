# Finance Data Skill

## Scope
This skill is only for `finance-data-subagent`.
It handles:
- current quote queries
- 7/30 day change and trend queries
- specific-date or date-range historical price queries
- optional time-series preparation for downstream visualization

It does not handle:
- local knowledge-base retrieval
- public web/news search
- causal interpretation based on external events

## Allowed Tools
- `Finance_Get_Quote`
- `Finance_Get_Period_Change`
- `Finance_Get_Daily_Price`
- `Finance_Get_Daily_Bars`

## Preferred Usage
- For current quote questions, call `Finance_Get_Quote(symbol)`.
- For short-horizon trend questions without daily breakdown needs, call `Finance_Get_Period_Change(symbol, window_days)` only.
- For short-horizon trend questions that explicitly ask for daily breakdown, table, series, or chart-ready data, call `Finance_Get_Daily_Bars(symbol, start_date, end_date)` once and stop.
- For a specific trading date, call `Finance_Get_Daily_Price(symbol, date)`.
- For an explicit date range with daily history, call `Finance_Get_Daily_Bars(symbol, start_date, end_date)`.
- Keep the workflow proportional to question difficulty and stop once objective market data is sufficient.
- Do not call both `Finance_Get_Period_Change` and `Finance_Get_Daily_Bars` unless the user explicitly needs both aggregate trend and daily breakdown and one call cannot supply the missing field.
- Do not call `Finance_Get_Quote` after `Finance_Get_Daily_Bars` if the requested range already includes the latest trading day and the answer can be derived from the returned bars.
- Prefer returning one strong finance artifact with `cite_key`, summary, and optional `series`, rather than several near-duplicate artifacts.

## Hard Rules
- Do not call web search tools.
- Do not call local RAG tools.
- Do not expand a pure data question into a news-driven explanation.
- Do not emit multiple finance artifacts that repeat the same symbol/range with only minor wording differences.
