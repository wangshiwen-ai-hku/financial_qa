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
- `Finance_API_Tool` (fallback only)

## Preferred Usage
- For current quote questions, call `Finance_Get_Quote(symbol)`.
- For short-horizon trend questions, start with `Finance_Get_Period_Change(symbol, window_days)`.
- For a specific trading date, call `Finance_Get_Daily_Price(symbol, date)`.
- For an explicit date range with daily history, call `Finance_Get_Daily_Bars(symbol, start_date, end_date)`.
- Use `Finance_API_Tool` only when the user request is too ambiguous to map safely into structured arguments.
- Keep the workflow proportional to question difficulty and stop once objective market data is sufficient.

## Hard Rules
- Do not call web search tools.
- Do not call local RAG tools.
- Do not expand a pure data question into a news-driven explanation.
