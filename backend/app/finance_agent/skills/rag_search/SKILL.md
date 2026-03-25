# RAG Search Skill

## Scope
This skill is only for `rag-search-subagent`.
It handles:
- company background and history from local files
- financing history, funding rounds, historical milestones
- local report and filing retrieval
- knowledge-style financial explanations grounded in the local corpus

## Allowed Tools
- `Local_RAG_Tool`

## Preferred Usage
- Preserve original company names, years, round names, and financial terms.
- Prefer concise, anchored query decomposition over aggressive rewriting.
- If the user question contains a company and a year, keep both in the retrieval query.
- Use metadata filters such as `company` or `year` only when they are clearly extractable.

## Hard Rules
- Do not use web search tools.
- Do not use finance market data tools.
- Do not invent facts beyond the local evidence.
