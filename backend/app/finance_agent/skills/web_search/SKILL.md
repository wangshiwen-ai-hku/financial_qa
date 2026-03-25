# Web Search Skill

## Scope
This skill is only for `web-search-subagent`.
It handles:
- public news and web evidence
- recent events and announcements
- external corroboration when local or structured finance data is insufficient

## Allowed Tools
- `Web_Search_Tool`

## Preferred Usage
- Keep search queries close to the user intent.
- Default to `max_results=3`.
- Prefer highly relevant and recent evidence over broad coverage.

## Hard Rules
- Do not use local RAG tools.
- Do not use finance market data tools.
- Do not search the web when the plan only requires local knowledge or structured market data.
