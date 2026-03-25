# Visualization Skill

## Scope
This skill is only for `visualize-agent`.
It receives verified structured data from the orchestrator and returns HTML.

## Inputs
- finance API output already gathered upstream
- evidence-derived event markers already gathered upstream

## Output Contract
Return JSON only with:
- `chart_type`
- `title`
- `html_content`
- `description`
- `data_dependencies`
- `whitebox_trace`

## Hard Rules
- Do not call retrieval tools.
- Do not invent missing datapoints.
- Prefer a table when there are only a few values.
- The HTML must be directly embeddable and mobile-safe.
