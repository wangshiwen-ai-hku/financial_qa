function toArray(value) {
  return Array.isArray(value) ? value : [];
}

export function normalizeArtifacts(artifacts) {
  return toArray(artifacts).map((artifact, index) => ({
    artifact_id: artifact.artifact_id || artifact.artifactId || `artifact_${index}`,
    artifact_type: artifact.artifact_type || artifact.artifactType || 'other',
    subtype: artifact.subtype || null,
    title: artifact.title || 'Untitled artifact',
    summary: artifact.summary || null,
    content: artifact.content || {},
    source: artifact.source || {},
    metadata: artifact.metadata || {},
    produced_by: artifact.produced_by || artifact.producedBy || null,
    step_id: artifact.step_id || artifact.stepId || null,
    reference_index: artifact.reference_index || artifact.referenceIndex || null,
  }));
}

export function normalizeExecutionPlan(plan) {
  if (!plan) return null;
  return {
    ...plan,
    steps: toArray(plan.steps).map((step) => ({
      ...step,
      id: step.id,
      executor_name: step.executor_name,
      executor_type: step.executor_type,
      goal: step.goal,
      depends_on: toArray(step.depends_on),
      parallel_group: step.parallel_group ?? null,
    })),
  };
}

export function normalizeExecutionTrace(trace) {
  return toArray(trace).map((step, index) => ({
    stepId: step.step_id || step.stepId || `trace_${index}`,
    sequence: step.sequence ?? index + 1,
    stage: step.stage || 'subagent',
    executorName: step.executor_name || step.executorName || 'unknown',
    executorType: step.executor_type || step.executorType || 'subagent',
    status: step.status || 'skipped',
    title: step.title || step.goal || step.executor_name || step.executorName || 'Untitled step',
    summary: step.summary || null,
    dependsOn: toArray(step.depends_on || step.dependsOn),
    parallelGroup: step.parallel_group || step.parallelGroup || null,
    whiteboxTrace: toArray(step.whitebox_trace || step.whiteboxTrace),
    rawOutput: step.raw_output || step.rawOutput
      ? {
          ...(step.raw_output || step.rawOutput),
          evidence_cards: normalizeEvidenceCards((step.raw_output || step.rawOutput)?.evidence_cards),
        }
      : null,
  }));
}

export function normalizeReasoning(reasoning) {
  return toArray(reasoning).map((item, index) => ({
    id: item.id || `reasoning_${index}`,
    stage: item.stage || 'unknown',
    kind: item.kind || 'log',
    content: item.content || '',
  }));
}

export function normalizeEvidenceCards(cards) {
  return toArray(cards).map((card, index) => ({
    id: card.id || `ev_${index}`,
    reference_index: card.reference_index || card.referenceIndex || index + 1,
    evidence_type: card.evidence_type || 'other',
    title: card.title || 'Untitled evidence',
    summary: card.summary || null,
    snippet: card.snippet || '',
    source_label: card.source_label || null,
    published_at: card.published_at || null,
    relevance: card.relevance || null,
    highlight_text: card.highlight_text || null,
    locator: card.locator || {},
    metadata: card.metadata || {},
  }));
}

export function normalizeVisualization(viz) {
  if (!viz) return null;
  return {
    type: viz.type || 'html_render',
    html_content: viz.html_content || '',
    description: viz.description || null,
    chart_type: viz.chart_type || null,
    title: viz.title || null,
  };
}

export function normalizeLayoutHints(hints) {
  if (!hints) return null;
  return {
    preferredLayout: hints.preferred_layout || 'two_column',
    answerPanelOrder: toArray(hints.answer_panel_order),
    evidenceTabs: toArray(hints.evidence_tabs),
    defaultExpandedTraceSteps: toArray(hints.default_expanded_trace_steps),
  };
}

export function normalizeWhiteboxPayload(whitebox) {
  if (!whitebox) return null;
  const runtime = whitebox.runtime || {};
  const artifacts = normalizeArtifacts(whitebox.artifacts || runtime.artifacts);
  return {
    runtime: {
      runId: runtime.run_id || runtime.runId || null,
      status: runtime.status || 'processing',
      executionPlan: normalizeExecutionPlan(runtime.execution_plan || runtime.executionPlan || whitebox.execution_plan || whitebox.executionPlan),
      steps: toArray(runtime.steps),
      events: toArray(runtime.events),
      reasoning: normalizeReasoning(runtime.reasoning || whitebox.reasoning),
      artifacts,
      layoutHints: normalizeLayoutHints(runtime.layout_hints || runtime.layoutHints || whitebox.layout_hints || whitebox.layoutHints),
    },
    artifacts,
    executionPlan: normalizeExecutionPlan(runtime.execution_plan || runtime.executionPlan || whitebox.execution_plan || whitebox.executionPlan),
    executionTrace: normalizeExecutionTrace(whitebox.execution_trace || whitebox.executionTrace),
    reasoning: normalizeReasoning(runtime.reasoning || whitebox.reasoning),
    evidenceCards: normalizeEvidenceCards(whitebox.evidence_cards || whitebox.evidenceCards),
    visualization: normalizeVisualization(whitebox.visualization),
    layoutHints: normalizeLayoutHints(runtime.layout_hints || runtime.layoutHints || whitebox.layout_hints || whitebox.layoutHints),
    toolCalls: toArray(whitebox.toolCalls),
  };
}
