function toArray(value) {
  return Array.isArray(value) ? value : [];
}

export function normalizeChunks(chunks) {
  return toArray(chunks).map((chunk, index) => ({
    id: chunk.id || `chunk_${index}`,
    sequence: chunk.sequence ?? index + 1,
    step_id: chunk.step_id || chunk.stepId || null,
    executor_name: chunk.executor_name || chunk.executorName || null,
    node_name: chunk.node_name || chunk.nodeName || 'unknown',
    namespace: toArray(chunk.namespace),
    model_name: chunk.model_name || chunk.modelName || null,
    kind: chunk.kind || 'text',
    content: chunk.content || '',
    tool_calls: toArray(chunk.tool_calls || chunk.toolCalls),
    parsed_payload: chunk.parsed_payload || chunk.parsedPayload || null,
    parsed_todos: toArray(chunk.parsed_todos || chunk.parsedTodos),
    tool_result: chunk.tool_result || chunk.toolResult || null,
  }));
}

export function normalizeSubagentMessages(messages) {
  return toArray(messages).map((item, index) => ({
    id: item.id || `subagent_message_${index}`,
    session_id: item.session_id || item.sessionId || null,
    step_id: item.step_id || item.stepId || null,
    actor: item.actor || 'unknown',
    sequence: item.sequence ?? index + 1,
    kind: item.kind || 'assistant',
    visibility: item.visibility || 'internal',
    content: item.content || '',
    activity_id: item.activity_id || item.activityId || null,
    subgraph_label: item.subgraph_label || item.subgraphLabel || null,
  }));
}

export function normalizeSubagentSessions(sessions) {
  return toArray(sessions).map((session, index) => ({
    session_id: session.session_id || session.sessionId || `session_${index}`,
    step_id: session.step_id || session.stepId || null,
    executor_name: session.executor_name || session.executorName || 'unknown',
    status: session.status || 'pending',
    message_ids: toArray(session.message_ids || session.messageIds),
    artifact_ids: toArray(session.artifact_ids || session.artifactIds),
    messages: normalizeSubagentMessages(session.messages),
  }));
}

export function normalizeArtifacts(artifacts) {
  return toArray(artifacts).map((artifact, index) => ({
    artifact_id: artifact.artifact_id || artifact.artifactId || `artifact_${index}`,
    cite_key: artifact.cite_key || artifact.citeKey || null,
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
          chunks: normalizeChunks((step.raw_output || step.rawOutput)?.chunks),
          subagent_messages: normalizeSubagentMessages((step.raw_output || step.rawOutput)?.subagent_messages),
          subagent_session: (step.raw_output || step.rawOutput)?.subagent_session || (step.raw_output || step.rawOutput)?.subagentSession || null,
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
    cite_key: card.cite_key || card.citeKey || null,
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
      rawRuntimeEvents: normalizeChunks(runtime.raw_runtime_events || runtime.rawRuntimeEvents),
      subagentSessions: normalizeSubagentSessions(runtime.subagent_sessions || runtime.subagentSessions),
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
