/**
 * useFinanceChatStream — manages SSE lifecycle and whitebox state
 */
import { useState, useRef, useCallback } from 'react';
import { chatOnce, streamChat } from '../api/financeChat';
import {
  normalizeArtifacts,
  normalizeEvidenceCards,
  normalizeExecutionPlan,
  normalizeExecutionTrace,
  normalizeReasoning,
  normalizeVisualization,
  normalizeWhiteboxPayload,
} from '../api/whiteboxNormalizer';

const INITIAL_WHITEBOX = {
  runtime: null,
  artifacts: [],
  executionPlan: null,
  executionTrace: [],
  reasoning: [],
  evidenceCards: [],
  visualization: null,
  layoutHints: null,
  toolCalls: [],
};

/**
 * Create a fresh message state object
 */
function createMessage(role, content = '') {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    status: role === 'user' ? 'completed' : 'idle',
    answerMarkdown: '',
    contentBlocks: [],
    whitebox: { ...INITIAL_WHITEBOX },
    rawEvents: [],
    warnings: [],
  };
}

function matchesRequest(data, requestId) {
  if (!requestId) return false;
  return (data?.request_id || data?.requestId || null) === requestId;
}

function upsertTraceStep(trace, incoming) {
  const existingIndex = trace.findIndex((item) => item.stepId === incoming.stepId);
  if (existingIndex === -1) return [...trace, incoming];
  const next = [...trace];
  next[existingIndex] = { ...next[existingIndex], ...incoming };
  return next;
}

function appendStepActivity(trace, stepId, activity) {
  return trace.map((item) => {
    if (item.stepId !== stepId) return item;
    const existingActivities = item.rawOutput?.activities || [];
    return {
      ...item,
      rawOutput: {
        ...(item.rawOutput || {}),
        activities: [...existingActivities, activity],
      },
    };
  });
}

function mergeEvidenceCards(existing, incoming) {
  const merged = [...existing];
  const seen = new Set(existing.map((card) => card.id));
  incoming.forEach((card) => {
    if (!seen.has(card.id)) {
      merged.push(card);
      seen.add(card.id);
    }
  });
  return merged;
}

export function useFinanceChatStream() {
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef(null);
  const activeRequestIdRef = useRef(null);

  const updateAssistantMessage = useCallback((requestId, updater) => {
    setMessages((prev) => {
      const copy = [...prev];
      const assistantIndex = copy.findIndex((item) => item.role === 'assistant' && item.requestId === requestId);
      if (assistantIndex >= 0) {
        copy[assistantIndex] = typeof updater === 'function'
          ? updater(copy[assistantIndex])
          : { ...copy[assistantIndex], ...updater };
      }
      return copy;
    });
  }, []);

  const hasUsefulAssistantContent = useCallback((msg) => {
    return Boolean(
      (msg.answerMarkdown && msg.answerMarkdown.trim()) ||
      msg.whitebox?.executionPlan ||
      (msg.whitebox?.executionTrace?.length ?? 0) > 0 ||
      (msg.whitebox?.evidenceCards?.length ?? 0) > 0
    );
  }, []);

  const fallbackToNonStreaming = useCallback(async (query, options, requestId, errorMessage) => {
    try {
      const fallback = await chatOnce({
        requestId,
        query,
        thinkingMode: options.thinkingMode ?? true,
        enableLocalRag: options.enableLocalRag ?? true,
        enableFinanceData: options.enableFinanceData ?? true,
        enableWebSearch: options.enableWebSearch ?? false,
        enableVisualization: options.enableVisualization ?? false,
      });
      if (activeRequestIdRef.current !== requestId) {
        return false;
      }
      updateAssistantMessage(requestId, (msg) => ({
        ...msg,
        status: 'completed',
        requestId,
        answerMarkdown: fallback.answer_markdown || msg.answerMarkdown || '',
        contentBlocks: fallback.content_blocks || msg.contentBlocks || [],
        whitebox: normalizeWhiteboxPayload(fallback.whitebox) || msg.whitebox,
        rawEvents: [...msg.rawEvents, { event: 'fallback_completed', data: fallback }],
        warnings: errorMessage ? [...(msg.warnings || []), `流式中断，已自动切换为稳定模式：${errorMessage}`] : msg.warnings,
      }));
      return true;
    } catch {
      return false;
    }
  }, [updateAssistantMessage]);

  const sendMessage = useCallback(async (query, options = {}) => {
    if (!query.trim() || isStreaming) return;

    // Abort previous stream
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const requestId = crypto.randomUUID();
    activeRequestIdRef.current = requestId;

    const userMsg = createMessage('user', query);
    const assistantMsg = createMessage('assistant');
    assistantMsg.status = 'processing';
    userMsg.requestId = requestId;
    assistantMsg.requestId = requestId;

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    try {
      const gen = streamChat({
        requestId,
        query,
        stream: true,
        thinkingMode: options.thinkingMode ?? true,
        enableLocalRag: options.enableLocalRag ?? true,
        enableFinanceData: options.enableFinanceData ?? true,
        enableWebSearch: options.enableWebSearch ?? false,
        enableVisualization: options.enableVisualization ?? false,
        signal: controller.signal,
      });

      for await (const { event, data } of gen) {
        if (controller.signal.aborted || activeRequestIdRef.current !== requestId) break;
        if (!matchesRequest(data, requestId)) continue;

        if (event === 'error') {
          const errorMessage = data?.error || '未知错误';
          const recovered = await fallbackToNonStreaming(query, options, requestId, errorMessage);
          if (recovered) break;

          updateAssistantMessage(requestId, (msg) => {
            if (hasUsefulAssistantContent(msg)) {
              return {
                ...msg,
                status: 'completed',
                warnings: [...(msg.warnings || []), `部分步骤失败：${errorMessage}`],
                rawEvents: [...msg.rawEvents, { event, data }],
              };
            }
            return {
              ...msg,
              status: 'error',
              answerMarkdown: `❌ 错误: ${errorMessage}`,
              rawEvents: [...msg.rawEvents, { event, data }],
            };
          });
          break;
        }

        updateAssistantMessage(requestId, (msg) => {
          const next = { ...msg, rawEvents: [...msg.rawEvents, { event, data }] };

          switch (event) {
            case 'status': {
              next.status = 'processing';
              next.messageId = data.message_id;
              next.requestId = requestId;
              if (data.content_blocks) {
                next.contentBlocks = data.content_blocks;
              }
              const normalizedWhitebox = normalizeWhiteboxPayload(data.whitebox);
              if (normalizedWhitebox?.layoutHints) {
                next.whitebox = {
                  ...next.whitebox,
                  runtime: normalizedWhitebox.runtime || next.whitebox.runtime,
                  artifacts: normalizedWhitebox.artifacts || next.whitebox.artifacts,
                  layoutHints: normalizedWhitebox.layoutHints,
                };
              }
              break;
            }

            case 'plan_ready': {
              const executionPlan = normalizeExecutionPlan(data.execution_plan || data);
              const seededTrace = normalizeExecutionTrace(
                (executionPlan?.steps || []).map((step, index) => ({
                  step_id: step.id,
                  sequence: index + 1,
                  stage: step.executor_type === 'synthesis' ? 'synthesis' : (step.executor_name === 'visualize-agent' ? 'visualization' : 'subagent'),
                  executor_name: step.executor_name,
                  executor_type: step.executor_type,
                  status: 'pending',
                  title: step.goal,
                  summary: null,
                  depends_on: step.depends_on,
                  parallel_group: step.parallel_group,
                  whitebox_trace: [],
                  raw_output: {
                    activities: [],
                    action_input: step.action_input || null,
                  },
                }))
              );
              next.whitebox = {
                ...next.whitebox,
                runtime: {
                  ...(next.whitebox.runtime || {}),
                  executionPlan,
                },
                executionPlan,
                executionTrace: seededTrace,
              };
              break;
            }

            case 'step_started': {
              const traceEntry = normalizeExecutionTrace([{
                step_id: data.step_id,
                executor_name: data.executor_name,
                executor_type: data.executor_type,
                parallel_group: data.parallel_group,
                status: 'running',
                title: data.goal,
                summary: null,
                whitebox_trace: [],
                raw_output: {
                  activities: [],
                  action_input: data.action_input || null,
                },
              }])[0];
              next.whitebox = {
                ...next.whitebox,
                executionTrace: upsertTraceStep(next.whitebox.executionTrace, traceEntry),
              };
              break;
            }

            case 'step_progress': {
              next.whitebox = {
                ...next.whitebox,
                executionTrace: appendStepActivity(
                  next.whitebox.executionTrace,
                  data.step_id,
                  data.activity
                ),
              };
              break;
            }

            case 'step_completed': {
              const completedTrace = normalizeExecutionTrace([{
                step_id: data.step_id,
                executor_name: data.executor_name,
                executor_type: data.executor_type,
                status: data.status || 'success',
                summary: data.summary,
                title: data.summary || data.executor_name,
                whitebox_trace: data.whitebox_trace || [],
                raw_output: data.raw_output || {
                  summary: data.summary,
                  objective_data: data.objective_data || null,
                  evidence_cards: data.evidence_cards || [],
                  visualization: data.visualization || null,
                },
              }])[0];
              const updatedTrace = upsertTraceStep(next.whitebox.executionTrace, completedTrace);

              let newEvidence = [...next.whitebox.evidenceCards];
              if (data.evidence_cards && Array.isArray(data.evidence_cards)) {
                newEvidence = mergeEvidenceCards(
                  newEvidence,
                  normalizeEvidenceCards(data.evidence_cards)
                );
              }

              let newReasoning = [...next.whitebox.reasoning];
              if (data.whitebox_trace && Array.isArray(data.whitebox_trace)) {
                newReasoning = [
                  ...newReasoning,
                  ...normalizeReasoning(
                    data.whitebox_trace.map((trace, i) => ({
                      id: `${data.step_id}_trace_${i}`,
                      stage: data.executor_name,
                      kind: 'whitebox_trace',
                      content: trace,
                    }))
                  ),
                ];
              }

              let viz = next.whitebox.visualization;
              if (data.visualization) {
                viz = normalizeVisualization(data.visualization);
              }

              let runtimeArtifacts = [...(next.whitebox.artifacts || [])];
              if (data.artifacts && Array.isArray(data.artifacts)) {
                runtimeArtifacts = [...runtimeArtifacts, ...normalizeArtifacts(data.artifacts)];
              }

              next.whitebox = {
                ...next.whitebox,
                runtime: {
                  ...(next.whitebox.runtime || {}),
                  artifacts: runtimeArtifacts,
                },
                artifacts: runtimeArtifacts,
                executionTrace: updatedTrace,
                evidenceCards: newEvidence,
                reasoning: newReasoning,
                visualization: viz,
              };
              break;
            }

            case 'reasoning': {
              next.whitebox = {
                ...next.whitebox,
                reasoning: [
                  ...next.whitebox.reasoning,
                  ...normalizeReasoning([data]),
                ],
              };
              break;
            }

            case 'completed': {
              next.status = 'completed';
              next.answerMarkdown = data.answer_markdown || '';
              next.contentBlocks = data.content_blocks || [];

              if (data.whitebox) {
                const normalizedWhitebox = normalizeWhiteboxPayload(data.whitebox);
                next.whitebox = {
                  runtime: normalizedWhitebox?.runtime || next.whitebox.runtime,
                  artifacts: normalizedWhitebox?.artifacts || next.whitebox.artifacts,
                  executionPlan: normalizedWhitebox?.executionPlan || next.whitebox.executionPlan,
                  executionTrace: normalizedWhitebox?.executionTrace || next.whitebox.executionTrace,
                  reasoning: normalizedWhitebox?.reasoning || next.whitebox.reasoning,
                  evidenceCards: normalizedWhitebox?.evidenceCards || next.whitebox.evidenceCards,
                  visualization: normalizedWhitebox?.visualization || next.whitebox.visualization,
                  layoutHints: normalizedWhitebox?.layoutHints || next.whitebox.layoutHints,
                  toolCalls: normalizedWhitebox?.toolCalls || next.whitebox.toolCalls,
                };
              }
              break;
            }
            default:
              break;
          }

          return next;
        });
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        const recovered = await fallbackToNonStreaming(query, options, requestId, err.message);
        if (!recovered) {
          updateAssistantMessage(requestId, (msg) => {
            if (hasUsefulAssistantContent(msg)) {
              return {
                ...msg,
                status: 'completed',
                warnings: [...(msg.warnings || []), `连接中断：${err.message}`],
              };
            }
            return {
              ...msg,
              status: 'error',
              answerMarkdown: `❌ 连接错误: ${err.message}`,
            };
          });
        }
      }
    } finally {
      if (activeRequestIdRef.current === requestId) {
        setIsStreaming(false);
      }
    }
  }, [fallbackToNonStreaming, hasUsefulAssistantContent, isStreaming, updateAssistantMessage]);

  const stopStream = useCallback(() => {
    activeRequestIdRef.current = null;
    abortRef.current?.abort();
    setIsStreaming(false);
  }, []);

  const clearMessages = useCallback(() => {
    activeRequestIdRef.current = null;
    abortRef.current?.abort();
    setMessages([]);
    setIsStreaming(false);
  }, []);

  return {
    messages,
    isStreaming,
    sendMessage,
    stopStream,
    clearMessages,
  };
}
