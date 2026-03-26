/**
 * useFinanceChatStream — manages SSE lifecycle and whitebox state
 */
import { useState, useRef, useCallback } from 'react';
import { chatOnce, streamChat } from '../api/financeChat';
import {
  normalizeArtifacts,
  normalizeChunks,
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

const DEBUG_WHITEBOX = import.meta.env.DEV;

function debugWhitebox(label, payload) {
  if (!DEBUG_WHITEBOX) return;
  if (typeof window !== 'undefined') {
    window.__WHITEBOX_DEBUG__ = window.__WHITEBOX_DEBUG__ || {};
    window.__WHITEBOX_DEBUG__[label] = payload;
  }
  console.log(`[whitebox] ${label}`, payload);
}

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
    messageMemory: null,
  };
}

function buildConversationHistory(messages) {
  return messages.flatMap((message) => {
    if (message.role === 'user') {
      return [{
        message_id: message.id,
        role: 'user',
        content: message.content || '',
        summary: message.content || '',
      }];
    }
    if (message.role !== 'assistant') return [];
    if (message.messageMemory) {
      return [message.messageMemory];
    }
    const summary = (message.answerMarkdown || '').trim().split('\n')[0] || '';
    if (!summary) return [];
    return [{
      message_id: message.id,
      role: 'assistant',
      run_id: message.messageId || null,
      content: message.answerMarkdown || '',
      summary,
      referenced_artifact_ids: (message.whitebox?.evidenceCards || []).map((card) => card.id),
      evidence_references: (message.whitebox?.evidenceCards || []).slice(0, 8).map((card) => ({
        artifact_id: card.id,
        cite_key: card.cite_key || null,
        reference_index: card.reference_index,
        title: card.title,
        summary: card.summary || card.snippet,
        evidence_type: card.evidence_type,
      })),
    }];
  });
}

function matchesRequest(data, requestId) {
  if (!requestId) return false;
  return (data?.request_id || data?.requestId || null) === requestId;
}

function isTransientStreamError(message = '') {
  const normalized = String(message || '').toLowerCase();
  return (
    normalized.includes('server disconnected without sending a response') ||
    normalized.includes('remoteprotocolerror') ||
    normalized.includes('connection reset') ||
    normalized.includes('timed out') ||
    normalized.includes('timeout')
  );
}

function upsertTraceStep(trace, incoming) {
  const existingIndex = trace.findIndex((item) => item.stepId === incoming.stepId);
  if (existingIndex === -1) return [...trace, incoming];
  const next = [...trace];
  next[existingIndex] = { ...next[existingIndex], ...incoming };
  return next;
}

function appendChunkToTrace(trace, stepId, chunk) {
  const normalizedChunk = normalizeChunks([chunk])[0];
  if (!normalizedChunk) return trace;
  return trace.map((item) => {
    if (item.stepId !== stepId) return item;
    const existingChunks = item.rawOutput?.chunks || [];
    if (existingChunks.some((entry) => entry.id === normalizedChunk.id)) return item;
    return {
      ...item,
      rawOutput: {
        ...(item.rawOutput || {}),
        chunks: [...existingChunks, normalizedChunk],
      },
    };
  });
}

function applyStepProgressSummary(trace, stepId, summary) {
  if (!summary) return trace;
  return trace.map((item) => {
    if (item.stepId !== stepId) return item;
    return {
      ...item,
      rawOutput: {
        ...(item.rawOutput || {}),
        liveThinking: summary,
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

function appendRawRuntimeEvent(existingEvents, chunk) {
  const normalizedChunk = normalizeChunks([chunk])[0];
  if (!normalizedChunk) return existingEvents || [];
  const next = [...(existingEvents || [])];
  if (next.some((item) => item.id === normalizedChunk.id)) return next;
  next.push(normalizedChunk);
  return next;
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
        conversationHistory: buildConversationHistory(messages),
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
        messageMemory: fallback.message_memory || msg.messageMemory || null,
        whitebox: normalizeWhiteboxPayload(fallback.whitebox) || msg.whitebox,
        rawEvents: [...msg.rawEvents, { event: 'fallback_completed', data: fallback }],
        warnings: errorMessage ? [...(msg.warnings || []), `流式中断，已自动切换为稳定模式：${errorMessage}`] : msg.warnings,
      }));
      return true;
    } catch {
      return false;
    }
  }, [messages, updateAssistantMessage]);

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
      const conversationHistory = buildConversationHistory(messages);
      const gen = streamChat({
        requestId,
        query,
        conversationHistory,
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
        debugWhitebox(`event:${event}`, data);

        if (event === 'error') {
          const errorMessage = data?.error || '未知错误';
          const recovered = await fallbackToNonStreaming(query, options, requestId, errorMessage);
          if (recovered) break;

          updateAssistantMessage(requestId, (msg) => {
            const transient = isTransientStreamError(errorMessage);
            if (hasUsefulAssistantContent(msg)) {
              return {
                ...msg,
                status: transient ? 'processing' : 'completed',
                warnings: [...(msg.warnings || []), transient ? `流式连接波动，已保留当前内容：${errorMessage}` : `部分步骤失败：${errorMessage}`],
                rawEvents: [...msg.rawEvents, { event, data }],
              };
            }
            return {
              ...msg,
              status: transient ? 'processing' : 'error',
              answerMarkdown: transient ? (msg.answerMarkdown || '') : `❌ 错误: ${errorMessage}`,
              warnings: transient ? [...(msg.warnings || []), `流式连接波动：${errorMessage}`] : msg.warnings,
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
                    chunks: [],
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
              debugWhitebox('step_progress.summary', {
                step_id: data.step_id,
                executor_name: data.executor_name,
                summary: data.summary,
                activity: data.activity,
              });
              let updatedTrace = next.whitebox.executionTrace;
              if (data.summary) {
                updatedTrace = applyStepProgressSummary(updatedTrace, data.step_id, data.summary);
              }
              if (data.chunk) {
                updatedTrace = appendChunkToTrace(updatedTrace, data.step_id, data.chunk);
              }

              next.whitebox = {
                ...next.whitebox,
                runtime: {
                  ...(next.whitebox.runtime || {}),
                  rawRuntimeEvents: data.chunk
                    ? appendRawRuntimeEvent(next.whitebox.runtime?.rawRuntimeEvents, data.chunk)
                    : next.whitebox.runtime?.rawRuntimeEvents || [],
                },
                executionTrace: updatedTrace,
              };
              break;
            }

            case 'step_completed': {
              debugWhitebox('step_completed.summary', {
                step_id: data.step_id,
                executor_name: data.executor_name,
                raw_output: data.raw_output,
                evidence_cards: data.evidence_cards,
              });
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
                  chunks: [],
                },
              }])[0];
              if (completedTrace?.rawOutput?.liveThinking) {
                delete completedTrace.rawOutput.liveThinking;
              }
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
                  rawRuntimeEvents: [
                    ...(next.whitebox.runtime?.rawRuntimeEvents || []),
                  ],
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
              next.messageMemory = data.message_memory || next.messageMemory || null;
              debugWhitebox('completed.payload', {
                message_memory: data.message_memory,
                runtime_subagent_sessions: data.whitebox?.runtime?.subagent_sessions || data.whitebox?.runtime?.subagentSessions,
                execution_trace: data.whitebox?.execution_trace || data.whitebox?.executionTrace,
              });

              if (data.whitebox) {
                const normalizedWhitebox = normalizeWhiteboxPayload(data.whitebox);
                debugWhitebox('completed.normalized', {
                  runtime: normalizedWhitebox?.runtime,
                  executionTrace: normalizedWhitebox?.executionTrace,
                });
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
            const transient = isTransientStreamError(err.message);
            if (hasUsefulAssistantContent(msg)) {
              return {
                ...msg,
                status: transient ? 'processing' : 'completed',
                warnings: [...(msg.warnings || []), transient ? `连接波动，已保留当前内容：${err.message}` : `连接中断：${err.message}`],
              };
            }
            return {
              ...msg,
              status: transient ? 'processing' : 'error',
              answerMarkdown: transient ? (msg.answerMarkdown || '') : `❌ 连接错误: ${err.message}`,
              warnings: transient ? [...(msg.warnings || []), `连接波动：${err.message}`] : msg.warnings,
            };
          });
        }
      }
    } finally {
      if (activeRequestIdRef.current === requestId) {
        setIsStreaming(false);
      }
    }
  }, [fallbackToNonStreaming, hasUsefulAssistantContent, isStreaming, messages, updateAssistantMessage]);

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
