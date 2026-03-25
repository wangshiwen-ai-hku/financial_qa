/**
 * WhiteboxPanel — step-by-step in-panel thinking and evidence explorer
 */
import { useMemo, useState } from 'react';
import {
  IconChevronDown,
  IconChevronRight,
  IconCheck,
  IconSpinner,
  IconX,
  IconMap,
  IconCode,
  IconLink,
  IconFile,
  IconTrending,
  IconDatabase,
  IconGlobe,
} from './Icons';
import './WhiteboxPanel.css';

function StatusIcon({ status }) {
  if (status === 'running') return <IconSpinner size={12} />;
  if (status === 'success') return <IconCheck size={12} />;
  if (status === 'failed') return <IconX size={12} />;
  return <span className="status-dot pending" />;
}

function executorLabel(name) {
  const map = {
    'rag-search-subagent': '本地知识检索',
    'finance-data-subagent': '金融数据校验',
    'web-search-subagent': '网络搜索',
    'visualize-agent': '结果可视化',
    orchestrator: '综合分析',
  };
  return map[name] || name;
}

function executorColor(name = '') {
  if (name.includes('rag')) return 'var(--color-rag)';
  if (name.includes('finance')) return 'var(--color-finance)';
  if (name.includes('web') || name.includes('search')) return 'var(--color-web)';
  return 'var(--color-accent)';
}

function humanizeGoal(step) {
  const name = step.executorName || step.executor_name || '';
  if (name === 'rag-search-subagent') return '从本地资料中查找可直接支撑结论的依据。';
  if (name === 'finance-data-subagent') return '先核对客观行情和关键价格区间，作为事实基础。';
  if (name === 'web-search-subagent') return '补充近期公开网页与新闻，确认是否存在驱动股价变化的外部事件。';
  if (name === 'visualize-agent') return '把已经确认的数据整理成更容易阅读的可视化结果。';
  if (name === 'orchestrator') return '综合所有已验证证据，组织成最终分析结论。';
  return step.goal || step.title || '执行该步骤。';
}

function isJsonLike(text = '') {
  const trimmed = String(text).trim();
  return (trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'));
}

function summarizeText(text = '', fallback = '') {
  const raw = String(text || '').trim();
  if (!raw) return fallback;
  if (isJsonLike(raw)) return fallback;

  const cleaned = raw
    .replace(/\s+/g, ' ')
    .replace(/^问题：.*?行情数据：/, '')
    .replace(/^问题：.*?本地知识：/, '')
    .replace(/^问题：.*?联网证据：/, '')
    .trim();

  if (!cleaned) return fallback;
  if (cleaned.length <= 140) return cleaned;
  return `${cleaned.slice(0, 140)}...`;
}

function parsePlanReasoning(reasoning) {
  if (!reasoning || typeof reasoning !== 'string') return [];
  // Split by pipe, but handle potential pipes inside quotes if any (though unlikely here)
  const parts = reasoning.split('|').map(s => s.trim()).filter(Boolean);
  return parts.map(part => {
    const eqIdx = part.indexOf('=');
    if (eqIdx !== -1) {
      const key = part.slice(0, eqIdx).trim();
      const value = part.slice(eqIdx + 1).trim();
      return { key: key.charAt(0).toUpperCase() + key.slice(1), value };
    }
    return { key: null, value: part };
  });
}

function evidenceConfig(type) {
  if (type === 'finance_data') {
    return { icon: IconTrending, color: 'var(--color-finance)', label: '金融数据' };
  }
  if (type === 'local_rag') {
    return { icon: IconDatabase, color: 'var(--color-rag)', label: '知识库' };
  }
  if (type === 'web_search') {
    return { icon: IconGlobe, color: 'var(--color-web)', label: '网页证据' };
  }
  return { icon: IconFile, color: 'var(--color-accent)', label: '证据' };
}

function activityKindLabel(kind) {
  if (kind === 'dispatch') return '执行查询';
  if (kind === 'task_list') return '任务清单';
  if (kind === 'todo') return '任务进展';
  if (kind === 'progress') return '阶段更新';
  return '执行活动';
}

function taskStatusLabel(status) {
  if (status === 'completed') return '已完成';
  if (status === 'in_progress' || status === 'running') return '进行中';
  if (status === 'pending') return '待处理';
  return status || '已记录';
}

function buildThoughtSteps(executionPlan, executionTrace, reasoning) {
  const traceMap = new Map((executionTrace || []).map((item) => [item.stepId, item]));
  const reasoningMap = new Map();

  (reasoning || []).forEach((item) => {
    if (!item?.stage || !item?.content || isJsonLike(item.content)) return;
    const key = item.stage;
    if (!reasoningMap.has(key)) reasoningMap.set(key, []);
    reasoningMap.get(key).push(item.content);
  });

  return (executionPlan?.steps || []).map((step, index) => {
    const trace = traceMap.get(step.id);
    const name = step.executor_name;
    const rawStatus = trace?.status || 'pending';
    const fallbackDetail = humanizeGoal({ executor_name: name, goal: step.goal, title: step.goal });
    const detailFromTrace = summarizeText(trace?.summary, fallbackDetail);
    const detailFromReasoning = summarizeText((reasoningMap.get(name) || [])[0], detailFromTrace);
    const reasoningLines = (reasoningMap.get(name) || [])
      .filter((line) => !isJsonLike(line))
      .map((line) => summarizeText(line, line))
      .filter(Boolean)
      .slice(0, 4);
    const traceLines = (trace?.whiteboxTrace || [])
      .filter((line) => !isJsonLike(line))
      .map((line) => summarizeText(line, line))
      .filter(Boolean)
      .slice(0, 6);
    const stepLines = [...new Set([...reasoningLines, ...traceLines])];
    const rawOutput = trace?.rawOutput || {};
    const evidenceCards = rawOutput?.evidence_cards || [];
    const activities = rawOutput?.activities || [];

    return {
      id: step.id,
      sequence: index + 1,
      executorName: name,
      title: executorLabel(name),
      detail: detailFromReasoning,
      status: rawStatus,
      stepLines,
      dependsOn: step.depends_on || [],
      parallelGroup: step.parallel_group || null,
      activities,
      evidenceCards,
      objectiveData: rawOutput?.objective_data || null,
      visualization: rawOutput?.visualization || null,
      rawContent: rawOutput?.raw_content || '',
    };
  });
}

export default function WhiteboxPanel({ whitebox, isProcessing }) {
  const [expanded, setExpanded] = useState(true);
  const [showPlan, setShowPlan] = useState(true);

  const { executionPlan, executionTrace, reasoning } = whitebox;
  const thoughtSteps = useMemo(
    () => buildThoughtSteps(executionPlan, executionTrace, reasoning),
    [executionPlan, executionTrace, reasoning]
  );

  const hasContent = executionPlan || thoughtSteps.length > 0;
  if (!hasContent) return null;

  return (
    <div className="whitebox-panel animate-fade-in">
      <button className="whitebox-toggle" onClick={() => setExpanded(!expanded)}>
        <span className="whitebox-toggle-icon">
          {expanded ? <IconChevronDown size={14} /> : <IconChevronRight size={14} />}
        </span>
        <span className="whitebox-toggle-label">思考过程</span>
        {isProcessing ? (
          <span className="whitebox-processing-badge">
            <IconSpinner size={11} />
            分析中
          </span>
        ) : (
          <span className="whitebox-done-badge">
            {thoughtSteps.filter((step) => step.status === 'success').length}/{thoughtSteps.length} 步完成
          </span>
        )}
      </button>

      {expanded && (
        <div className="whitebox-body">
          {executionPlan && (
            <div className="wb-section">
              <button className="wb-section-header" onClick={() => setShowPlan(!showPlan)}>
                <IconMap size={13} />
                <span>执行计划</span>
                {executionPlan.intent && <span className="wb-intent-tag">{executionPlan.intent}</span>}
                <span className="wb-section-chevron">
                  {showPlan ? <IconChevronDown size={12} /> : <IconChevronRight size={12} />}
                </span>
              </button>
              {showPlan && (
                <div className="wb-section-body">
                  {executionPlan.reasoning && (
                    <div className="plan-reasoning-grid">
                      {parsePlanReasoning(executionPlan.reasoning).map((item, idx) => (
                        <div key={idx} className={`plan-reasoning-card ${item.key ? 'has-key' : 'full-width'}`}>
                          {item.key && <div className="plan-reasoning-label">{item.key}</div>}
                          <div className="plan-reasoning-content">{item.value}</div>
                        </div>
                      ))}
                    </div>
                  )}
                  {executionPlan.steps?.length > 0 && (
                    <div className="plan-steps-modern">
                      {executionPlan.steps.map((step, i) => (
                        <div key={step.id || i} className="plan-step-item">
                          <div className="plan-step-main">
                            <div className="plan-step-header">
                              <span className="plan-step-tag" style={{ borderLeftColor: executorColor(step.executor_name) }}>
                                {executorLabel(step.executor_name)}
                              </span>
                            </div>
                            <div className="plan-step-desc">{humanizeGoal(step)}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="wb-section">
            <div className="wb-section-header static">
              <IconCode size={13} />
              <span>执行展开</span>
            </div>
            <div className="wb-section-body trace-timeline">
              {thoughtSteps.map((step, index) => (
                <ThoughtNode key={step.id} step={step} isLast={index === thoughtSteps.length - 1} />
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ThoughtNode({ step, isLast }) {
  const [open, setOpen] = useState(false);
  const color = executorColor(step.executorName);
  const statusLabel =
    step.status === 'running'
      ? '执行中'
      : step.status === 'success'
        ? '完成'
        : step.status === 'failed'
          ? '失败'
          : step.status === 'skipped'
            ? '已跳过'
            : '待执行';

  const hasEvidence = step.evidenceCards.length > 0;
  const hasVisualization = Boolean(step.visualization?.html_content);
  const hasActivities = step.activities.length > 0;

  return (
    <div className="trace-node">
      <div className="trace-line-col">
        <div
          className="trace-dot"
          style={{
            borderColor: color,
            background: step.status === 'success' ? color : 'var(--color-bg-primary)',
          }}
        >
          <StatusIcon status={step.status} />
        </div>
        {!isLast && <div className="trace-connector" />}
      </div>

      <div className="trace-detail">
        <button className="trace-header" onClick={() => setOpen(!open)}>
          <span className="trace-executor" style={{ color }}>
            {step.sequence}. {step.title}
          </span>
          <span className={`trace-status ${step.status}`}>
            {statusLabel}
          </span>
        </button>

        <p className="trace-summary">{step.detail}</p>

        {open && (
          <div className="trace-expanded">
            {step.stepLines.length > 0 && (
              <div className="trace-steps">
                {step.stepLines.map((line, index) => (
                  <div key={index} className="trace-step-line">
                    <span className="trace-step-bullet">›</span>
                    <span>{line}</span>
                  </div>
                ))}
              </div>
            )}

            {hasActivities && (
              <div className="trace-activity-board">
                <div className="trace-evidence-header">
                  <span>执行活动</span>
                  <span className="trace-evidence-count">{step.activities.length}</span>
                </div>
                <div className="trace-activity-list">
                  {step.activities.map((activity, index) => (
                    <div key={`${activity.kind}_${index}`} className={`trace-activity-item ${activity.kind}`}>
                      <div className="trace-activity-top">
                        <span className="trace-activity-kind">{activityKindLabel(activity.kind)}</span>
                        <span className={`trace-activity-status ${activity.status || 'noted'}`}>
                          {taskStatusLabel(activity.status || 'noted')}
                        </span>
                      </div>
                      <div className="trace-activity-label">{activity.label}</div>
                      {Array.isArray(activity.todos) && activity.todos.length > 0 && (
                        <div className="trace-todo-list">
                          {activity.todos.map((todo, todoIndex) => (
                            <div key={`${todo.content}_${todoIndex}`} className={`trace-todo-item ${todo.status || 'pending'}`}>
                              <span className="trace-todo-dot" />
                              <span className="trace-todo-content">{todo.content}</span>
                              <span className={`trace-todo-status ${todo.status || 'pending'}`}>
                                {taskStatusLabel(todo.status)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                      {activity.detail && <pre className="trace-activity-detail">{activity.detail}</pre>}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {hasEvidence && (
              <div className="trace-evidence-board">
                <div className="trace-evidence-header">
                  <span>证据与来源</span>
                  <span className="trace-evidence-count">{step.evidenceCards.length}</span>
                </div>
                <div className="trace-evidence-list">
                  {step.evidenceCards.map((card) => (
                    <TraceEvidenceCard key={card.id} card={card} />
                  ))}
                </div>
              </div>
            )}

            {hasVisualization && (
              <div className="trace-viz-note">
                已生成可视化结果
                {step.visualization?.title ? `：${step.visualization.title}` : ''}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function TraceEvidenceCard({ card }) {
  const [expanded, setExpanded] = useState(false);
  const config = evidenceConfig(card.evidence_type);
  const Icon = config.icon;
  const snippet = card.snippet || '';
  const longText = snippet.length > 220;
  const displaySnippet = expanded ? snippet : snippet.slice(0, 220);

  return (
    <div className="trace-evidence-card" style={{ '--evidence-color': config.color }}>
      <div className="trace-evidence-title-row">
        {card.reference_index && <span className="trace-evidence-ref">[{card.reference_index}]</span>}
        <span className="trace-evidence-type">
          <Icon size={12} />
          <span>{config.label}</span>
        </span>
        <span className="trace-evidence-title">{card.title}</span>
      </div>

      {(card.summary || card.relevance) && (
        <p className="trace-evidence-summary">
          {card.summary || card.relevance}
        </p>
      )}

      {snippet && (
        <div className="trace-evidence-snippet">
          <pre>{displaySnippet}{longText && !expanded ? '...' : ''}</pre>
          {longText && (
            <button className="trace-inline-btn" onClick={() => setExpanded(!expanded)}>
              {expanded ? '收起证据' : '展开证据'}
            </button>
          )}
        </div>
      )}

      <div className="trace-evidence-footer">
        {card.locator?.url && (
          <a className="trace-evidence-link" href={card.locator.url} target="_blank" rel="noopener noreferrer">
            <IconLink size={11} />
            <span>{card.metadata?.domain || card.source_label || '打开来源'}</span>
          </a>
        )}
        {card.locator?.file_name && (
          <span className="trace-evidence-file">
            <IconFile size={11} />
            <span>{card.locator.file_name}</span>
            {card.locator.page_number && <span>P{card.locator.page_number}</span>}
          </span>
        )}
        {card.published_at && <span className="trace-evidence-date">{card.published_at}</span>}
      </div>
    </div>
  );
}
