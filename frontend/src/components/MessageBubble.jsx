/**
 * MessageBubble — renders a single user or assistant message
 */
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { IconSpinner } from './Icons';
import WhiteboxPanel from './WhiteboxPanel';
import EvidenceTabs from './EvidenceTabs';
import './MessageBubble.css';

function linkifyCitations(markdown = '') {
  return String(markdown)
    .replace(/\[ref:([A-Za-z0-9._:-]+)\]/g, '[ref:$1](#artifact-ref-$1)')
    .replace(/(?<!\])\[(\d+)\](?!\()/g, '[\\[$1\\]](#evidence-ref-$1)');
}

function CitationLink({ href, children, targetMessageId, ...props }) {
  if (href?.startsWith('#artifact-ref-')) {
    return (
      <a
        {...props}
        href={href}
        onClick={(event) => {
          event.preventDefault();
          const artifactId = href.replace('#artifact-ref-', '');
          window.dispatchEvent(new CustomEvent('open-evidence-ref', { detail: { artifactId, targetMessageId } }));
          requestAnimationFrame(() => {
            const scopedSelector = targetMessageId
              ? `[data-message-id="${targetMessageId}"][data-artifact-id="${artifactId}"]`
              : `[data-artifact-id="${artifactId}"]`;
            const target = document.querySelector(scopedSelector);
            target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
          });
        }}
      >
        {children}
      </a>
    );
  }
  if (href?.startsWith('#evidence-ref-')) {
    return (
      <a
        {...props}
        href={href}
        onClick={(event) => {
          event.preventDefault();
          const referenceIndex = Number(href.replace('#evidence-ref-', ''));
          window.dispatchEvent(new CustomEvent('open-evidence-ref', { detail: { referenceIndex, targetMessageId } }));
          requestAnimationFrame(() => {
            const scopedSelector = targetMessageId
              ? `[data-message-id="${targetMessageId}"][data-reference-index="${referenceIndex}"]`
              : `#evidence-ref-${referenceIndex}`;
            const target = document.querySelector(scopedSelector);
            target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
          });
        }}
      >
        {children}
      </a>
    );
  }
  return <a {...props} href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
}

export default function MessageBubble({ message }) {
  const { role, content, status, answerMarkdown, whitebox, contentBlocks, warnings } = message;

  if (role === 'user') {
    return (
      <div className="msg-row msg-user animate-fade-in">
        <div className="msg-bubble user-bubble">
          <p>{content}</p>
        </div>
      </div>
    );
  }

  // ── Assistant message ──
  const isProcessing = status === 'processing';
  const hasWhitebox = whitebox && (
    whitebox.executionPlan ||
    whitebox.executionTrace.length > 0 ||
    whitebox.reasoning.length > 0 ||
    (whitebox.toolCalls && whitebox.toolCalls.length > 0)
  );
  const hasEvidence = whitebox?.evidenceCards?.length > 0;
  const hasVisualization = whitebox?.visualization;
  const hasAnswer = answerMarkdown && answerMarkdown.trim().length > 0;
  const renderedAnswerMarkdown = linkifyCitations(answerMarkdown);

  // Extract status indicator text
  const statusBlock = contentBlocks?.find((b) => b.type === 'status_indicator');

  return (
    <div className="msg-row msg-assistant animate-slide-up">
      <div className="msg-content-wrapper">
        {/* Processing indicator */}
        {isProcessing && (
          <div className="processing-bar">
            <IconSpinner size={14} />
            <span>{statusBlock?.content || '正在分析中...'}</span>
            <div className="processing-dots">
              <span className="dot" style={{ animationDelay: '0ms' }} />
              <span className="dot" style={{ animationDelay: '160ms' }} />
              <span className="dot" style={{ animationDelay: '320ms' }} />
            </div>
          </div>
        )}

        {/* Whitebox Panel — thinking/trace/plan */}
        {hasWhitebox && (
          <WhiteboxPanel whitebox={whitebox} isProcessing={isProcessing} />
        )}

        {/* Evidence Cards */}
        {hasEvidence && (
          <EvidenceTabs evidenceCards={whitebox.evidenceCards} messageId={message.id} />
        )}

        {/* Visualization */}
        {hasVisualization && (
          <div className="viz-container animate-fade-in">
            <div className="viz-header">
              <span className="viz-badge">📊 可视化</span>
              {whitebox.visualization.title && (
                <span className="viz-title">{whitebox.visualization.title}</span>
              )}
            </div>
            <div
              className="viz-body"
              dangerouslySetInnerHTML={{ __html: whitebox.visualization.html_content }}
            />
          </div>
        )}

        {/* Final Answer */}
        {hasAnswer && (
          <div className="answer-panel animate-fade-in">
            <div className="answer-header">
              <span className="answer-badge">💡 综合分析</span>
            </div>
            <div className="answer-body markdown-content">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: (props) => <CitationLink {...props} targetMessageId={message.id} />,
                }}
              >
                {renderedAnswerMarkdown}
              </ReactMarkdown>
            </div>
          </div>
        )}

        {warnings?.length > 0 && (
          <div className="processing-bar" style={{ marginTop: '12px', background: 'rgba(245, 158, 11, 0.12)', borderColor: 'rgba(245, 158, 11, 0.35)' }}>
            <span>⚠️ {warnings[warnings.length - 1]}</span>
          </div>
        )}

        {/* Error state */}
        {status === 'error' && !hasAnswer && (
          <div className="error-panel animate-fade-in">
            <span>⚠️ 出现了错误，请稍后重试</span>
          </div>
        )}
      </div>
    </div>
  );
}
