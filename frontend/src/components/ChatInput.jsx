/**
 * ChatInput — message input bar with feature toggles
 */
import { useState, useRef, useEffect } from 'react';
import { IconSend, IconStop, IconDatabase, IconGlobe, IconTrending, IconBrain } from './Icons';
import './ChatInput.css';

const TOGGLES = [
  { key: 'enableLocalRag', label: '知识库', icon: IconDatabase, color: 'var(--color-rag)' },
  { key: 'enableFinanceData', label: '行情数据', icon: IconTrending, color: 'var(--color-finance)' },
  { key: 'enableWebSearch', label: '联网搜索', icon: IconGlobe, color: 'var(--color-web)' },
  { key: 'enableVisualization', label: '可视化', icon: IconBrain, color: 'var(--color-accent)' },
];

const SUGGESTIONS = [
  '阿里巴巴最近股价走势如何？',
  'TSLA 近7天涨跌情况如何？',
  '什么是市盈率？',
  '苹果公司近期有哪些重要新闻？',
];

export default function ChatInput({ onSend, isStreaming, onStop, isEmpty }) {
  const [query, setQuery] = useState('');
  const [options, setOptions] = useState({
    enableLocalRag: true,
    enableFinanceData: true,
    enableWebSearch: false,
    enableVisualization: false,
    thinkingMode: true,
  });
  const textareaRef = useRef(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 160) + 'px';
    }
  }, [query]);

  const handleSubmit = () => {
    if (!query.trim() || isStreaming) return;
    onSend(query.trim(), options);
    setQuery('');
  };

  const handleKeyDown = (e) => {
    if (e.key !== 'Enter') return;
    if (e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    handleSubmit();
  };

  const toggleOption = (key) => {
    setOptions((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="chat-input-container">
      {isEmpty && (
        <div className="chat-welcome animate-fade-in">
          <h1 className="welcome-title" style={{ fontFamily: 'var(--font-serif)', fontSize: '4.5rem' }}>
            <span className="typewriter-wrapper infinite">Finance QA</span>
          </h1>
        </div>
      )}

      <div className="input-bar">
        <div className="input-row">
          <textarea
            ref={textareaRef}
            className="chat-textarea"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="输入金融问题..."
            rows={1}
            disabled={isStreaming}
          />
          <div className="input-actions">
            {isStreaming ? (
              <button className="send-btn stop-btn" onClick={onStop} title="停止">
                <IconStop size={16} />
              </button>
            ) : (
              <button
                className="send-btn"
                onClick={handleSubmit}
                disabled={!query.trim()}
                title="发送"
              >
                <IconSend size={16} />
              </button>
            )}
          </div>
        </div>

        <div className="input-toggles">
          {TOGGLES.map((toggle) => {
            const ToggleIcon = toggle.icon;
            return (
              <button
                key={toggle.key}
                className={`toggle-btn ${options[toggle.key] ? 'active' : ''}`}
                style={options[toggle.key] ? { '--toggle-color': toggle.color } : {}}
                onClick={() => toggleOption(toggle.key)}
                title={toggle.label}
              >
                <ToggleIcon size={13} />
                <span>{toggle.label}</span>
              </button>
            );
          })}
          <div className="toggle-separator" />
          <button
            className={`toggle-btn thinking-toggle ${options.thinkingMode ? 'active' : ''}`}
            style={options.thinkingMode ? { '--toggle-color': 'var(--color-accent)' } : {}}
            onClick={() => toggleOption('thinkingMode')}
            title="白盒思考模式"
          >
            <IconBrain size={13} />
            <span>白盒</span>
          </button>
        </div>
      </div>

      {isEmpty && (
        <div className="suggestions-grid animate-fade-in" style={{ marginTop: 'var(--space-4)' }}>
          {SUGGESTIONS.map((s, i) => (
            <button
              key={i}
              className="suggestion-chip"
              onClick={() => { setQuery(s); textareaRef.current?.focus(); }}
            >
              {s}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
