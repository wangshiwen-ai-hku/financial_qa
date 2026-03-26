/**
 * EvidenceTabs — tabbed evidence cards (finance_data / local_rag / web_search)
 */
import { useEffect, useState } from 'react';
import { IconTrending, IconDatabase, IconGlobe, IconLink, IconFile } from './Icons';
import './EvidenceTabs.css';

const TABS = [
  { key: 'finance_data', label: '金融数据', icon: IconTrending, color: 'var(--color-finance)' },
  { key: 'local_rag', label: '知识库', icon: IconDatabase, color: 'var(--color-rag)' },
  { key: 'web_search', label: '网络搜索', icon: IconGlobe, color: 'var(--color-web)' },
];

function formatMetric(value, suffix = '') {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'number') {
    return `${value}${suffix}`;
  }
  return `${value}${suffix}`;
}

function extractFinanceRows(card) {
  const metadata = card.metadata || {};
  const rows = [];

  if (metadata.symbol) rows.push({ label: '代码', value: metadata.symbol });
  if (metadata.period) rows.push({ label: '区间', value: metadata.period });
  if (metadata.cumulative_change_percent) rows.push({ label: '累计涨跌', value: metadata.cumulative_change_percent });
  if (metadata.price_range) rows.push({ label: '价格区间', value: metadata.price_range });
  if (metadata.current_price ?? metadata.price) rows.push({ label: '现价', value: formatMetric(metadata.current_price ?? metadata.price, metadata.currency ? ` ${metadata.currency}` : '') });
  if (metadata.daily_change_percent !== undefined) rows.push({ label: '日涨跌', value: formatMetric(metadata.daily_change_percent, '%') });
  if (metadata.percent_change !== undefined) rows.push({ label: '涨跌幅', value: formatMetric(metadata.percent_change, '%') });
  if (metadata['7d_change_percent'] !== undefined) rows.push({ label: '7天', value: formatMetric(metadata['7d_change_percent'], '%') });
  if (metadata['30d_change_percent'] !== undefined) rows.push({ label: '30天', value: formatMetric(metadata['30d_change_percent'], '%') });
  if (Array.isArray(metadata['30d_range']) && metadata['30d_range'].length === 2) {
    rows.push({ label: '30天区间', value: `${metadata['30d_range'][0]} - ${metadata['30d_range'][1]}` });
  }
  if (metadata.start_date && metadata.end_date) {
    rows.push({ label: '区间', value: `${metadata.start_date} → ${metadata.end_date}` });
  }

  if (rows.length > 0) return rows;

  const snippet = String(card.snippet || '');
  const closeMatches = [...snippet.matchAll(/收(?:盘)?\s*([0-9.]+)\s*(HKD|USD|美元|港元)?/g)];
  if (closeMatches.length > 0) {
    const latest = closeMatches[closeMatches.length - 1];
    rows.push({ label: '收盘价', value: `${latest[1]}${latest[2] ? ` ${latest[2]}` : ''}` });
  }
  const percentMatches = [...snippet.matchAll(/([+-]?[0-9.]+)\s*%/g)];
  if (percentMatches.length > 0) {
    rows.push({ label: '区间波动', value: percentMatches.map((m) => `${m[1]}%`).join(' / ') });
  }
  const dateMatches = [...snippet.matchAll(/(\d{1,2}\s*月\s*\d{1,2}\s*日)/g)];
  if (dateMatches.length > 0) {
    rows.push({ label: '涉及日期', value: dateMatches.map((m) => m[1].replace(/\s+/g, '')).join(' / ') });
  }
  const currentMatch = snippet.match(/价格[=：:]?([0-9.]+)(美元|USD)?/);
  if (currentMatch) {
    rows.push({ label: '价格', value: `${currentMatch[1]}${currentMatch[2] || ''}` });
  }
  const percentMatch = snippet.match(/跌幅([-0-9.]+)%|涨幅([-0-9.]+)%/);
  if (percentMatch) {
    rows.push({ label: '区间变动', value: `${percentMatch[1] || percentMatch[2]}%` });
  }
  const rangeMatch = snippet.match(/(\d{4}-\d{2}-\d{2})至(\d{4}-\d{2}-\d{2})/);
  if (rangeMatch) {
    rows.push({ label: '区间', value: `${rangeMatch[1]} → ${rangeMatch[2]}` });
  }

  return rows;
}

function extractFinanceSeries(card) {
  const metadata = card.metadata || {};
  const bars = Array.isArray(metadata.series)
    ? metadata.series
    : Array.isArray(metadata.daily_details)
      ? metadata.daily_details
    : Array.isArray(metadata.daily_bars)
      ? metadata.daily_bars
    : (Array.isArray(metadata.historical_prices) ? metadata.historical_prices : []);

  if (bars.length > 1) {
    return bars
      .map((item) => ({
        label: item.date,
        value: Number(item.close),
        open: item.open,
        high: item.high,
        low: item.low,
        close: item.close,
        volume: item.volume,
        change_percent: item.change_percent,
      }))
      .filter((item) => Number.isFinite(item.value));
  }

  if (
    metadata.start_date && metadata.end_date
    && Number.isFinite(Number(metadata.start_close))
    && Number.isFinite(Number(metadata.end_close))
  ) {
    return [
      { label: metadata.start_date, value: Number(metadata.start_close) },
      { label: metadata.end_date, value: Number(metadata.end_close) },
    ];
  }

  const snippet = String(card.snippet || '');
  const rangeMatch = snippet.match(/(\d{4}-\d{2}-\d{2})至(\d{4}-\d{2}-\d{2}).*从([0-9.]+).*至([0-9.]+)/);
  if (rangeMatch) {
    return [
      { label: rangeMatch[1], value: Number(rangeMatch[3]) },
      { label: rangeMatch[2], value: Number(rangeMatch[4]) },
    ];
  }

  return [];
}

export default function EvidenceTabs({ evidenceCards }) {
  // Group cards by evidence_type
  const groups = {};
  evidenceCards.forEach((card) => {
    const type = card.evidence_type || 'other';
    if (!groups[type]) groups[type] = [];
    groups[type].push(card);
  });

  // Only show tabs that have cards
  const availableTabs = TABS.filter((t) => groups[t.key]?.length > 0);
  // Add "other" tab for unmatched types
  const otherTypes = Object.keys(groups).filter((k) => !TABS.some((t) => t.key === k));
  if (otherTypes.length > 0) {
    availableTabs.push({
      key: '_other',
      label: '其他',
      icon: IconFile,
      color: 'var(--color-text-muted)',
    });
  }

  const [activeTab, setActiveTab] = useState(availableTabs[0]?.key || '');
  const [focusedReference, setFocusedReference] = useState(null);

  useEffect(() => {
    const handler = (event) => {
      const referenceIndex = Number(event.detail?.referenceIndex);
      const artifactId = event.detail?.artifactId;
      const targetCard = artifactId
        ? evidenceCards.find((card) => card.id === artifactId)
        : evidenceCards.find((card) => card.reference_index === referenceIndex);
      if (!targetCard) return;
      const targetTab = TABS.some((tab) => tab.key === targetCard.evidence_type)
        ? targetCard.evidence_type
        : '_other';
      setActiveTab(targetTab);
      setFocusedReference(targetCard.reference_index || referenceIndex);
    };
    window.addEventListener('open-evidence-ref', handler);
    return () => window.removeEventListener('open-evidence-ref', handler);
  }, [evidenceCards]);

  if (availableTabs.length === 0) return null;

  const currentActiveTab = availableTabs.some((tab) => tab.key === activeTab)
    ? activeTab
    : (availableTabs[0]?.key || '');

  const activeCards = currentActiveTab === '_other'
    ? otherTypes.flatMap((k) => groups[k])
    : (groups[currentActiveTab] || []);

  return (
    <div className="evidence-panel animate-fade-in">
      <div className="evidence-tabs-bar">
        <span className="evidence-label">📎 参考文献 / 证据链</span>
        <div className="evidence-tabs">
          {availableTabs.map((tab) => {
            const TabIcon = tab.icon;
            return (
              <button
                key={tab.key}
                className={`evidence-tab ${currentActiveTab === tab.key ? 'active' : ''}`}
                style={currentActiveTab === tab.key ? { '--tab-color': tab.color } : {}}
                onClick={() => setActiveTab(tab.key)}
              >
                <TabIcon size={12} />
                <span>{tab.label}</span>
                <span className="evidence-count">{
                  tab.key === '_other'
                    ? otherTypes.reduce((sum, k) => sum + groups[k].length, 0)
                    : groups[tab.key].length
                }</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="evidence-cards-list">
        {activeCards.map((card, i) => (
          card.evidence_type === 'finance_data'
            ? (
              <FinanceEvidenceCard
                key={card.id || i}
                card={card}
                isFocused={focusedReference === card.reference_index}
              />
            )
            : (
              <EvidenceCard
                key={card.id || i}
                card={card}
                isFocused={focusedReference === card.reference_index}
              />
            )
        ))}
      </div>
    </div>
  );
}

function EvidenceCard({ card, isFocused }) {
  const [expanded, setExpanded] = useState(false);
  const typeConfig = {
    finance_data: { color: 'var(--color-finance)', bg: 'var(--color-finance-dim)', emoji: '📈' },
    local_rag: { color: 'var(--color-rag)', bg: 'var(--color-rag-dim)', emoji: '📚' },
    web_search: { color: 'var(--color-web)', bg: 'var(--color-web-dim)', emoji: '🌐' },
  };
  const config = typeConfig[card.evidence_type] || { color: 'var(--color-text-muted)', bg: 'var(--color-bg-tertiary)', emoji: '📄' };

  const snippet = card.snippet || '';
  const isLong = snippet.length > 200;
  const isOpen = expanded || isFocused;
  const displaySnippet = isOpen ? snippet : snippet.slice(0, 200);

  return (
    <div
      data-artifact-id={card.id}
      id={card.reference_index ? `evidence-ref-${card.reference_index}` : (card.id ? `artifact-ref-${card.id}` : undefined)}
      className={`evidence-card ${isFocused ? 'focused' : ''}`}
      style={{ '--card-color': config.color, '--card-bg': config.bg }}
    >
      <div className="ec-header">
        <span className="ec-ref-index">[{card.reference_index}]</span>
        <span className="ec-type-badge">{config.emoji}</span>
        <span className="ec-title">{card.title}</span>
        {card.source_label && (
          <span className="ec-source">{card.source_label}</span>
        )}
      </div>

      {card.summary && (
        <p className="ec-summary">{card.summary}</p>
      )}

      {snippet && (
        <div className="ec-snippet">
          <pre>{displaySnippet}{isLong && !isOpen ? '...' : ''}</pre>
          {isLong && (
            <button className="ec-expand-btn" onClick={() => setExpanded(!isOpen)}>
              {isOpen ? '收起' : '展开全部'}
            </button>
          )}
        </div>
      )}

      {card.highlight_text && (
        <div className="ec-highlight">
          <span className="ec-highlight-label">关键摘录</span>
          <p>{card.highlight_text}</p>
        </div>
      )}

      <div className="ec-footer">
        {card.locator?.url && (
          <a className="ec-link" href={card.locator.url} target="_blank" rel="noopener noreferrer">
            <IconLink size={11} />
            <span>{card.metadata?.domain || '来源链接'}</span>
          </a>
        )}
        {card.locator?.file_name && (
          <span className="ec-file">
            <IconFile size={11} />
            <span>{card.locator.file_name}</span>
            {card.locator.page_number && <span className="ec-page">P{card.locator.page_number}</span>}
          </span>
        )}
        {card.relevance && (
          <span className="ec-relevance">相关度: {card.relevance}</span>
        )}
      </div>
    </div>
  );
}

function FinanceEvidenceCard({ card, isFocused }) {
  const [expanded, setExpanded] = useState(false);
  const [activePoint, setActivePoint] = useState(0);
  const rows = extractFinanceRows(card);
  const series = extractFinanceSeries(card);
  const snippet = String(card.snippet || '').trim();
  const isOpen = expanded || isFocused;
  const sourceLabel = card.source_label || card.locator?.label || '行情来源';
  const linkLabel = card.locator?.url
    ? (() => {
        try {
          return new URL(card.locator.url).hostname.replace(/^www\./, '');
        } catch {
          return sourceLabel;
        }
      })()
    : null;

  return (
    <div
      data-artifact-id={card.id}
      id={card.reference_index ? `evidence-ref-${card.reference_index}` : (card.id ? `artifact-ref-${card.id}` : undefined)}
      className={`evidence-card finance-card ${isFocused ? 'focused' : ''}`}
      style={{ '--card-color': 'var(--color-finance)', '--card-bg': 'var(--color-finance-dim)' }}
    >
      <div className="ec-header">
        <span className="ec-ref-index">[{card.reference_index}]</span>
        <span className="ec-type-badge">📈</span>
        <span className="ec-title">{card.title}</span>
        {sourceLabel && <span className="ec-source">{sourceLabel}</span>}
      </div>

      {card.summary && <p className="ec-summary">{card.summary}</p>}

      <div className="finance-source-strip">
        <div className="finance-source-meta">
          <span className="finance-source-label">{sourceLabel}</span>
          {card.published_at && <span className="finance-source-date">{card.published_at}</span>}
        </div>
        {card.locator?.url && (
          <a className="finance-source-link" href={card.locator.url} target="_blank" rel="noopener noreferrer">
            <IconLink size={11} />
            <span>{linkLabel || '打开行情页'}</span>
          </a>
        )}
      </div>

      {rows.length > 0 && (
        <div className="finance-metrics-grid">
          {rows.map((row) => (
            <div key={row.label} className="finance-metric-card">
              <span className="finance-metric-label">{row.label}</span>
              <span className="finance-metric-value">{row.value}</span>
            </div>
          ))}
        </div>
      )}

      {series.length > 1 && (
        <FinanceMiniChart
          series={series}
          activePoint={activePoint}
          onSelectPoint={setActivePoint}
        />
      )}

      {snippet && (
        <div className="finance-snippet-panel">
          <div className="finance-snippet-header">数据说明</div>
          <pre>{isOpen ? snippet : snippet.slice(0, 180)}{snippet.length > 180 && !isOpen ? '...' : ''}</pre>
          {snippet.length > 180 && (
            <button className="ec-expand-btn" onClick={() => setExpanded(!isOpen)}>
              {isOpen ? '收起' : '展开全部'}
            </button>
          )}
        </div>
      )}

      <div className="ec-footer">
        {card.locator?.url && (
          <a className="ec-link" href={card.locator.url} target="_blank" rel="noopener noreferrer">
            <IconLink size={11} />
            <span>查看原始行情页面</span>
          </a>
        )}
        {card.relevance && <span className="ec-relevance">{card.relevance}</span>}
      </div>
    </div>
  );
}

function FinanceMiniChart({ series, activePoint, onSelectPoint }) {
  const width = 360;
  const height = 140;
  const paddingX = 18;
  const paddingY = 18;
  const values = series.map((point) => point.value);
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const valueSpan = Math.max(maxValue - minValue, 1);

  const points = series.map((point, index) => {
    const x = paddingX + ((width - paddingX * 2) * index) / Math.max(series.length - 1, 1);
    const y = height - paddingY - ((point.value - minValue) / valueSpan) * (height - paddingY * 2);
    return { ...point, x, y };
  });
  const path = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`).join(' ');
  const selected = points[Math.min(activePoint, points.length - 1)];

  return (
    <div className="finance-chart-panel">
      <div className="finance-chart-header">
        <span className="finance-snippet-header">价格走势</span>
        <span className="finance-chart-value">{selected.label} · {selected.value}</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="finance-chart-svg" role="img" aria-label="finance chart">
        <path d={path} className="finance-chart-line" />
        {points.map((point, index) => (
          <g key={`${point.label}_${index}`}>
            <circle
              cx={point.x}
              cy={point.y}
              r={index === activePoint ? 5 : 3.5}
              className={`finance-chart-dot ${index === activePoint ? 'active' : ''}`}
              onClick={() => onSelectPoint(index)}
              onMouseEnter={() => onSelectPoint(index)}
            />
          </g>
        ))}
      </svg>
      <div className="finance-chart-tooltip-grid">
        <span className="finance-tooltip-pill">{selected.label}</span>
        <span className="finance-tooltip-pill">收盘 {selected.close ?? selected.value}</span>
        {selected.change_percent !== undefined && selected.change_percent !== null && <span className="finance-tooltip-pill">日变化 {selected.change_percent}</span>}
        {selected.open !== undefined && selected.open !== null && <span className="finance-tooltip-pill">开盘 {selected.open}</span>}
        {selected.high !== undefined && selected.high !== null && <span className="finance-tooltip-pill">最高 {selected.high}</span>}
        {selected.low !== undefined && selected.low !== null && <span className="finance-tooltip-pill">最低 {selected.low}</span>}
        {selected.volume !== undefined && selected.volume !== null && <span className="finance-tooltip-pill">成交量 {selected.volume}</span>}
      </div>
      <div className="finance-chart-axis">
        {points.map((point, index) => (
          <button
            key={`${point.label}_btn`}
            className={`finance-chart-axis-btn ${index === activePoint ? 'active' : ''}`}
            onClick={() => onSelectPoint(index)}
          >
            {point.label}
          </button>
        ))}
      </div>
    </div>
  );
}
