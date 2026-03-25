import { Component } from 'react';

/**
 * React Error Boundary — prevents entire app from going blank on render errors.
 * Catches errors in child component tree and shows a fallback UI.
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    this.setState({ errorInfo });
    console.error('[ErrorBoundary] Component crash:', error, errorInfo);
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null, errorInfo: null });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div style={{
          padding: '24px',
          background: 'var(--color-bg-secondary, #1a1a2e)',
          border: '1px solid var(--color-error, #ef4444)',
          borderRadius: '12px',
          margin: '16px',
          color: 'var(--color-text-primary, #e5e7eb)',
          fontFamily: 'var(--font-sans, system-ui)',
        }}>
          <h3 style={{ color: 'var(--color-error, #ef4444)', margin: '0 0 8px' }}>
            ⚠️ 渲染错误
          </h3>
          <p style={{ fontSize: '14px', color: 'var(--color-text-muted, #9ca3af)', margin: '0 0 12px' }}>
            {this.state.error?.message || '未知渲染错误'}
          </p>
          {this.state.errorInfo && (
            <details style={{ fontSize: '12px', color: 'var(--color-text-dim, #6b7280)' }}>
              <summary style={{ cursor: 'pointer', marginBottom: '8px' }}>详细信息</summary>
              <pre style={{
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
                maxHeight: '200px',
                overflow: 'auto',
                padding: '8px',
                background: 'var(--color-bg-primary, #0f0f1a)',
                borderRadius: '6px',
                fontSize: '11px',
              }}>
                {this.state.errorInfo.componentStack}
              </pre>
            </details>
          )}
          <button
            onClick={this.handleReset}
            style={{
              marginTop: '12px',
              padding: '6px 16px',
              background: 'var(--color-accent, #6366f1)',
              border: 'none', borderRadius: 'var(--radius-full, 9999px)',
              color: 'white', cursor: 'pointer',
              fontSize: '13px',
            }}
          >
            重试
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
