/**
 * App — Finance QA main layout
 */
import { useRef, useEffect } from 'react';
import { useFinanceChatStream } from './hooks/useFinanceChatStream';
import ChatInput from './components/ChatInput';
import MessageBubble from './components/MessageBubble';
import ErrorBoundary from './components/ErrorBoundary';
import { IconTrash, IconPlus } from './components/Icons';
import './App.css';

export default function App() {
  const { messages, isStreaming, sendMessage, stopStream, clearMessages } = useFinanceChatStream();
  const scrollRef = useRef(null);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const isEmpty = messages.length === 0;

  return (
    <div className="app-root">
      {/* ── Header ── */}
      <header className="app-header">
        {/* <div className="header-left">
          <div className="header-logo" style={{ borderRadius: '4px', border: '1.5px solid var(--color-border)' }}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="var(--color-accent)" strokeWidth="2.5">
              <path d="M12 2v20M17 5H9.5a3.5 3.5 0 000 7h5a3.5 3.5 0 010 7H6"/>
            </svg>
          </div>
          <h1 className="header-title" style={{ fontFamily: 'var(--font-serif)', fontSize: '1.4rem' }}>Finance QA</h1>
          <span className="header-badge">Whitebox</span>
        </div> */}
        <div className="header-right">
          {messages.length > 0 && (
            <>
              <button className="header-btn" onClick={clearMessages} title="清空对话">
                <IconTrash size={14} />
                <span>清空</span>
              </button>
              <button className="header-btn" onClick={clearMessages} title="新对话">
                <IconPlus size={14} />
                <span>新对话</span>
              </button>
            </>
          )}
        </div>
      </header>

      {/* ── Main Chat Area ── */}
      <main className={`app-main ${isEmpty ? 'center-content' : ''}`}>
        {isEmpty ? (
          <ChatInput
            onSend={sendMessage}
            isStreaming={isStreaming}
            onStop={stopStream}
            isEmpty={true}
          />
        ) : (
          <>
            <div className="messages-scroll" ref={scrollRef}>
              <div className="messages-container">
                <ErrorBoundary>
                  {messages.map((msg) => (
                    <MessageBubble key={msg.id} message={msg} />
                  ))}
                </ErrorBoundary>
              </div>
            </div>
            <ChatInput
              onSend={sendMessage}
              isStreaming={isStreaming}
              onStop={stopStream}
              isEmpty={false}
            />
          </>
        )}
      </main>
    </div>
  );
}
