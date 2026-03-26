/**
 * Finance Chat API — SSE streaming client
 *
 * SSE spec: each event is delimited by a blank line (\n\n).
 * An event can contain:
 *   event: <name>\n
 *   data: <json-line>\n
 *   \n   (blank line = end of event)
 *
 * A single data payload may span only one `data:` line because the backend
 * serializes each event as a single JSON line. However, network chunking may
 * split the text arbitrarily, so we accumulate into a buffer and only process
 * complete events (terminated by \n\n).
 */

const API_BASE = '';

async function buildError(response) {
  let detail = '';
  try {
    detail = await response.text();
  } catch {
    detail = '';
  }
  const suffix = detail ? ` - ${detail.slice(0, 300)}` : '';
  return new Error(`API error: ${response.status} ${response.statusText}${suffix}`);
}

/**
 * Send a chat request and return an SSE stream.
 * Yields parsed { event, data } objects.
 */
export async function* streamChat({
  requestId,
  query,
  conversationHistory = [],
  stream = true,
  thinkingMode = true,
  enableLocalRag = true,
  enableFinanceData = true,
  enableWebSearch = false,
  enableVisualization = false,
  imageBase64 = null,
  imageUrl = null,
  signal,
}) {
  const body = {
    request_id: requestId,
    query,
    conversation_history: conversationHistory,
    stream,
    thinking_mode: thinkingMode,
    enable_local_rag: enableLocalRag,
    enable_finance_data: enableFinanceData,
    enable_web_search: enableWebSearch,
    enable_visualization: enableVisualization,
  };
  if (imageBase64) body.image_base64 = imageBase64;
  if (imageUrl) body.image_url = imageUrl;

  const response = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    throw await buildError(response);
  }

  if (!stream) {
    const json = await response.json();
    yield { event: 'completed', data: json };
    return;
  }

  if (!response.body) {
    throw new Error('Server disconnected without sending a response body.');
  }

  // ── Robust SSE parser ──
  // We accumulate ALL incoming text into `buffer` and split on double-newline
  // boundaries (\n\n) to extract complete SSE events.
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;

    buffer += decoder.decode(value, { stream: true });

    // Split on double-newline: each segment between \n\n is one SSE event block
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      const parsed = parseSSEBlock(block);
      if (parsed) {
        yield parsed;
      }
    }
  }

  // Flush any remaining data in buffer (server may not always end with \n\n)
  if (buffer.trim()) {
    const parsed = parseSSEBlock(buffer);
    if (parsed) {
      yield parsed;
    }
  }
}

/**
 * Parse a single SSE event block (text between two \n\n boundaries).
 * Returns { event, data } or null if unparseable.
 */
function parseSSEBlock(block) {
  let eventName = 'message';
  const dataFragments = [];

  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataFragments.push(line.slice(5));
    }
    // Ignore other fields (id:, retry:, comments starting with :)
  }

  if (dataFragments.length === 0) return null;

  // Join all data: lines (SSE spec says join with \n)
  const raw = dataFragments.join('\n').trim();
  if (!raw) return null;

  try {
    const data = JSON.parse(raw);
    return { event: eventName, data };
  } catch (e) {
    console.warn(`[SSE] Failed to parse ${eventName} event:`, e.message);
    console.warn(`[SSE] Raw data (${raw.length} chars):`, raw.slice(0, 200));
    return null;
  }
}

/**
 * Non-streaming chat request.
 */
export async function chatOnce(params) {
  const resp = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      request_id: params.requestId,
      query: params.query,
      conversation_history: params.conversationHistory ?? [],
      stream: false,
      thinking_mode: params.thinkingMode ?? true,
      enable_local_rag: params.enableLocalRag ?? true,
      enable_finance_data: params.enableFinanceData ?? true,
      enable_web_search: params.enableWebSearch ?? false,
      enable_visualization: params.enableVisualization ?? false,
    }),
  });
  if (!resp.ok) throw await buildError(resp);
  return resp.json();
}

/**
 * Health check
 */
export async function healthCheck() {
  const resp = await fetch(`${API_BASE}/health`);
  return resp.json();
}
