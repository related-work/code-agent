/** 会话元信息 */
export interface SessionInfo {
  session_id: string
  message_count: number
  event_count: number
  active_skill: string | null
  first_user_msg: string
  mtime: number
  mtime_str: string
}

/** 历史消息 */
export interface HistoryMessage {
  role: 'user' | 'agent' | 'tool' | 'system'
  content: string
  tool_calls?: { name: string; args: Record<string, unknown> }[] | null
  tool_call_id?: string | null
  name?: string | null
}

/** SSE 事件类型 */
export type SSEEvent =
  | { kind: 'token'; text: string }
  | { kind: 'tool_call'; name: string; args: Record<string, unknown>; tool_call_id: string }
  | { kind: 'tool_result'; name: string; tool_call_id: string; content_summary: string }
  | { kind: 'done'; llm_calls: number; token_usage: number; final_content: string; cancelled?: boolean }
  | { kind: 'error'; message: string }

/** API 基础路径 */
export const API_BASE = '/api'
