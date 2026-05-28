import { ref, shallowRef } from 'vue'
import type { SSEEvent, HistoryMessage } from '../types'
import { API_BASE } from '../types'

export interface DisplayMessage {
  id: number
  role: 'user' | 'agent' | 'tool'
  content: string
  toolCalls?: { name: string; args: Record<string, unknown> }[]
  toolCallId?: string
  toolName?: string
  isStreaming?: boolean
}

let nextId = 1

export function useChat() {
  const messages = shallowRef<DisplayMessage[]>([])
  const isStreaming = ref(false)
  const error = ref('')
  const lastTokenUsage = ref<{ llm_calls: number; token_usage: number } | null>(null)
  let abortController: AbortController | null = null

  /** 加载历史消息 */
  async function loadHistory(sessionId: string) {
    try {
      const res = await fetch(`${API_BASE}/chat/history?session_id=${sessionId}`)
      const data = await res.json()
      const raw: HistoryMessage[] = data.messages || []
      messages.value = raw
        .filter((m) => m.role !== 'system')
        .map((m) => ({
          id: nextId++,
          role: m.role as DisplayMessage['role'],
          content: m.content,
          toolCalls: m.tool_calls || undefined,
          toolCallId: m.tool_call_id || undefined,
          toolName: m.name || undefined,
        }))
    } catch (e) {
      console.error('加载历史失败:', e)
    }
  }

  /** 发送消息并通过 SSE 接收流式响应 */
  async function sendMessage(sessionId: string, text: string) {
    if (!text.trim() || !sessionId) return

    error.value = ''

    // 追加用户消息
    const userMsg: DisplayMessage = {
      id: nextId++,
      role: 'user',
      content: text,
    }
    messages.value = [...messages.value, userMsg]

    // 创建一个占位的 agent 消息用于流式更新
    const agentMsg: DisplayMessage = {
      id: nextId++,
      role: 'agent',
      content: '',
      isStreaming: true,
    }

    isStreaming.value = true

    try {
      // Step 1: POST 发送消息
      const sendRes = await fetch(`${API_BASE}/chat/send`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, message: text }),
      })
      if (!sendRes.ok) {
        const err = await sendRes.json()
        throw new Error(err.detail || '发送失败')
      }

      // Step 2: GET SSE 流式接收
      abortController = new AbortController()
      const streamRes = await fetch(`${API_BASE}/chat/stream?session_id=${sessionId}`, {
        signal: abortController.signal,
      })

      if (!streamRes.ok) {
        throw new Error(`SSE 连接失败: ${streamRes.status}`)
      }

      const reader = streamRes.body?.getReader()
      if (!reader) throw new Error('无法读取响应流')

      const decoder = new TextDecoder()
      let buffer = ''
      let agentContent = ''

      // 将 agentMsg 加入消息列表
      messages.value = [...messages.value, agentMsg]

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const jsonStr = line.slice(6).trim()
          if (!jsonStr) continue

          try {
            const event: SSEEvent = JSON.parse(jsonStr)

            switch (event.kind) {
              case 'token':
                agentContent += event.text
                updateLastAgentMessage(agentContent, true)
                break

              case 'tool_call':
                appendToolCall(event.name, event.args, event.tool_call_id)
                break

              case 'tool_result':
                appendToolResult(event.name, event.content_summary)
                break

              case 'done':
                agentContent = event.final_content || agentContent
                updateLastAgentMessage(agentContent, false)
                lastTokenUsage.value = {
                  llm_calls: event.llm_calls,
                  token_usage: event.token_usage,
                }
                break

              case 'error':
                error.value = event.message
                updateLastAgentMessage(agentContent, false)
                break
            }
          } catch {
            // 忽略解析错误
          }
        }
      }
    } catch (e: unknown) {
      if (e instanceof DOMException && e.name === 'AbortError') {
        // 用户主动停止
      } else {
        error.value = e instanceof Error ? e.message : '未知错误'
        updateLastAgentMessage('', false)
      }
    } finally {
      isStreaming.value = false
      abortController = null
    }
  }

  /** 更新最后一条 agent 消息 */
  function updateLastAgentMessage(content: string, streaming: boolean) {
    const msgs = [...messages.value]
    for (let i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i].role === 'agent') {
        msgs[i] = { ...msgs[i], content, isStreaming: streaming }
        break
      }
    }
    messages.value = msgs
  }

  /** 追加工具调用信息到 agent 消息 */
  function appendToolCall(name: string, args: Record<string, unknown>, toolCallId: string) {
    const msgs = [...messages.value]
    for (let i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i].role === 'agent') {
        const existing = msgs[i].toolCalls || []
        msgs[i] = {
          ...msgs[i],
          toolCalls: [...existing, { name, args, toolCallId }],
        }
        break
      }
    }
    messages.value = msgs
  }

  /** 追加工具结果到消息列表 */
  function appendToolResult(name: string, contentSummary: string) {
    messages.value = [
      ...messages.value,
      {
        id: nextId++,
        role: 'tool' as const,
        content: contentSummary,
        toolName: name,
      },
    ]
  }

  /** 停止当前流式请求 */
  function stopStreaming(sessionId: string) {
    if (abortController) {
      abortController.abort()
      abortController = null
    }
    // 通知后端停止
    fetch(`${API_BASE}/chat/stop`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    }).catch(console.error)
  }

  /** 清空当前消息列表 */
  function clearMessages() {
    messages.value = []
    error.value = ''
    lastTokenUsage.value = null
  }

  return {
    messages,
    isStreaming,
    error,
    lastTokenUsage,
    loadHistory,
    sendMessage,
    stopStreaming,
    clearMessages,
  }
}
