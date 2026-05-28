import { ref, computed } from 'vue'
import type { SessionInfo } from '../types'
import { API_BASE } from '../types'

/** 当前活跃的会话 ID，持久化到 localStorage */
const currentSessionId = ref(localStorage.getItem('currentSessionId') || '')
const sessions = ref<SessionInfo[]>([])
const loading = ref(false)

export function useSession() {
  /** 是否有活跃会话 */
  const hasSession = computed(() => !!currentSessionId.value)

  /** 加载会话列表 */
  async function loadSessions() {
    loading.value = true
    try {
      const res = await fetch(`${API_BASE}/session/list`)
      const data = await res.json()
      sessions.value = data.sessions || []
    } catch (e) {
      console.error('加载会话列表失败:', e)
    } finally {
      loading.value = false
    }
  }

  /** 创建新会话 */
  async function createSession(sessionId?: string): Promise<string | null> {
    try {
      const res = await fetch(`${API_BASE}/session/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId || null }),
      })
      const data = await res.json()
      if (data.session_id) {
        currentSessionId.value = data.session_id
        localStorage.setItem('currentSessionId', data.session_id)
        await loadSessions()
        return data.session_id
      }
    } catch (e) {
      console.error('创建会话失败:', e)
    }
    return null
  }

  /** 切换会话 */
  function switchSession(sessionId: string) {
    currentSessionId.value = sessionId
    localStorage.setItem('currentSessionId', sessionId)
    fetch(`${API_BASE}/session/switch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    }).catch(console.error)
  }

  /** 删除会话 */
  async function deleteSession(sessionId: string) {
    try {
      await fetch(`${API_BASE}/session/delete`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId }),
      })
      if (currentSessionId.value === sessionId) {
        currentSessionId.value = ''
        localStorage.removeItem('currentSessionId')
      }
      await loadSessions()
    } catch (e) {
      console.error('删除会话失败:', e)
    }
  }

  return {
    currentSessionId,
    sessions,
    loading,
    hasSession,
    loadSessions,
    createSession,
    switchSession,
    deleteSession,
  }
}
