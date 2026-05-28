<script setup lang="ts">
import { onMounted } from 'vue'
import { useSession } from './composables/useSession'
import SessionSidebar from './components/SessionSidebar.vue'
import ChatPanel from './components/ChatPanel.vue'

const {
  currentSessionId,
  sessions,
  loading,
  loadSessions,
  createSession,
  switchSession,
  deleteSession,
} = useSession()

onMounted(() => {
  loadSessions()
})

async function handleCreate() {
  const sid = await createSession()
  if (sid) {
    await loadSessions()
  }
}

function handleSelect(sessionId: string) {
  switchSession(sessionId)
}

async function handleDelete(sessionId: string) {
  await deleteSession(sessionId)
}
</script>

<template>
  <div class="app-layout">
    <SessionSidebar
      :sessions="sessions"
      :current-session-id="currentSessionId"
      :loading="loading"
      @select="handleSelect"
      @delete="handleDelete"
      @create="handleCreate"
    />
    <ChatPanel :session-id="currentSessionId" />
  </div>
</template>

<style scoped>
.app-layout {
  display: flex;
  height: 100vh;
  width: 100vw;
  overflow: hidden;
}
</style>
