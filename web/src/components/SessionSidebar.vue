<script setup lang="ts">
import type { SessionInfo } from '../types'

defineProps<{
  sessions: SessionInfo[]
  currentSessionId: string
  loading: boolean
}>()

const emit = defineEmits<{
  select: [sessionId: string]
  delete: [sessionId: string]
  create: []
}>()
</script>

<template>
  <aside class="sidebar">
    <div class="sidebar-header">
      <h2>会话列表</h2>
      <button class="btn-new" @click="emit('create')" title="新建会话">+</button>
    </div>

    <div v-if="loading" class="sidebar-loading">加载中...</div>

    <ul v-else class="session-list">
      <li v-if="sessions.length === 0" class="session-empty">暂无会话，点击 + 创建</li>
      <li
        v-for="s in sessions"
        :key="s.session_id"
        :class="['session-item', { active: s.session_id === currentSessionId }]"
        @click="emit('select', s.session_id)"
      >
        <div class="session-main">
          <span class="session-id">{{ s.session_id }}</span>
          <span class="session-meta">{{ s.message_count }} 条消息</span>
        </div>
        <div class="session-preview">{{ s.first_user_msg || '(空会话)' }}</div>
        <div class="session-time">{{ s.mtime_str }}</div>
        <button
          class="btn-delete"
          @click.stop="emit('delete', s.session_id)"
          title="删除会话"
        >
          &times;
        </button>
      </li>
    </ul>
  </aside>
</template>

<style scoped>
.sidebar {
  width: 280px;
  min-width: 280px;
  height: 100vh;
  background: #1e1e2e;
  color: #cdd6f4;
  display: flex;
  flex-direction: column;
  border-right: 1px solid #313244;
}

.sidebar-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px;
  border-bottom: 1px solid #313244;
}

.sidebar-header h2 {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
}

.btn-new {
  width: 32px;
  height: 32px;
  border: none;
  border-radius: 6px;
  background: #89b4fa;
  color: #1e1e2e;
  font-size: 20px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background 0.2s;
}

.btn-new:hover {
  background: #74c7ec;
}

.sidebar-loading {
  padding: 16px;
  color: #6c7086;
}

.session-list {
  list-style: none;
  margin: 0;
  padding: 8px;
  overflow-y: auto;
  flex: 1;
}

.session-empty {
  padding: 16px;
  color: #6c7086;
  text-align: center;
}

.session-item {
  padding: 10px 12px;
  border-radius: 8px;
  cursor: pointer;
  position: relative;
  margin-bottom: 4px;
  transition: background 0.15s;
}

.session-item:hover {
  background: #313244;
}

.session-item.active {
  background: #45475a;
}

.session-main {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
}

.session-id {
  font-weight: 500;
  font-size: 13px;
}

.session-meta {
  font-size: 11px;
  color: #6c7086;
}

.session-preview {
  font-size: 12px;
  color: #a6adc8;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  margin-bottom: 2px;
}

.session-time {
  font-size: 11px;
  color: #6c7086;
}

.btn-delete {
  position: absolute;
  top: 8px;
  right: 8px;
  width: 22px;
  height: 22px;
  border: none;
  border-radius: 4px;
  background: transparent;
  color: #6c7086;
  font-size: 16px;
  cursor: pointer;
  display: none;
  align-items: center;
  justify-content: center;
}

.session-item:hover .btn-delete {
  display: flex;
}

.btn-delete:hover {
  background: #f38ba8;
  color: #1e1e2e;
}
</style>
