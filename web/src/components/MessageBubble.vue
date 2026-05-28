<script setup lang="ts">
defineProps<{
  role: 'user' | 'agent' | 'tool'
  content: string
  isStreaming?: boolean
}>()
</script>

<template>
  <div :class="['message-bubble', role]">
    <div class="message-role">
      {{ role === 'user' ? '你' : role === 'agent' ? 'Agent' : '工具' }}
    </div>
    <div class="message-content" v-text="content + (isStreaming ? '▊' : '')"></div>
  </div>
</template>

<style scoped>
.message-bubble {
  padding: 12px 16px;
  border-radius: 8px;
  margin-bottom: 8px;
  max-width: 85%;
}

.message-bubble.user {
  background: #89b4fa;
  color: #1e1e2e;
  align-self: flex-end;
  margin-left: auto;
}

.message-bubble.agent {
  background: #313244;
  color: #cdd6f4;
  align-self: flex-start;
}

.message-bubble.tool {
  background: #1e1e2e;
  color: #a6adc8;
  align-self: flex-start;
  border: 1px solid #45475a;
  font-size: 13px;
}

.message-role {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  margin-bottom: 4px;
  opacity: 0.7;
}

.message-content {
  white-space: pre-wrap;
  word-break: break-word;
  line-height: 1.5;
  font-size: 14px;
}

.message-content:empty::after {
  content: '思考中...';
  color: #6c7086;
  font-style: italic;
}
</style>
