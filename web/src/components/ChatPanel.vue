<script setup lang="ts">
import { ref, nextTick, watch, onMounted } from 'vue'
import { useChat, type DisplayMessage } from '../composables/useChat'
import MessageBubble from './MessageBubble.vue'
import ToolCallCard from './ToolCallCard.vue'

const props = defineProps<{
  sessionId: string
}>()

const {
  messages,
  isStreaming,
  error,
  lastTokenUsage,
  loadHistory,
  sendMessage,
  stopStreaming,
  clearMessages,
} = useChat()

const inputText = ref('')
const chatContainer = ref<HTMLElement | null>(null)

watch(
  () => props.sessionId,
  async (newId) => {
    clearMessages()
    if (newId) {
      await loadHistory(newId)
      scrollToBottom()
    }
  },
)

onMounted(async () => {
  if (props.sessionId) {
    await loadHistory(props.sessionId)
    scrollToBottom()
  }
})

watch(messages, () => {
  nextTick(scrollToBottom)
}, { deep: true })

function scrollToBottom() {
  nextTick(() => {
    if (chatContainer.value) {
      chatContainer.value.scrollTop = chatContainer.value.scrollHeight
    }
  })
}

async function handleSend() {
  const text = inputText.value.trim()
  if (!text || isStreaming.value) return
  inputText.value = ''
  await sendMessage(props.sessionId, text)
}

function handleStop() {
  stopStreaming(props.sessionId)
}

function handleKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    handleSend()
  }
}
</script>

<template>
  <div class="chat-panel">
    <!-- 消息区域 -->
    <div ref="chatContainer" class="chat-messages">
      <div v-if="!sessionId" class="chat-placeholder">
        请先创建或选择一个会话
      </div>
      <div v-else-if="messages.length === 0 && !isStreaming" class="chat-placeholder">
        输入消息开始对话
      </div>

      <template v-for="msg in messages" :key="msg.id">
        <!-- 工具调用卡片（agent 消息前显示） -->
        <ToolCallCard
          v-if="msg.toolCalls && msg.toolCalls.length > 0"
          :tool-calls="msg.toolCalls"
        />
        <MessageBubble
          :role="msg.role"
          :content="msg.content"
          :is-streaming="msg.isStreaming"
        />
      </template>

      <div v-if="error" class="chat-error">{{ error }}</div>

      <div v-if="lastTokenUsage" class="token-usage">
        LLM 调用: {{ lastTokenUsage.llm_calls }} 次 | Token: {{ lastTokenUsage.token_usage }}
      </div>
    </div>

    <!-- 输入区域 -->
    <div class="chat-input" v-if="sessionId">
      <textarea
        v-model="inputText"
        :disabled="isStreaming"
        placeholder="输入消息... (Enter 发送, Shift+Enter 换行)"
        rows="2"
        @keydown="handleKeydown"
      ></textarea>
      <div class="input-actions">
        <button
          v-if="!isStreaming"
          class="btn-send"
          @click="handleSend"
          :disabled="!inputText.trim()"
        >
          发送
        </button>
        <button v-else class="btn-stop" @click="handleStop">
          停止
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chat-panel {
  flex: 1;
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: #181825;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
}

.chat-placeholder {
  margin: auto;
  color: #6c7086;
  font-size: 16px;
  text-align: center;
}

.chat-error {
  padding: 8px 12px;
  margin: 8px 0;
  background: #f38ba8;
  color: #1e1e2e;
  border-radius: 6px;
  font-size: 13px;
}

.token-usage {
  text-align: center;
  color: #6c7086;
  font-size: 11px;
  padding: 8px;
}

.chat-input {
  border-top: 1px solid #313244;
  padding: 12px 16px;
  display: flex;
  gap: 8px;
  align-items: flex-end;
  background: #1e1e2e;
}

.chat-input textarea {
  flex: 1;
  background: #313244;
  border: 1px solid #45475a;
  border-radius: 8px;
  color: #cdd6f4;
  padding: 10px 12px;
  font-size: 14px;
  font-family: inherit;
  resize: none;
  outline: none;
  transition: border-color 0.2s;
}

.chat-input textarea:focus {
  border-color: #89b4fa;
}

.chat-input textarea:disabled {
  opacity: 0.6;
}

.input-actions {
  display: flex;
  gap: 6px;
}

.btn-send,
.btn-stop {
  padding: 8px 16px;
  border: none;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.2s;
}

.btn-send {
  background: #89b4fa;
  color: #1e1e2e;
}

.btn-send:hover:not(:disabled) {
  background: #74c7ec;
}

.btn-send:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.btn-stop {
  background: #f38ba8;
  color: #1e1e2e;
}

.btn-stop:hover {
  background: #eba0ac;
}
</style>
