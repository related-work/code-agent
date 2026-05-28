<script setup lang="ts">
import { ref } from 'vue'

defineProps<{
  toolCalls: { name: string; args: Record<string, unknown>; toolCallId?: string }[]
}>()

const expanded = ref<Record<string, boolean>>({})

function toggle(toolCallId: string) {
  expanded.value[toolCallId] = !expanded.value[toolCallId]
}
</script>

<template>
  <div class="tool-calls">
    <div
      v-for="(tc, idx) in toolCalls"
      :key="tc.toolCallId || idx"
      class="tool-call-card"
    >
      <div class="tool-header" @click="toggle(tc.toolCallId || String(idx))">
        <span class="tool-icon">{{ expanded[tc.toolCallId || String(idx)] ? '▼' : '▶' }}</span>
        <span class="tool-name">{{ tc.name }}</span>
      </div>
      <pre v-if="expanded[tc.toolCallId || String(idx)]" class="tool-args">{{
        JSON.stringify(tc.args, null, 2)
      }}</pre>
    </div>
  </div>
</template>

<style scoped>
.tool-calls {
  margin-bottom: 8px;
}

.tool-call-card {
  background: #1e1e2e;
  border: 1px solid #45475a;
  border-radius: 6px;
  padding: 6px 10px;
  margin-bottom: 4px;
}

.tool-header {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  font-size: 13px;
  color: #a6e3a1;
}

.tool-icon {
  font-size: 10px;
  color: #6c7086;
}

.tool-name {
  font-weight: 500;
}

.tool-args {
  margin-top: 8px;
  padding: 8px;
  background: #11111b;
  border-radius: 4px;
  color: #cdd6f4;
  font-size: 12px;
  overflow-x: auto;
  white-space: pre-wrap;
}
</style>
