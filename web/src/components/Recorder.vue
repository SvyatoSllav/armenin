<script setup>
// Запись через MediaRecorder. SPA не оценивает запись — только отправляет (L2).
import { ref, onUnmounted } from 'vue'

const props = defineProps({
  label: { type: String, default: 'Записать' },
  busy: { type: Boolean, default: false },
  autoStopMs: { type: Number, default: 15000 },
})
const emit = defineEmits(['recorded', 'error'])

const recording = ref(false)
let recorder = null
let chunks = []
let timer = null

async function start() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    recorder = new MediaRecorder(stream)
    chunks = []
    recorder.ondataavailable = (event) => chunks.push(event.data)
    recorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop())
      emit('recorded', new Blob(chunks, { type: recorder.mimeType || 'audio/webm' }))
    }
    recorder.start()
    recording.value = true
    timer = setTimeout(stop, props.autoStopMs)
  } catch (e) {
    emit('error', 'нет доступа к микрофону: ' + e.message)
  }
}

function stop() {
  clearTimeout(timer)
  if (recorder && recorder.state !== 'inactive') recorder.stop()
  recording.value = false
}

onUnmounted(stop)
</script>

<template>
  <button
    :class="recording ? 'rec' : 'primary'"
    :disabled="busy"
    @click="recording ? stop() : start()"
  >
    {{ busy ? 'Разбираю…' : recording ? 'Стоп' : label }}
  </button>
</template>
