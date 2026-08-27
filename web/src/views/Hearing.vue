<script setup>
// ABX-тренажёр (F3.4): два клипа носителей, ответ кликом или клавишами 1/2.
import { ref, onMounted, onUnmounted } from 'vue'
import { useRoute } from 'vue-router'
import { api, audioUrl, play } from '../api'

const route = useRoute()
const task = ref(null)
const message = ref(null)
const outcome = ref(null)
const error = ref(null)
const stats = ref(null)

onMounted(() => {
  next()
  window.addEventListener('keydown', onKey)
})
onUnmounted(() => window.removeEventListener('keydown', onKey))

function onKey(event) {
  if (!task.value || outcome.value) return
  if (event.key === '1') answer(task.value.options[0])
  if (event.key === '2') answer(task.value.options[1])
}

async function next() {
  outcome.value = null
  try {
    const data = await api.post('/api/abx/next', { contrast_id: route.query.contrast || null })
    task.value = data.task
    message.value = data.message
    if (task.value) playPair()
  } catch (e) {
    error.value = e.message
  }
}

function playPair() {
  play(audioUrl.abxClip(task.value.clip_a))
  setTimeout(() => play(audioUrl.abxClip(task.value.clip_b)), 1200)
}

async function answer(choice) {
  try {
    outcome.value = await api.post('/api/abx/answer', { trial_id: task.value.trial_id, choice })
    stats.value = outcome.value
  } catch (e) {
    error.value = e.message
  }
}
</script>

<template>
  <div>
    <h1>Слух</h1>
    <p class="lead">Пока ухо не различает пару, рот её не поставит.</p>

    <div v-if="error" class="status err">{{ error }}</div>
    <div v-if="message" class="card">{{ message }}</div>

    <template v-if="task">
      <div class="card">
        <p class="muted">Контраст: {{ task.contrast_id }}</p>
        <p>{{ task.instruction }}</p>
        <button @click="playPair">▶ Прослушать ещё раз</button>
      </div>

      <div class="card">
        <p class="muted">Какое слово прозвучало первым? (клавиши 1 и 2)</p>
        <div class="grid two">
          <button
            v-for="(option, index) in task.options"
            :key="option"
            class="hy big"
            :disabled="!!outcome"
            @click="answer(option)"
          >
            {{ index + 1 }}. {{ option }}
          </button>
        </div>

        <div v-if="outcome" :class="['status', outcome.correct ? 'ok' : 'err']">
          <template v-if="outcome.correct">Верно.</template>
          <template v-else>Не то: прозвучало <b class="hy">{{ outcome.expected }}</b>.</template>
        </div>

        <div v-if="stats" class="muted">
          В последних {{ stats.trials }} попытках верно {{ stats.accuracy_correct }}
          <span v-if="stats.unlocked" class="tag ok">контраст открыт — можно к режиму «Фраза»</span>
        </div>

        <button v-if="outcome" class="primary wide" style="margin-top: 10px" @click="next">
          Следующее
        </button>
      </div>
    </template>
  </div>
</template>

<style scoped>
.big { font-size: 22px; padding: 20px; }
</style>
