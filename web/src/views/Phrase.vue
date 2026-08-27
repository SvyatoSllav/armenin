<script setup>
// Режим «Фраза» (F3.5): выбор фразы по контрасту, запись, полный разбор.
import { ref, onMounted, computed } from 'vue'
import { useRoute } from 'vue-router'
import { api, audioUrl, play } from '../api'
import Recorder from '../components/Recorder.vue'
import Analysis from '../components/Analysis.vue'

const route = useRoute()
const phrases = ref([])
const contrasts = ref([])
const selected = ref(null)
const filter = ref(route.query.contrast || '')
const report = ref(null)
const busy = ref(false)
const error = ref(null)

onMounted(async () => {
  await load()
  const progress = await api.get('/api/progress').catch(() => null)
  if (progress) contrasts.value = progress.abx.map((item) => item.contrast_id)
})

async function load() {
  const path = filter.value ? `/api/phrases?contrast_id=${filter.value}` : '/api/phrases'
  phrases.value = (await api.get(path)).phrases
  selected.value = phrases.value[0] || null
  report.value = null
}

const listened = computed(() => selected.value && selected.value.text)

function playReference() {
  play(audioUrl.reference(selected.value.text))
}

async function submit(blob) {
  busy.value = true
  report.value = null
  try {
    report.value = await api.upload('/api/attempts', blob, { phrase_id: selected.value.id })
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div>
    <h1>Фраза</h1>
    <p class="lead">Произнесите фразу и посмотрите, какие звуки прозвучали не так.</p>

    <div v-if="error" class="status err">{{ error }}</div>

    <div class="card row">
      <select v-model="filter" @change="load">
        <option value="">все контрасты</option>
        <option v-for="id in contrasts" :key="id" :value="id">{{ id }}</option>
      </select>
      <select v-if="phrases.length" v-model="selected">
        <option v-for="phrase in phrases" :key="phrase.id" :value="phrase">
          {{ phrase.text }} — {{ phrase.translation }}
        </option>
      </select>
    </div>

    <div v-if="selected" class="card">
      <p class="hy phrase">{{ selected.text }}</p>
      <p class="muted">
        {{ selected.translation }}
        <span v-if="selected.unverified" class="tag">не вычитано носителем</span>
      </p>
      <div class="row">
        <Recorder :busy="busy" @recorded="submit" @error="error = $event" />
        <button v-if="listened" @click="playReference">▶ Эталон</button>
      </div>
    </div>

    <Analysis v-if="report" :report="report" :reference-ref="selected ? selected.text : null" />
  </div>
</template>

<style scoped>
.phrase { font-size: 30px; color: var(--ink); margin: 0 0 6px; }
select { font: inherit; padding: 8px; border-radius: 8px; border: 1px solid var(--line); max-width: 100%; }
</style>
