<script setup>
// Разговор (E4): лента реплик, в конце — трёхслойная сводка с кнопками-действиями.
import { ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { api, audioUrl, play } from '../api'
import Recorder from '../components/Recorder.vue'

const router = useRouter()
const topics = ref([])
const topic = ref(null)
const session = ref(null)
const turns = ref([])
const summary = ref(null)
const busy = ref(false)
const error = ref(null)

onMounted(async () => {
  topics.value = (await api.get('/api/dialogue/topics')).topics
  topic.value = topics.value[0] || null
})

async function start() {
  error.value = null
  summary.value = null
  turns.value = []
  const data = await api.post('/api/dialogue/start', { topic_id: topic.value.id })
  session.value = data.session_id
  if (data.opening) turns.value.push({ side: 'bot', text: data.opening })
}

async function say(blob) {
  busy.value = true
  error.value = null
  try {
    const result = await api.upload(`/api/dialogue/${session.value}/turn`, blob)
    turns.value.push({ side: 'me', text: result.user_text, analysis: result.analysis })
    turns.value.push({ side: 'bot', text: result.reply_text, audio: result.reply_audio })
    if (result.reply_audio) play(audioUrl.dialogue(result.reply_audio))
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

async function finish() {
  busy.value = true
  try {
    summary.value = await api.post(`/api/dialogue/${session.value}/finish`)
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

async function toVocab() {
  await api.post('/api/vocab/from-dialogue', {
    session_id: summary.value.session_id,
    words: summary.value.words.map((item) => ({ word: item.word, translation: '' })),
  })
  router.push('/words')
}

function trainSounds() {
  const first = summary.value.sounds[0]
  router.push({ name: 'phrase', query: { contrast: first?.contrast_id || '' } })
}
</script>

<template>
  <div>
    <h1>Разговор</h1>
    <p class="lead">Во время беседы система молчит. Разбор — в конце.</p>

    <div v-if="error" class="status err">{{ error }}</div>

    <div v-if="!session" class="card row">
      <select v-model="topic">
        <option v-for="item in topics" :key="item.id" :value="item">
          {{ item.title }} · {{ item.cefr }}
        </option>
      </select>
      <button class="primary" :disabled="!topic" @click="start">Начать разговор</button>
    </div>

    <template v-else>
      <div class="card feed">
        <div v-for="(turn, index) in turns" :key="index" :class="['turn', turn.side]">
          <span class="hy">{{ turn.text }}</span>
          <button v-if="turn.audio" class="tiny" @click="play(audioUrl.dialogue(turn.audio))">▶</button>
          <span v-if="turn.side === 'me' && turn.analysis === 'queued'" class="muted"> · разбираю…</span>
        </div>
      </div>

      <div class="row">
        <Recorder label="Сказать" :busy="busy" @recorded="say" @error="error = $event" />
        <button :disabled="busy" @click="finish">Завершить и посмотреть сводку</button>
      </div>
    </template>

    <template v-if="summary">
      <h2>Сводка</h2>

      <div class="card">
        <h3>Звуки</h3>
        <p v-if="summary.sounds_message" class="muted">{{ summary.sounds_message }}</p>
        <div v-for="sound in summary.sounds" :key="sound.phoneme" class="sound">
          <b class="hy">{{ sound.phoneme }}</b>
          — верно {{ sound.seen - sound.wrong }} из {{ sound.seen }}
          <div class="muted">{{ sound.instruction }}</div>
        </div>
      </div>

      <div class="card">
        <h3>Грамматика и слова</h3>
        <p v-if="!summary.llm_notes.length" class="muted">Замечаний нет.</p>
        <div v-for="(note, index) in summary.llm_notes" :key="index">
          <b>Реплика {{ note.turn }}:</b> {{ note.note }}
          <span v-if="note.better" class="hy"> → {{ note.better }}</span>
          <span class="tag">{{ note.source }}</span>
        </div>
      </div>

      <div class="card">
        <h3>Слова, сказанные не по-армянски</h3>
        <p v-if="!summary.words.length" class="muted">Таких не было.</p>
        <span v-for="item in summary.words" :key="item.word" class="pill">
          {{ item.word }} ×{{ item.count }}
        </span>
      </div>

      <div class="row">
        <button v-if="summary.sounds.length" class="primary" @click="trainSounds">
          Тренировать звуки
        </button>
        <button v-if="summary.words.length" @click="toVocab">Слова в повторение</button>
      </div>
    </template>
  </div>
</template>

<style scoped>
.feed { max-height: 380px; overflow-y: auto; }
.turn { padding: 6px 0; }
.turn.bot { color: var(--accent); }
.turn.me { color: var(--ink); }
.tiny { padding: 1px 7px; margin-left: 6px; }
.sound { padding: 6px 0; border-bottom: 1px solid var(--line); }
.pill { display: inline-block; background: var(--accent-soft); border-radius: 999px;
  padding: 3px 10px; margin: 0 6px 6px 0; font-size: 14px; }
select { font: inherit; padding: 8px; border-radius: 8px; border: 1px solid var(--line); }
</style>
