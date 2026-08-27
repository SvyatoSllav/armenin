<script setup>
// Плеер урока (F1.2): заметка -> очередь упражнений с возвратом ошибочных в конец.
import { ref, computed, onMounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, audioUrl, play } from '../api'
import Keyboard from '../components/Keyboard.vue'
import Recorder from '../components/Recorder.vue'
import Analysis from '../components/Analysis.vue'

const route = useRoute()
const router = useRouter()
const lesson = ref(null)
const error = ref(null)
const stage = ref('note')
const queue = ref([])
const mistakes = ref(0)
const answer = ref('')
const picked = ref(null)
const bank = ref([])
const pairsPicked = ref({})
const result = ref(null)
const report = ref(null)
const busy = ref(false)
const finish = ref(null)

const current = computed(() => queue.value[0] || null)

onMounted(async () => {
  try {
    lesson.value = await api.get(`/api/lessons/${route.params.id}`)
  } catch (e) {
    error.value = e.message
  }
})

function startExercises() {
  queue.value = [...lesson.value.exercises]
  stage.value = 'exercises'
  reset()
}

function reset() {
  answer.value = ''
  picked.value = null
  bank.value = []
  pairsPicked.value = {}
  result.value = null
  report.value = null
}

function speakExample(name, rate = 1) {
  play(audioUrl.content(name), rate)
}

function toggleToken(token, index) {
  const key = `${token}-${index}`
  const position = bank.value.findIndex((item) => item.key === key)
  if (position >= 0) bank.value.splice(position, 1)
  else bank.value.push({ key, token })
}

function answerPayload(exercise) {
  if (exercise.type === 'choice') return picked.value
  if (exercise.type === 'word_bank') return bank.value.map((item) => item.token)
  if (exercise.type === 'match_pairs')
    return exercise.pairs.map((pair) => ({ a: pair.a, b: pairsPicked.value[pair.a] }))
  return answer.value
}

async function submit() {
  const exercise = current.value
  busy.value = true
  try {
    result.value = await api.post('/api/exercises/check', {
      exercise_ref: `${lesson.value.id}:${exercise.id}`,
      answer: answerPayload(exercise),
    })
    if (!result.value.passed) mistakes.value += 1
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

async function submitSpeech(blob) {
  busy.value = true
  try {
    report.value = await api.upload('/api/attempts', blob, {
      exercise_ref: `${lesson.value.id}:${current.value.id}`,
    })
    if (report.value.speak) {
      result.value = { passed: report.value.speak.passed, correct_display: current.value.text }
      if (!report.value.speak.passed && !report.value.speak.unsure_only) mistakes.value += 1
    }
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

async function next() {
  const exercise = queue.value.shift()
  if (!result.value?.passed) queue.value.push(exercise)
  reset()
  if (!queue.value.length) await complete()
}

async function complete() {
  stage.value = 'done'
  finish.value = await api.post(`/api/lessons/${lesson.value.id}/complete`, {
    mistakes: mistakes.value,
  })
}
</script>

<template>
  <div>
    <div v-if="error" class="status err">{{ error }}</div>
    <div v-else-if="!lesson" class="muted">Загружаю урок…</div>

    <template v-else-if="stage === 'note'">
      <h1>{{ lesson.title }}</h1>
      <p class="lead">{{ lesson.grammar_goal }}<span v-if="lesson.unverified" class="tag">черновик, не вычитан</span></p>
      <div class="card note" v-html="lesson.note_html"></div>
      <h3>Словарь урока</h3>
      <div class="card">
        <div v-for="word in lesson.vocab" :key="word.word" class="spread vocab-row">
          <div>
            <b class="hy">{{ word.word }}</b> — {{ word.translation }}
            <div class="muted">{{ word.ipa }}<span v-if="word.example" class="hy"> · {{ word.example }}</span></div>
          </div>
          <button v-if="word.audio_ref" @click="speakExample(word.audio_ref)">▶</button>
        </div>
      </div>
      <button class="primary wide" @click="startExercises">К упражнениям ({{ lesson.exercises.length }})</button>
    </template>

    <template v-else-if="stage === 'exercises' && current">
      <p class="muted">Осталось упражнений: {{ queue.length }} · ошибок: {{ mistakes }}</p>

      <div class="card">
        <p v-if="current.prompt"><b>{{ current.prompt }}</b></p>
        <p v-if="current.prompt_l1"><b>{{ current.prompt_l1 }}</b></p>

        <template v-if="current.type === 'choice'">
          <button
            v-for="(option, index) in current.options"
            :key="index"
            class="wide option"
            :class="{ picked: picked === index }"
            @click="picked = index"
          >
            {{ option }}
          </button>
        </template>

        <template v-else-if="current.type === 'word_bank'">
          <p class="hy built">{{ bank.map((item) => item.token).join(' ') || '…' }}</p>
          <div class="row">
            <button
              v-for="(token, index) in current.tokens"
              :key="index"
              class="hy"
              @click="toggleToken(token, index)"
            >
              {{ token }}
            </button>
          </div>
        </template>

        <template v-else-if="current.type === 'match_pairs'">
          <div v-for="pair in current.pairs" :key="pair.a" class="spread vocab-row">
            <b class="hy">{{ pair.a }}</b>
            <select v-model="pairsPicked[pair.a]">
              <option :value="undefined">—</option>
              <option v-for="option in current.options" :key="option" :value="option">
                {{ option }}
              </option>
            </select>
          </div>
        </template>

        <template v-else-if="current.type === 'speak'">
          <p class="hy phrase">{{ current.text }}</p>
          <div class="row">
            <Recorder label="Произнести" :busy="busy" @recorded="submitSpeech" @error="error = $event" />
            <button v-if="current.audio_ref" @click="speakExample(current.audio_ref)">Эталон</button>
          </div>
          <Analysis v-if="report" :report="report" :reference-ref="current.audio_ref" />
        </template>

        <template v-else>
          <p v-if="current.sentence" class="hy phrase">{{ current.sentence.replace('{gap}', '…') }}</p>
          <div v-if="current.type === 'listen_type'" class="row">
            <button @click="speakExample(current.audio_ref)">▶ Прослушать</button>
            <button @click="speakExample(current.audio_ref, 0.7)">▶ Медленно</button>
          </div>
          <input v-model="answer" type="text" class="hy" placeholder="Ответ" />
          <Keyboard v-model="answer" />
          <p v-if="current.hint" class="muted">Подсказка: {{ current.hint }}</p>
        </template>

        <div v-if="result" :class="['status', result.passed ? 'ok' : 'err']">
          <template v-if="result.passed">Верно.</template>
          <template v-else>
            Неверно. Правильно: <b class="hy">{{ result.correct_display }}</b>
            <div v-if="result.explain">{{ result.explain }}</div>
          </template>
        </div>

        <div class="row" style="margin-top: 12px">
          <button
            v-if="!result && current.type !== 'speak'"
            class="primary"
            :disabled="busy"
            @click="submit"
          >
            Проверить
          </button>
          <button v-if="result" class="primary" @click="next">Дальше</button>
        </div>
      </div>
    </template>

    <template v-else-if="stage === 'done'">
      <h1>Урок пройден</h1>
      <div class="card">
        <p>Ошибок за урок: {{ mistakes }}</p>
        <p v-if="finish">Карточек добавлено в повторения: {{ finish.cards_created }}</p>
        <div class="row">
          <button v-if="finish?.next_lesson" class="primary" @click="router.push(`/lesson/${finish.next_lesson}`)">
            Следующий урок
          </button>
          <button @click="router.push('/')">На главную</button>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.vocab-row { padding: 6px 0; border-bottom: 1px solid var(--line); }
.option { text-align: left; margin-bottom: 6px; }
.option.picked { border-color: var(--accent); background: var(--accent-soft); }
.phrase { font-size: 26px; color: var(--ink); }
.built { min-height: 34px; font-size: 22px; }
select { font: inherit; padding: 6px; border-radius: 8px; border: 1px solid var(--line); }
</style>
