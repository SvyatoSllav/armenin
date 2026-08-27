<script setup>
// Сессия повторения (F2.3): вид назначает сервер, здесь — только показ.
import { ref, computed, onMounted } from 'vue'
import { api, audioUrl, play } from '../api'
import Keyboard from '../components/Keyboard.vue'
import Recorder from '../components/Recorder.vue'
import Analysis from '../components/Analysis.vue'

const queue = ref([])
const message = ref(null)
const nextDue = ref(null)
const answer = ref('')
const revealed = ref(false)
const correct = ref(null)
const report = ref(null)
const busy = ref(false)
const error = ref(null)
const done = ref(0)

const task = computed(() => queue.value[0] || null)

onMounted(load)

async function load() {
  try {
    const data = await api.get('/api/vocab/queue')
    queue.value = data.tasks
    message.value = data.message
    nextDue.value = data.next_due
  } catch (e) {
    error.value = e.message
  }
}

function reset() {
  answer.value = ''
  revealed.value = false
  correct.value = null
  report.value = null
  repeatNeeded.value = false
  firstAttempt.value = null
}

function listen(rate = 1) {
  if (task.value.audio_ref) play(audioUrl.content(task.value.audio_ref), rate)
}

function reveal(option = null) {
  if (option !== null) {
    correct.value =
      task.value.kind === 'recognize' ? option === task.value.translation : option === task.value.word
  } else if (task.value.kind === 'produce') {
    correct.value = answer.value.trim() === task.value.word
  }
  revealed.value = true
}

async function rate(rating) {
  busy.value = true
  try {
    await api.post('/api/vocab/review', {
      card_id: task.value.card_id,
      rating,
      kind: task.value.kind,
    })
    queue.value.shift()
    done.value += 1
    reset()
    if (!queue.value.length) await load()
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

const repeatNeeded = ref(false)
const firstAttempt = ref(null)

async function submitSpeech(blob) {
  busy.value = true
  try {
    // ОПТ-12: если сервер просит вторую попытку, вердикты усредняются по двум.
    report.value = await api.upload('/api/attempts', blob, {
      card_id: task.value.card_id,
      previous_attempt_id: firstAttempt.value,
    })
    repeatNeeded.value = !!report.value.repeat_needed
    firstAttempt.value = repeatNeeded.value ? report.value.attempt_id : null
    revealed.value = !repeatNeeded.value
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

async function acceptSpeech() {
  busy.value = true
  try {
    await api.post('/api/vocab/review', {
      card_id: task.value.card_id,
      attempt_id: report.value.attempt_id,
      kind: 'speak',
    })
    queue.value.shift()
    done.value += 1
    reset()
    if (!queue.value.length) await load()
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div>
    <h1>Слова</h1>
    <div v-if="error" class="status err">{{ error }}</div>

    <div v-if="!task" class="card">
      <p>{{ message || 'На сегодня всё.' }}</p>
      <p v-if="nextDue" class="muted">Ближайшее повторение: {{ new Date(nextDue).toLocaleString('ru') }}</p>
      <p v-if="done" class="muted">Повторено за сессию: {{ done }}</p>
    </div>

    <template v-else>
      <p class="muted">Осталось: {{ queue.length }} · повторено: {{ done }}</p>
      <div v-if="task.reason" class="status warn">{{ task.reason }}</div>

      <div class="card">
        <template v-if="task.kind === 'recognize'">
          <p class="hy word">{{ task.word }}</p>
          <div v-if="!revealed">
            <button v-for="option in task.options" :key="option" class="wide option" @click="reveal(option)">
              {{ option }}
            </button>
          </div>
        </template>

        <template v-else-if="task.kind === 'produce'">
          <p class="word">{{ task.translation }}</p>
          <input v-if="!revealed" v-model="answer" type="text" class="hy" placeholder="Напишите слово" />
          <Keyboard v-if="!revealed" v-model="answer" />
          <button v-if="!revealed" class="primary" style="margin-top: 10px" @click="reveal()">
            Проверить
          </button>
        </template>

        <template v-else-if="task.kind === 'listen'">
          <div class="row">
            <button @click="listen()">▶ Прослушать</button>
            <button @click="listen(0.7)">▶ Медленно</button>
          </div>
          <div v-if="!revealed" style="margin-top: 10px">
            <button v-for="option in task.options" :key="option" class="wide option hy" @click="reveal(option)">
              {{ option }}
            </button>
          </div>
        </template>

        <template v-else>
          <p class="word">{{ task.translation }}</p>
          <p class="hy word">{{ task.word }}</p>
          <Recorder
            :label="repeatNeeded ? 'Сказать ещё раз' : 'Произнести'"
            :busy="busy"
            @recorded="submitSpeech"
            @error="error = $event"
          />
          <p v-if="repeatNeeded" class="muted">
            Скажите слово ещё раз — замечание засчитывается только если повторится.
          </p>
          <Analysis v-if="report && !repeatNeeded" :report="report" :reference-ref="task.audio_ref" />
        </template>

        <template v-if="revealed">
          <div v-if="task.kind !== 'speak'" :class="['status', correct === null ? 'warn' : correct ? 'ok' : 'err']">
            <b class="hy">{{ task.word }}</b> — {{ task.translation }}
            <div v-if="task.example" class="hy muted">{{ task.example }}</div>
          </div>

          <div v-if="task.kind === 'speak'" class="row">
            <button class="primary" :disabled="busy" @click="acceptSpeech">Дальше</button>
          </div>
          <div v-else class="row">
            <button :disabled="busy" @click="rate('again')">Не вспомнил</button>
            <button :disabled="busy" @click="rate('hard')">С трудом</button>
            <button class="primary" :disabled="busy" @click="rate('good')">Помню</button>
          </div>
        </template>
      </div>
    </template>
  </div>
</template>

<style scoped>
.word { font-size: 30px; color: var(--ink); margin: 6px 0 14px; }
.option { text-align: left; margin-bottom: 6px; }
</style>
