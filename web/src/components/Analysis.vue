<script setup>
// Экран разбора (F3.5): подсветка по спанам букв, карточки ошибок с инструкцией
// из карты контрастов, шкала VOT, сравнительное прослушивание, agree/disagree.
import { computed, ref } from 'vue'
import { api, audioUrl, playSequence } from '../api'
import VotScale from './VotScale.vue'

const props = defineProps({
  report: { type: Object, required: true },
  referenceRef: { type: String, default: null },
})

const feedback = ref({})

// Символы подсвечиваются ровно по char_start..char_end, а не словом целиком.
const marks = computed(() => {
  const text = props.report.target_text || ''
  const levels = new Array(text.length).fill(null)
  for (const verdict of props.report.verdicts) {
    if (verdict.status === 'correct') continue
    for (let i = verdict.char_start; i < verdict.char_end && i < text.length; i += 1) {
      if (verdict.status === 'unsure' && levels[i]) continue
      levels[i] = verdict.status
    }
  }
  return Array.from(text).map((char, index) => ({ char, status: levels[index] }))
})

const problems = computed(() =>
  props.report.verdicts.filter((v) => v.status === 'substituted' || v.status === 'missing')
)

const canPlayFragment = computed(() => props.report.alignment === 'ok')

function playPair(verdict) {
  const from = Math.max(0, (verdict.t_start_ms ?? 0) - 80)
  const to = (verdict.t_end_ms ?? 0) + 80
  const urls = [audioUrl.attempt(props.report.attempt_id, from, to)]
  if (props.referenceRef) urls.push(audioUrl.reference(props.referenceRef))
  playSequence(urls)
}

async function disagree(verdict) {
  await api.post(`/api/verdicts/${props.report.attempt_id}/${verdict.idx}/feedback`, {
    feedback: 'disagree',
  })
  feedback.value[verdict.idx] = true
}
</script>

<template>
  <div>
    <div v-if="report.quality !== 'ok'" class="status err">
      Запись не разобрана: {{ report.quality_reason || report.quality }}. Попробуйте ещё раз.
    </div>

    <template v-else>
      <p class="hy phrase">
        <span
          v-for="(mark, index) in marks"
          :key="index"
          :class="['ch', mark.status ? 'm-' + mark.status : '']"
          >{{ mark.char }}</span
        >
      </p>

      <p class="muted">
        Верно {{ report.summary.seen - report.summary.wrong }} из {{ report.summary.seen }} звуков<span
          v-if="report.summary.unsure"
        >
          · {{ report.summary.unsure }} без оценки</span
        >
      </p>

      <div v-if="report.speak" :class="['status', report.speak.passed ? 'ok' : 'warn']">
        <template v-if="report.speak.passed">Зачтено.</template>
        <template v-else-if="report.speak.unsure_only">
          Не удалось оценить уверенно — повторите, штрафа нет.
        </template>
        <template v-else>
          Ещё не зачтено: нужно верно произнести большую часть звуков<span
            v-if="report.speak.failed_contrasts.length"
          >
            и не путать {{ report.speak.failed_contrasts.join(', ') }}</span
          >.
        </template>
      </div>

      <div v-if="report.alignment === 'failed'" class="muted">
        Выравниватель не отработал: подсветка и разбор доступны, прослушивание
        фрагментов — нет.
      </div>

      <div v-for="verdict in problems" :key="verdict.idx" class="card problem">
        <div class="spread">
          <div>
            <b class="hy">{{ verdict.target }}</b>
            <span v-if="verdict.heard"> → прозвучало <b class="hy">{{ verdict.heard }}</b></span>
            <span v-else> → звук пропущен</span>
          </div>
          <div class="row">
            <button v-if="canPlayFragment && verdict.t_start_ms !== null" @click="playPair(verdict)">
              Сравнить с эталоном
            </button>
            <button v-if="!feedback[verdict.idx]" @click="disagree(verdict)">
              Замечание неверно
            </button>
            <span v-else class="muted">учтено</span>
          </div>
        </div>
        <p v-if="verdict.card" class="instruction">{{ verdict.card.instruction }}</p>
        <VotScale v-if="verdict.vot" :vot="verdict.vot" />
        <p v-if="verdict.card && verdict.card.pairs.length" class="muted">
          Минимальные пары:
          <span v-for="pair in verdict.card.pairs" :key="pair.a" class="pair">
            <b class="hy">{{ pair.a }}</b> — <b class="hy">{{ pair.b }}</b>
          </span>
        </p>
      </div>
    </template>
  </div>
</template>

<style scoped>
.phrase { font-size: 30px; line-height: 1.5; margin: 6px 0; }
.ch { border-bottom: 3px solid transparent; }
.m-substituted { border-bottom-color: var(--error); }
.m-missing { border-bottom-color: var(--error); border-bottom-style: dashed; }
.m-unsure { border-bottom: 2px dotted var(--ink-3); }
.problem { border-left: 3px solid var(--error); }
.instruction { margin: 8px 0 0; }
.pair { margin-right: 10px; }
</style>
