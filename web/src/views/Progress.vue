<script setup>
// Прогресс (L1): доли и миллисекунды, без дробных процентов (D-11).
import { ref, onMounted } from 'vue'
import { api } from '../api'

const data = ref(null)
const error = ref(null)

onMounted(async () => {
  try {
    data.value = await api.get('/api/progress?window=30d')
  } catch (e) {
    error.value = e.message
  }
})
</script>

<template>
  <div>
    <h1>Прогресс</h1>
    <div v-if="error" class="status err">{{ error }}</div>
    <div v-else-if="!data" class="muted">Загружаю…</div>

    <template v-else>
      <div class="card">
        <div class="spread">
          <div><b>{{ data.lessons.done }}</b> <span class="muted">уроков пройдено</span></div>
          <div><b>{{ data.vocabulary.started }}</b> <span class="muted">слов в работе</span></div>
          <div><b>{{ data.vocabulary.learned }}</b> <span class="muted">закреплено</span></div>
        </div>
      </div>

      <h2>Звуки за {{ data.window_days }} дней</h2>
      <div class="card">
        <p v-if="!data.phonemes.length" class="muted">Записей пока нет.</p>
        <table v-else>
          <thead>
            <tr><th>Звук</th><th>Контраст</th><th>Верно</th><th>VOT</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in data.phonemes" :key="row.phoneme + row.contrast_id">
              <td class="hy">{{ row.phoneme }}</td>
              <td class="muted">{{ row.contrast_id || '—' }}</td>
              <td>{{ row.seen - row.wrong }} из {{ row.seen }}</td>
              <td>{{ row.mean_vot !== null ? row.mean_vot + ' мс' : '—' }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2>Слух</h2>
      <div class="card">
        <table>
          <thead><tr><th>Контраст</th><th>Верно</th><th>Статус</th></tr></thead>
          <tbody>
            <tr v-for="row in data.abx" :key="row.contrast_id">
              <td>{{ row.contrast_id }}</td>
              <td>{{ row.correct }} из {{ row.trials }}</td>
              <td>
                <span v-if="row.unlocked" class="tag ok">открыт</span>
                <span v-else class="muted">тренируется</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </div>
</template>
