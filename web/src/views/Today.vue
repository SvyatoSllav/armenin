<script setup>
// Экран «Сегодня» (F1.4): план собирает сервер, здесь только проведение по шагам.
import { ref, onMounted, computed } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api'

const plan = ref(null)
const error = ref(null)
const router = useRouter()

const routes = {
  vocab: () => ({ name: 'words' }),
  lesson: (step) => ({ name: 'lesson', params: { id: step.ref } }),
  abx: (step) => ({ name: 'hearing', query: { contrast: step.ref } }),
  dialogue: () => ({ name: 'dialogue' }),
}

onMounted(async () => {
  try {
    plan.value = await api.get('/api/today')
  } catch (e) {
    error.value = e.message
  }
})

const empty = computed(() => plan.value && plan.value.steps.length === 0)

function start() {
  const first = plan.value.steps[0]
  sessionStorage.setItem('today-steps', JSON.stringify(plan.value.steps.slice(1)))
  router.push(routes[first.kind](first))
}
</script>

<template>
  <div>
    <h1>Сегодня</h1>
    <p class="lead">Занятие собирается само — одна кнопка вместо выбора.</p>

    <div v-if="error" class="status err">{{ error }}</div>
    <div v-else-if="!plan" class="muted">Загружаю план…</div>
    <div v-else-if="empty" class="card">На сегодня всё сделано.</div>
    <template v-else>
      <div v-for="(step, index) in plan.steps" :key="index" class="card spread">
        <div>
          <b>{{ step.title }}</b>
          <div class="muted">{{ step.detail }}</div>
        </div>
        <router-link :to="routes[step.kind](step)">
          <button>Открыть</button>
        </router-link>
      </div>
      <button class="primary wide" @click="start">Начать занятие</button>
    </template>
  </div>
</template>
