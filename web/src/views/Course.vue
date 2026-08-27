<script setup>
// Карта курса (F1.1-С2): линейный порядок, закрытые уроки недоступны.
import { ref, onMounted } from 'vue'
import { api } from '../api'

const course = ref(null)
const error = ref(null)

onMounted(async () => {
  try {
    course.value = await api.get('/api/course')
  } catch (e) {
    error.value = e.message
  }
})
</script>

<template>
  <div>
    <h1>Курс</h1>
    <div v-if="error" class="status err">{{ error }}</div>
    <div v-else-if="!course" class="muted">Загружаю…</div>
    <template v-else>
      <div v-for="unit in course.units" :key="unit.id" class="card">
        <div class="spread">
          <h3 style="margin: 0">{{ unit.title }}</h3>
          <span class="muted">{{ unit.done }} из {{ unit.total }}</span>
        </div>
        <ul class="can-do muted">
          <li v-for="text in unit.can_do" :key="text">{{ text }}</li>
        </ul>
        <p v-if="!unit.lessons.length" class="muted">Юнит в работе — уроки ещё не написаны.</p>
        <div v-for="lesson in unit.lessons" :key="lesson.id" class="lesson spread">
          <div>
            <span :class="{ locked: lesson.status === 'locked' }">{{ lesson.title }}</span>
            <span v-if="lesson.status === 'done'" class="tag ok">пройден</span>
            <div class="muted">{{ lesson.grammar_goal }}</div>
          </div>
          <router-link v-if="lesson.status !== 'locked'" :to="`/lesson/${lesson.id}`">
            <button>{{ lesson.status === 'done' ? 'Повторить' : 'Начать' }}</button>
          </router-link>
          <span v-else class="muted">закрыт</span>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.lesson { padding: 10px 0; border-top: 1px solid var(--line); }
.locked { color: var(--ink-3); }
.can-do { margin: 4px 0 10px; padding-left: 18px; font-size: 14px; }
</style>
