<script setup>
import { ref, onMounted } from 'vue'
import { api } from './api'

const health = ref(null)
onMounted(async () => {
  try {
    health.value = await api.get('/api/health')
  } catch (e) {
    health.value = { error: e.message }
  }
})
</script>

<template>
  <div class="app">
    <nav class="top">
      <router-link to="/">Сегодня</router-link>
      <router-link to="/course">Курс</router-link>
      <router-link to="/words">Слова</router-link>
      <router-link to="/hearing">Слух</router-link>
      <router-link to="/phrase">Фраза</router-link>
      <router-link to="/dialogue">Разговор</router-link>
      <router-link to="/progress">Прогресс</router-link>
    </nav>
    <router-view />
    <p v-if="health && health.thresholds === 'default'" class="muted" style="margin-top: 40px">
      Пороги распознавания не откалиброваны: разбор работает на умолчаниях пакета.
      Запустите <code>scripts/calibrate.py</code>, иначе вердикты о произношении
      считать нельзя.
    </p>
  </div>
</template>
