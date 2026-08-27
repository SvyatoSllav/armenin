import { createRouter, createWebHistory } from 'vue-router'
import Today from './views/Today.vue'
import Course from './views/Course.vue'
import Lesson from './views/Lesson.vue'
import Words from './views/Words.vue'
import Hearing from './views/Hearing.vue'
import Phrase from './views/Phrase.vue'
import Dialogue from './views/Dialogue.vue'
import Progress from './views/Progress.vue'

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: Today, name: 'today', meta: { title: 'Сегодня' } },
    { path: '/course', component: Course, name: 'course', meta: { title: 'Курс' } },
    { path: '/lesson/:id', component: Lesson, name: 'lesson', meta: { title: 'Урок' } },
    { path: '/words', component: Words, name: 'words', meta: { title: 'Слова' } },
    { path: '/hearing', component: Hearing, name: 'hearing', meta: { title: 'Слух' } },
    { path: '/phrase', component: Phrase, name: 'phrase', meta: { title: 'Фраза' } },
    { path: '/dialogue', component: Dialogue, name: 'dialogue', meta: { title: 'Разговор' } },
    { path: '/progress', component: Progress, name: 'progress', meta: { title: 'Прогресс' } },
  ],
})
