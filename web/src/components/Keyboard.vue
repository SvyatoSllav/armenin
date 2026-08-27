<script setup>
// Экранная клавиатура целевого алфавита (F1.3-С1). Физическая раскладка
// работает независимо — поле ввода обычное.
const props = defineProps({ modelValue: { type: String, default: '' } })
const emit = defineEmits(['update:modelValue'])

const rows = [
  'ա բ գ դ ե զ է ը թ ժ'.split(' '),
  'ի լ խ ծ կ հ ձ ղ ճ մ'.split(' '),
  'յ ն շ ո չ պ ջ ռ ս վ'.split(' '),
  'տ ր ց ու փ ք և օ ֆ'.split(' '),
]

function tap(letter) {
  emit('update:modelValue', props.modelValue + letter)
}
function space() {
  emit('update:modelValue', props.modelValue + ' ')
}
function backspace() {
  emit('update:modelValue', props.modelValue.slice(0, -1))
}
</script>

<template>
  <div class="kb">
    <div v-for="(row, index) in rows" :key="index" class="kb-row">
      <button v-for="letter in row" :key="letter" class="hy" @click="tap(letter)">
        {{ letter }}
      </button>
    </div>
    <div class="kb-row">
      <button @click="space()">пробел</button>
      <button @click="backspace()">⌫</button>
      <button class="hy" @click="tap('։')">։</button>
      <button class="hy" @click="tap('՞')">՞</button>
    </div>
  </div>
</template>

<style scoped>
.kb { margin-top: 10px; }
.kb-row { display: flex; gap: 4px; margin-bottom: 4px; flex-wrap: wrap; }
.kb-row button { padding: 7px 10px; min-width: 36px; font-size: 16px; }
</style>
