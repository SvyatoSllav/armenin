<script setup>
// Шкала трёх зон VOT (F3.3). Единственное объективное число в интерфейсе —
// миллисекунды; процентов здесь нет по D-11.
import { computed } from 'vue'

const props = defineProps({ vot: { type: Object, required: true } })

const zones = computed(() => props.vot.zones)
const span = computed(() => {
  if (!zones.value) return { min: -100, max: 120 }
  return { min: -100, max: Math.max(120, zones.value.aspirated_min + 60) }
})
const position = computed(() => {
  const { min, max } = span.value
  const clamped = Math.min(max, Math.max(min, props.vot.value_ms))
  return ((clamped - min) / (max - min)) * 100
})
function pct(ms) {
  const { min, max } = span.value
  return ((ms - min) / (max - min)) * 100
}
</script>

<template>
  <div class="vot">
    <div class="bar">
      <template v-if="zones">
        <div class="zone voiced" :style="{ width: pct(zones.voiced_max) + '%' }">звонкий</div>
        <div
          class="zone plain"
          :style="{ width: pct(zones.plain_max) - pct(zones.voiced_max) + '%' }"
        >
          без придыхания
        </div>
        <div class="zone asp" :style="{ width: 100 - pct(zones.plain_max) + '%' }">
          с придыханием
        </div>
      </template>
      <div v-else class="zone plain" style="width: 100%">зоны не откалиброваны</div>
      <div class="marker" :style="{ left: position + '%' }"></div>
    </div>
    <div class="value">{{ Math.round(vot.value_ms) }} мс<span v-if="vot.zone"> · {{ vot.zone }}</span></div>
  </div>
</template>

<style scoped>
.vot { margin: 10px 0; }
.bar {
  position: relative; display: flex; height: 26px; border-radius: 6px;
  overflow: hidden; border: 1px solid var(--line);
}
.zone { font-size: 11px; color: #fff; display: flex; align-items: center;
  justify-content: center; white-space: nowrap; overflow: hidden; }
.voiced { background: #4a6fa5; }
.plain { background: #7d8c9a; }
.asp { background: #125e7a; }
.marker { position: absolute; top: -3px; bottom: -3px; width: 3px; background: #16202a; }
.value { font-size: 13px; color: var(--ink-2); margin-top: 4px; }
</style>
