<script setup>
import { computed } from 'vue'
const props = defineProps({ title: String, series: Array, unit: { type: String, default: '' } })
const colors = ['#087d70', '#325fcc', '#d46718', '#9a50a1']
const values = computed(() => props.series.flatMap((s) => s.values).filter(Number.isFinite))
const low = computed(() => Math.min(0, ...values.value)),
  high = computed(() => Math.max(0, ...values.value))
function points(v) {
  return v
    .map((y, i) =>
      [
        45 + (340 * i) / Math.max(1, v.length - 1),
        106 - (92 * (y - low.value)) / (high.value - low.value || 1),
      ].join(','),
    )
    .join(' ')
}
</script>
<template>
  <div class="signal" v-if="values.length">
    <b>{{ title }} {{ unit }}</b>
    <svg viewBox="0 0 400 124" role="img" :aria-label="title">
      <path d="M45 14H385 M45 60H385 M45 106H385" stroke="#d7e2ea" fill="none" />
      <g font-size="11" fill="#566a80">
        <text x="2" y="18">{{ high.toPrecision(3) }}</text>
        <text x="2" y="108">{{ low.toPrecision(3) }}</text>
      </g>
      <g v-for="(s, j) in series" :key="s.name">
        <polyline
          v-if="s.values.length > 1"
          :points="points(s.values)"
          fill="none"
          :stroke="colors[j]"
          stroke-width="1.8"
          :stroke-dasharray="j === 2 ? '5 3' : 'none'"
        />
        <circle
          v-else-if="s.values.length === 1"
          cx="45"
          :cy="points(s.values).split(',')[1]"
          r="3"
          :fill="colors[j]"
        />
      </g>
    </svg>
    <small v-for="(s, j) in series" :key="s.name" :style="{ color: colors[j] }"
      >{{ s.name }} {{ s.values.at(-1)?.toFixed(3) }}　</small
    >
  </div>
</template>
<style scoped>
.signal {
  background: #f6f9fc;
  border-radius: 10px;
  padding: 12px;
  min-width: 0;
}
.signal svg {
  display: block;
  width: 100%;
}
.signal b {
  font-size: 14px;
}
.signal small {
  display: inline;
  font-variant-numeric: tabular-nums;
}
</style>
