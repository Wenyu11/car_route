<script setup>
import { onMounted, onUnmounted, ref, watch, computed } from 'vue'
import { init, use } from 'echarts/core'
import { GridComponent, MarkLineComponent } from 'echarts/components'
import { LineChart } from 'echarts/charts'
import { CanvasRenderer } from 'echarts/renderers'
use([GridComponent, MarkLineComponent, LineChart, CanvasRenderer])

const props = defineProps({ row: Object, frame: Number })
const emit = defineEmits(['seek'])
const element = ref()
const signal = ref('actions')
const options = { actions: '转向指令', lateral: '绝对横偏 (m)', gaps: '车身净距 (m)', speed: '速度 (m/s)' }
let chart, observer
const values = computed(() => props.row[signal.value])
const label = computed(() => signal.value === 'actions' && props.row.targets)
const format = (n) => (n == null ? '—' : n.toFixed(3))
const cursor = () => ({
  silent: true,
  symbol: 'none',
  animation: false,
  label: { show: false },
  lineStyle: { color: '#0d7d75', width: 1.5, type: 'solid' },
  data: [{ xAxis: props.frame }],
})
function draw() {
  const indices = props.row.poses.map((_, i) => i + 1)
  chart.setOption(
    {
      animation: false,
      grid: { left: 48, right: 20, top: 10, bottom: 26 },
      xAxis: {
        type: 'category',
        data: indices,
        boundaryGap: false,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: '#81909f',
          fontSize: 10,
          interval: Math.max(0, Math.round(indices.length / 9) - 1),
        },
      },
      yAxis: {
        type: 'value',
        splitNumber: 3,
        axisLabel: { color: '#81909f', fontSize: 10 },
        splitLine: { lineStyle: { color: '#e8edf1', type: 'dashed' } },
      },
      series: [
        {
          type: 'line',
          data: values.value,
          showSymbol: false,
          markLine: cursor(),
          lineStyle: { color: '#009389', width: 2 },
          areaStyle: { color: '#38b5a5', opacity: 0.09 },
        },
        ...(label.value
          ? [
              {
                type: 'line',
                data: props.row.targets,
                showSymbol: false,
                lineStyle: { color: '#6273cf', width: 1.8, type: 'dashed' },
              },
            ]
          : []),
      ],
    },
    true,
  )
}
function seek(e) {
  const x = e.clientX - element.value.getBoundingClientRect().left
  const n = props.row.poses.length - 1
  emit('seek', Math.max(0, Math.min(n, Math.round(((x - 48) / (element.value.clientWidth - 68)) * n))))
}
onMounted(() => {
  chart = init(element.value)
  observer = new ResizeObserver(() => chart.resize())
  observer.observe(element.value)
  draw()
})
watch(
  () => props.row,
  () => {
    if (!values.value) signal.value = 'actions'
    draw()
  },
)
watch(signal, draw)
watch(
  () => props.frame,
  () => chart.setOption({ series: [{ markLine: cursor() }] }),
)
onUnmounted(() => {
  observer.disconnect()
  chart.dispose()
})
</script>

<template>
  <section class="card signals">
    <div class="row chart-header">
      <select v-model="signal" aria-label="曲线指标">
        <template v-for="(name, k) of options" :key="k">
          <option v-if="row[k]" :value="k">{{ name }}</option>
        </template>
      </select>
      <div class="row legend">
        <i class="line"></i>{{ signal === 'actions' ? '执行' : '当前' }} <b>{{ format(values[frame]) }}</b>
      </div>
      <div v-if="label" class="row legend">
        <i class="line expert"></i>专家标签 <b>{{ format(row.targets[frame]) }}</b>
      </div>
    </div>
    <div
      ref="element"
      class="chart"
      @pointerdown="seek"
      @pointermove="(e) => e.buttons === 1 && seek(e)"
    ></div>
  </section>
</template>
