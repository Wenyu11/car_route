<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { Plus, Minus, Scan, Layers } from '@lucide/vue'

const props = defineProps({ row: Object, frame: Number, compare: Object })
const emit = defineEmits(['seek'])
const canvas = ref()
const box = ref({ width: 680, height: 420 })
const zoom = ref(1)
const offset = ref([0, 0])
const menu = ref(false)
const layers = ref({ cones: true, center: true, vehicle: true, grid: true })
const names = { cones: '锥桶', center: '直角中心线', vehicle: '车身轮廓', grid: '米制网格' }
let observer, drag
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    box.value = entry.contentRect
  })
  observer.observe(canvas.value)
})
onUnmounted(() => observer.disconnect())
const sign = computed(() => Math.sign(props.row.exit))
const bounds = computed(() => {
  const { entry, half, exit, length } = props.row
  const pad = length / 2
  const left = -entry - pad,
    right = half + 0.6
  const bottom = Math.min(-half - 0.6, exit < 0 ? exit - 1 : 0)
  const top = Math.max(half + 0.6, exit > 0 ? exit + 1 : 0)
  const scale =
    Math.min((box.value.width - 90) / (right - left), (box.value.height - 64) / (top - bottom)) * zoom.value
  return {
    scale: Math.max(1, scale),
    x: box.value.width / 2 - ((left + right) / 2) * scale + offset.value[0],
    y: box.value.height / 2 + ((top + bottom) / 2) * scale + offset.value[1],
  }
})
const X = (x) => bounds.value.x + x * bounds.value.scale
const Y = (y) => bounds.value.y - y * bounds.value.scale
function ticks(n, origin) {
  const s = bounds.value.scale
  return Array.from({ length: Math.ceil(n / s) + 1 }, (_, i) => i - Math.floor(origin / s))
}
const xticks = computed(() => ticks(box.value.width, bounds.value.x))
const yticks = computed(() => ticks(box.value.height, bounds.value.y).map((t) => -t))
const pose = computed(() => props.row.poses[props.frame])
const near = computed(() => {
  const gap = props.row.gaps?.[props.frame]
  if (gap == null || gap > 0.1) return []
  const [x, y, yaw] = pose.value
  const c = Math.cos(yaw),
    s = Math.sin(yaw)
  return props.row.cones.filter(([cx, cy]) => {
    const dx = Math.abs((cx - x) * c + (cy - y) * s) - props.row.length / 2
    const dy = Math.abs((cy - y) * c - (cx - x) * s) - props.row.width / 2
    return Math.hypot(Math.max(0, dx), Math.max(0, dy)) <= props.row.cone_radius + 0.10001
  })
})
const end = computed(() => props.row.poses.at(-1))
const points = (rows) => rows.map(([x, y]) => X(x) + ',' + Y(y)).join(' ')
const poly = (d) =>
  points([
    [-props.row.entry, d],
    [-sign.value * d, d],
    [-sign.value * d, props.row.exit],
  ])
function reset() {
  zoom.value = 1
  offset.value = [0, 0]
}
function scale(factor) {
  zoom.value = Math.min(3, Math.max(0.7, zoom.value * factor))
}
function start(e) {
  e.currentTarget.setPointerCapture(e.pointerId)
  drag = { x: e.clientX, y: e.clientY, base: offset.value }
}
function move(e) {
  if (drag) offset.value = [drag.base[0] + e.clientX - drag.x, drag.base[1] + e.clientY - drag.y]
}
function finish(e) {
  if (drag && Math.hypot(drag.x - e.clientX, drag.y - e.clientY) < 4) {
    const r = canvas.value.getBoundingClientRect()
    let best = 30
    props.row.poses.forEach(([x, y], i) => {
      const d = Math.hypot(X(x) + r.left - e.clientX, Y(y) + r.top - e.clientY)
      if (d < best) {
        best = d
        emit('seek', i)
      }
    })
  }
  drag = null
}
</script>

<template>
  <div class="map" ref="canvas">
    <svg
      width="100%"
      height="100%"
      @pointerdown="start"
      @pointermove="move"
      @pointerup="finish"
      @pointercancel="drag = null"
      aria-label="等比例直角走廊和车辆轨迹"
    >
      <defs>
        <linearGradient id="body" x2="0" y2="1">
          <stop stop-color="#199f9b" />
          <stop offset=".5" stop-color="#097975" />
          <stop offset="1" stop-color="#02524e" />
        </linearGradient>
        <g id="cone">
          <circle r="5" fill="#c56218" opacity=".18" cy="1.4" />
          <circle r="4.6" fill="#ff903b" stroke="#e47722" stroke-width=".6" />
          <circle r="2.7" fill="white" />
          <circle r="1.45" fill="#f28a29" />
        </g>
      </defs>
      <g v-if="layers.grid" fill="#8595a6" font-size="10" text-anchor="middle">
        <g v-for="i of xticks" :key="'x' + i">
          <line :x1="X(i)" :x2="X(i)" y2="100%" :stroke="i % 2 ? '#edf1f4' : '#e3eaf0'" />
          <text v-if="!(i % 2)" :x="X(i)" :y="box.height - 10">{{ i }}</text>
        </g>
        <g v-for="i of yticks" :key="'y' + i">
          <line :y1="Y(i)" :y2="Y(i)" x2="100%" :stroke="i % 2 ? '#edf1f4' : '#e3eaf0'" />
          <text v-if="!(i % 2) && Y(i) < box.height - 24" x="15" :y="Y(i) + 3">{{ i }}</text>
        </g>
      </g>
      <g fill="none">
        <polyline
          :points="poly(0)"
          stroke="#e3ebf1"
          stroke-opacity=".7"
          :stroke-width="row.half * 2 * bounds.scale"
        />
        <polyline
          v-for="d of [-row.half, row.half]"
          :key="d"
          :points="poly(d)"
          stroke="#abb9c6"
          stroke-width="1.4"
        />
        <polyline
          v-if="layers.center"
          :points="poly(0)"
          stroke="#8494a5"
          stroke-width="1.6"
          stroke-dasharray="7 6"
        />
        <polyline
          v-if="compare"
          :points="points(compare.poses)"
          stroke="#8557d6"
          stroke-width="3"
          stroke-dasharray="6 4"
        />
        <polyline
          :points="points(row.poses)"
          stroke="#0b9d91"
          stroke-opacity=".44"
          stroke-width="4"
          stroke-linejoin="round"
        />
        <polyline
          :points="points(row.poses.slice(0, frame + 1))"
          stroke="#008e81"
          stroke-width="4"
          stroke-linejoin="round"
        />
      </g>
      <g v-if="layers.cones">
        <circle
          v-for="([x, y], i) of near"
          :key="'risk' + i"
          :cx="X(x)"
          :cy="Y(y)"
          :r="row.cone_radius * bounds.scale"
          fill="#ef685e"
          fill-opacity=".26"
          stroke="#e35040"
          stroke-width="1.6"
        />
        <use v-for="([x, y], i) of row.cones" :key="i" href="#cone" :x="X(x)" :y="Y(y)" />
      </g>
      <g :transform="'translate(' + X(row.poses[0][0]) + ' ' + Y(row.poses[0][1]) + ')'">
        <circle r="6" fill="white" stroke="#008e81" stroke-width="3" />
        <text y="-14" text-anchor="middle" fill="#08786d" font-size="11" font-weight="600">起点</text>
      </g>
      <g
        :transform="'translate(' + X(end[0]) + ' ' + Y(end[1]) + ')'"
        :fill="row.success ? '#08786d' : '#d45141'"
      >
        <circle r="6.5" stroke="white" stroke-width="2" />
        <text x="12" y="4" font-size="11" font-weight="600">{{ row.success ? '终点' : '终止' }}</text>
      </g>
      <g
        :transform="
          'translate(' + X(pose[0]) + ' ' + Y(pose[1]) + ') rotate(' + (-pose[2] * 180) / Math.PI + ')'
        "
      >
        <svg
          v-if="layers.vehicle"
          :x="(-row.length * bounds.scale) / 2"
          :y="(-row.width * bounds.scale) / 2"
          :width="row.length * bounds.scale"
          :height="row.width * bounds.scale"
          viewBox="0 0 120 54"
          preserveAspectRatio="none"
        >
          <rect
            x="1"
            y="1"
            width="118"
            height="52"
            rx="6"
            fill="#048577"
            fill-opacity=".08"
            stroke="#078675"
            stroke-dasharray="4 3"
          />
          <path
            d="M10 4 Q3 5 3 14 V40 Q3 50 12 50 H101 Q117 50 117 37 V17 Q117 4 101 4Z"
            fill="url(#body)"
            stroke="#005a51"
            stroke-width="1.6"
          />
          <path
            d="M18 12 L34 7 H74 L94 11 Q99 27 94 43 L74 47 H34 L18 42 Q14 27 18 12"
            fill="#123544"
            stroke="#4dbba9"
          />
          <path d="M32 12 H75 Q81 27 75 42 H32 Q28 27 32 12" fill="#118b82" stroke="#51bbac" />
          <path d="M80 11 L91 14 Q95 27 91 40 L80 43 Q85 27 80 11" fill="#59828c" />
          <path d="M9 10 L9 19 M9 35 L9 44" stroke="#ff8372" stroke-width="3" />
          <path d="M108 9 L113 17 M108 45 L113 37" stroke="#d8fcff" stroke-width="3" />
          <path d="M49 20 L62 27 L49 34" fill="none" stroke="white" stroke-width="3" />
        </svg>
        <path v-else d="M11 0L-7 -7L-4 0L-7 7Z" fill="#087f75" stroke="white" stroke-width="2" />
      </g>
    </svg>
    <div class="map-controls">
      <button title="图层" aria-label="图层" @click="menu = !menu"><Layers /></button>
      <button title="放大" @click="scale(1.2)"><Plus /></button>
      <button title="缩小" @click="scale(1 / 1.2)"><Minus /></button>
      <button title="恢复视图" @click="reset"><Scan /></button>
    </div>
    <div v-if="menu" class="floating layers">
      <label v-for="(name, k) in names" :key="k"
        ><input type="checkbox" v-model="layers[k]" />{{ name }}</label
      >
    </div>
    <div class="map-legend">
      <span><i class="line"></i>车辆轨迹</span>
      <span v-if="layers.center"><i class="line dash"></i>中心线</span>
      <span v-if="layers.cones"><i class="cone"></i>锥桶</span>
      <span v-if="compare"><i class="line cmp"></i>对照轨迹</span>
      <span v-if="layers.cones && near.length" style="color: #c2463f">净距 ≤ 0.1 m</span>
    </div>
    <div class="scale">单位 m</div>
  </div>
</template>
