<script setup>
import { computed, ref, onMounted, onUnmounted } from 'vue'
import { Play, Pause } from '@lucide/vue'
import SignalPlot from './SignalPlot.vue'
const props = defineProps({ data: Object })
const frames = computed(() => props.data.frames)
const vehicle = computed(() => props.data.vehicle)
const index = ref(Math.floor(frames.value.length * 0.45))
if (props.data.comparison && !frames.value[index.value].predicted_xy) {
  index.value = Math.max(
    0,
    frames.value.findIndex((f) => f.predicted_xy),
  )
}
const row = computed(() => frames.value[index.value])
const playing = ref(false)
let timer
onMounted(() => {
  timer = setInterval(() => {
    if (playing.value) index.value = (index.value + 1) % frames.value.length
  }, 100)
})
onUnmounted(() => clearInterval(timer))
const poses = computed(() => frames.value.map((f) => f.rear_pose_dr))
const wheels = computed(() => {
  const v = vehicle.value
  if (!v || !row.value?.wheel_deg) return []
  return [
    ['FL', '左前', v.wheelbase, -v.front_track / 2],
    ['FR', '右前', v.wheelbase, v.front_track / 2],
    ['RL', '左后', 0, -v.rear_track / 2],
    ['RR', '右后', 0, v.rear_track / 2],
  ].map(([id, name, x, y]) => ({ id, name, x, y, angle: row.value.wheel_deg[id] }))
})
const swept = computed(() => {
  if (!wheels.value.length) return []
  return poses.value.slice(0, index.value + 1).filter((_, i) => i % 3 === 0)
})
const bounds = computed(() => {
  const p = poses.value
  const xs = p.map((a) => a[0]),
    ys = p.map((a) => a[1])
  const minX = xs.reduce((a, b) => Math.min(a, b)),
    maxX = xs.reduce((a, b) => Math.max(a, b)),
    minY = ys.reduce((a, b) => Math.min(a, b)),
    maxY = ys.reduce((a, b) => Math.max(a, b))
  return {
    x: (maxX + minX) / 2,
    y: (maxY + minY) / 2,
    s: Math.min(670 / (maxX - minX + 9), 410 / (maxY - minY + 9)),
  }
})
const X = (x) => 360 + (x - bounds.value.x) * bounds.value.s,
  Y = (y) => 230 - (y - bounds.value.y) * bounds.value.s
const line = (points) => points.map(([x, y]) => X(x) + ',' + Y(y)).join(' ')
const future = computed(() =>
  frames.value
    .slice(index.value, index.value + 21)
    .filter((f) => f.ts_us - row.value.ts_us <= 2000000)
    .map((f) => f.rear_pose_dr),
)
const ids = ['FL', 'FR', 'RL', 'RR']
const series = computed(() =>
  ids.map((id, j) => {
    const req = frames.value.filter((f) => f.target_deg).map((f) => f.target_deg[id])
    const actual = frames.value.slice(0, req.length).map((f) => f.wheel_deg[id])
    const expert = props.data.reference?.target.slice(0, req.length).map((v) => v[j])
    return {
      req,
      actual,
      expert,
      id,
      curves: [
        { name: '请求', values: req },
        { name: '实际', values: actual },
        ...(expert ? [{ name: '专家', values: expert }] : []),
      ],
    }
  }),
)
const slopes = computed(() =>
  series.value.map((s) => ({ name: s.id, values: s.req.slice(1).map((v, i) => (v - s.req[i]) * 10) })),
)
const timing = (values) => {
  const moving = values.flatMap((v, i) => (Math.abs(v) > 1 ? [i] : []))
  return moving.length
    ? (moving[0] / 10).toFixed(1) + ' s / ' + ((moving.at(-1) + 1) / 10).toFixed(1) + ' s'
    : '—'
}
const histogram = computed(() => {
  const bins = [0, 0, 0, 0, 0]
  for (const s of series.value)
    for (const [i, v] of (s.expert || []).entries()) {
      const e = Math.abs(s.req[i] - v)
      bins[e < 1 ? 0 : e < 3 ? 1 : e < 5 ? 2 : e < 10 ? 3 : 4]++
    }
  return bins
})
</script>
<template>
  <div class="viewer">
    <div class="legend">
      <b>{{ index + 1 }} / {{ frames.length }} 帧</b> <span>● 当前锥桶 {{ row.cones_dr.length }}</span
      ><span>━ 后轴轨迹</span><span>━ 后续 2 秒实迹</span>
      <span v-if="row.predicted_xy" style="color: #205ed0">┄ 网络预测</span>
    </div>
    <svg class="plot" viewBox="0 0 720 460" aria-label="后轴行驶轨迹">
      <defs>
        <pattern id="grid" :width="bounds.s" :height="bounds.s" patternUnits="userSpaceOnUse">
          <path :d="'M0 ' + bounds.s + ' V0 H' + bounds.s" fill="none" stroke="#dfe7ed" stroke-width="1" />
        </pattern>
      </defs>
      <rect width="720" height="460" fill="url(#grid)" />
      <circle
        v-for="([x, y], i) in data.cones || []"
        :key="'map' + i"
        :cx="X(x)"
        :cy="Y(y)"
        :r="data.radius * bounds.s"
        fill="#adbac9"
      />
      <rect
        v-for="([x, y, yaw], i) in swept"
        :key="'body' + i"
        :transform="`translate(${X(x)} ${Y(y)}) rotate(${-yaw}) scale(${bounds.s})`"
        :x="-vehicle.rear_overhang"
        :y="-vehicle.width / 2"
        :width="vehicle.length"
        :height="vehicle.width"
        fill="#127e76"
        fill-opacity=".018"
        stroke="#127e76"
        stroke-opacity=".16"
        stroke-width=".025"
      />
      <polyline
        v-if="data.reference"
        :points="line(data.reference.poses)"
        stroke="#d46718"
        stroke-width="3"
        stroke-dasharray="7 5"
        fill="none"
      />
      <polyline :points="line(poses)" stroke="#127e76" stroke-width="3" fill="none" />
      <polyline :points="line(future)" stroke="#7255ce" stroke-width="5" fill="none" />
      <circle
        v-for="([x, y], i) in row.cones_dr"
        :key="i"
        :cx="X(x)"
        :cy="Y(y)"
        r="5"
        fill="#ee8a34"
        stroke="white"
      />
      <g
        v-if="vehicle"
        :transform="
          'translate(' +
          X(row.rear_pose_dr[0]) +
          ' ' +
          Y(row.rear_pose_dr[1]) +
          ') rotate(' +
          -row.rear_pose_dr[2] +
          ') scale(' +
          bounds.s +
          ')'
        "
      >
        <rect
          :x="-vehicle.rear_overhang"
          :y="-vehicle.width / 2"
          :width="vehicle.length"
          :height="vehicle.width"
          stroke="#076e68"
          stroke-width=".07"
          fill="#59c8b8"
          fill-opacity=".28"
        />
        <polyline
          v-if="row.predicted_xy"
          :points="row.predicted_xy.map(([x, y]) => x + ',' + -y).join(' ')"
          stroke="#205ed0"
          stroke-width=".11"
          stroke-dasharray=".22 .12"
          fill="none"
        />
        <g v-if="wheels.length">
          <rect
            v-for="w in wheels"
            :key="w.id"
            :transform="`translate(${w.x} ${w.y}) rotate(${-w.angle})`"
            x="-.28"
            y="-.09"
            width=".56"
            height=".18"
            rx=".04"
            fill="#10364c"
          />
        </g>
        <g v-else>
          <g v-for="side in [-1, 1]" :key="side" fill="#10364c">
            <circle :cx="vehicle.wheelbase" :cy="(side * vehicle.front_track) / 2" r=".12" />
            <circle cx="0" :cy="(side * vehicle.rear_track) / 2" r=".12" />
          </g>
        </g>
      </g>
      <path
        :transform="
          'translate(' +
          X(row.rear_pose_dr[0]) +
          ' ' +
          Y(row.rear_pose_dr[1]) +
          ') rotate(' +
          -row.rear_pose_dr[2] +
          ')'
        "
        d="M-10 -9L14 0L-10 9L-5 0Z"
        fill="#10364c"
        stroke="white"
        stroke-width="2"
      />
      <text x="18" y="440" fill="#496170" font-size="13">每格 1 m</text>
    </svg>
    <div class="player">
      <button aria-label="播放暂停" @click="playing = !playing">
        <Pause v-if="playing" /><Play v-else /></button
      ><input type="range" v-model.number="index" min="0" :max="frames.length - 1" aria-label="行程帧" /><span
        >{{ ((row.ts_us - frames[0].ts_us) / 1e6).toFixed(2) }} s</span
      >
    </div>
    <p>
      后轴航向 {{ row.rear_pose_dr[2].toFixed(1) }}°
      <template v-if="wheels.length">
        <span v-for="w in wheels" :key="w.id"> · {{ w.name }} {{ w.angle.toFixed(1) }}°</span>
        <br v-if="row.target_deg" /><span v-if="row.target_deg"
          >请求 · {{ ids.map((k) => row.target_deg[k].toFixed(1) + '°').join(' / ') }}</span
        >
        <span v-if="row.decision">
          · {{ row.decision.locked ? '转向' : '直行或回正' }} ·
          {{ row.decision.locked === row.decision.geometric ? '与几何决策一致' : '策略改变决策' }}</span
        >
        <br />截至当前最小净距 {{ row.min_gap_so_far_m.toFixed(3) }} m
      </template>
      <span v-if="data.reason">
        · {{ data.direction === 'left' ? '左转' : '右转' }} · #{{ data.seed }} ·
        {{ data.reason === 'success' ? '通过' : data.reason }} · 最小车身净距
        {{ data.min_gap_m.toFixed(3) }} m</span
      >
    </p>
    <details v-if="wheels.length && frames[0].target_deg" class="angles">
      <summary>轮角曲线与起转时机</summary>
      <p>从左到右为本场 10 Hz 帧。起转 / 回正按左前轮 |请求| 超过 1° 统计。</p>
      <small
        >模型 {{ timing(series[0].req) }}
        <template v-if="data.reference">
          · 专家 {{ timing(series[0].expert) }}<br />橙线为同起点独立专家示范，按时间对齐。绝对请求差分布
          [0,1)、[1,3)、[3,5)、[5,10)、≥10° 分别为 {{ histogram.join(' / ') }} 次。</template
        ></small
      >
      <div class="angle-plots">
        <SignalPlot v-for="s in series" :key="s.id" :title="s.id" unit="°" :series="s.curves" />
        <SignalPlot title="请求变化率" unit="°/s" :series="slopes" />
      </div>
    </details>
  </div>
</template>
<style scoped>
.angles {
  padding: 12px;
  margin: 8px 0;
  max-height: 400px;
  overflow: auto;
}
.angle-plots {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
  margin-top: 10px;
}
</style>
