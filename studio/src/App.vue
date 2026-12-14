<script setup>
import { ref, computed, onMounted, watch, onUnmounted } from 'vue'
import { Play, Pause, Route, Check, Database, Search, Save, ArrowRight } from '@lucide/vue'

const state = ref({ drives: [], versions: {}, job: {} }),
  source = ref('all'),
  query = ref(''),
  key = ref(''),
  data = ref({ frames: [] })
const index = ref(0),
  playing = ref(false),
  split = ref({}),
  version = ref(''),
  message = ref('')
const sources = { all: '全部', sim: '仿真', real: '实车', eval: '闭环评估' }
const current = computed(() => state.value.drives.find((d) => d.key === key.value))
const shown = computed(() =>
  state.value.drives.filter(
    (d) => (source.value === 'all' || source.value === d.source) && d.key.includes(query.value.trim()),
  ),
)
const frames = computed(() => data.value.frames)
const row = computed(() => frames.value[index.value])
const vehicle = computed(() => data.value.vehicle)
const job = computed(() => state.value.job)
const available = computed(() => shown.value.filter((r) => r.windows))
const partition = (role) => Object.keys(split.value).filter((k) => split.value[k] === role)
const train = computed(() => partition('train')),
  valid = computed(() => partition('validation'))
let clock,
  refresh,
  ticket = 0
async function api(path, body) {
  const res = await fetch(
    '/api/' + path,
    body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CarRoute': 'studio' },
          body: JSON.stringify(body),
        }
      : {},
  )
  const json = await res.json()
  if (!res.ok) throw Error(typeof json.detail === 'string' ? json.detail : '请求失败')
  return json
}
async function safely(task) {
  try {
    await task()
  } catch (e) {
    message.value = e.message
  }
}
async function sync() {
  state.value = await api('state')
}
watch(shown, (list) => {
  if (!list.some((d) => d.key === key.value)) key.value = list[0]?.key || ''
})
watch(key, (id) =>
  safely(async () => {
    const token = ++ticket
    playing.value = false
    data.value = { frames: [] }
    index.value = 0
    if (!id) return
    const body = await api('drive?key=' + encodeURIComponent(id))
    if (token === ticket) {
      data.value = body
      index.value = Math.floor(body.frames.length * 0.45)
    }
  }),
)
onMounted(() =>
  safely(async () => {
    await sync()
    clock = setInterval(() => {
      if (playing.value) index.value = (index.value + 1) % frames.value.length
    }, 100)
    refresh = setInterval(() => {
      if (job.value.status === 'running') safely(sync)
    }, 1400)
  }),
)
onUnmounted(() => {
  clearInterval(clock)
  clearInterval(refresh)
})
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
  const minX = Math.min(...xs),
    maxX = Math.max(...xs),
    minY = Math.min(...ys),
    maxY = Math.max(...ys)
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
function setRole(ids, role) {
  for (const id of ids) split.value[id] = role
  version.value = ''
  message.value = ''
}
function restore() {
  if (!version.value) return
  const v = state.value.versions[version.value]
  split.value = Object.fromEntries([
    ...v.train.map((k) => [k, 'train']),
    ...v.validation.map((k) => [k, 'validation']),
  ])
}
function save() {
  return safely(async () => {
    const { id } = await api('sets', {
      fingerprint: state.value.fingerprint,
      train: train.value,
      validation: valid.value,
    })
    await sync()
    version.value = id
    message.value = '已保存 ' + id + '.json'
  })
}
function start() {
  return safely(async () => {
    state.value.job = await api('train/' + version.value, {})
    message.value = '训练已启动'
  })
}
</script>
<template>
  <header>
    <span class="logo"><Route /></span><b>CarRoute</b><span class="divider"></span>轨迹工作台
    <small>本地离线 · DR</small>
  </header>
  <main>
    <aside>
      <h2>
        <Database /> 行程库 <em>{{ shown.length }}</em>
      </h2>
      <nav>
        <button
          v-for="(name, id) in sources"
          :key="id"
          :class="{ active: source === id }"
          @click="source = id"
        >
          {{ name }}
        </button>
      </nav>
      <label class="search"
        ><Search /><input v-model="query" placeholder="搜索行程编号" aria-label="搜索行程编号"
      /></label>
      <div class="batch">
        <span>将筛选结果分入</span
        ><button
          :disabled="!available.length"
          @click="
            setRole(
              available.map((d) => d.key),
              'train',
            )
          "
        >
          训练</button
        ><button
          :disabled="!available.length"
          @click="
            setRole(
              available.map((d) => d.key),
              'validation',
            )
          "
        >
          验证
        </button>
      </div>
      <div class="list">
        <article v-for="d in shown" :key="d.key" :class="{ chosen: key === d.key }">
          <button class="entry" @click="key = d.key">
            <strong>{{ sources[d.source] }} #{{ d.key.split('/').slice(1).join('/') }}</strong
            ><span>{{ d.frames }} 帧 · {{ d.reason || d.windows + ' 个窗口' }}</span>
          </button>
          <select
            v-if="d.windows"
            :aria-label="d.key"
            :value="split[d.key] || ''"
            @change="setRole([d.key], $event.target.value)"
          >
            <option value="">未选</option>
            <option value="train">训练</option>
            <option value="validation">验证</option>
          </select>
          <span v-else>只读</span>
        </article>
        <p v-if="!shown.length">
          {{ source === 'real' ? '未加载实车数据。启动时用 --real 显式指定本地文件。' : '没有匹配的行程' }}
        </p>
      </div>
    </aside>
    <section>
      <template v-if="row">
        <h2>
          {{ sources[current?.source] }}行程 · {{ key }}
          {{ { align: '中心对齐', offset: '偏置起步', center: '中心直跟' }[data.start] || '' }}
          <small>{{ index + 1 }} / {{ frames.length }} 帧</small>
        </h2>
        <div class="legend">
          <span>● 当前锥桶 {{ row.cones_dr.length }}</span
          ><span>━ 后轴轨迹</span><span>━ 后续 2 秒实迹</span>
          <span v-if="row.predicted_xy" style="color: #205ed0">┄ 网络预测</span>
        </div>
        <svg class="plot" viewBox="0 0 720 460" aria-label="后轴行驶轨迹">
          <defs>
            <pattern id="grid" :width="bounds.s" :height="bounds.s" patternUnits="userSpaceOnUse">
              <path
                :d="'M0 ' + bounds.s + ' V0 H' + bounds.s"
                fill="none"
                stroke="#dfe7ed"
                stroke-width="1"
              />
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
          ><input
            type="range"
            v-model.number="index"
            min="0"
            :max="frames.length - 1"
            aria-label="行程帧"
          /><span>{{ ((row.ts_us - frames[0].ts_us) / 1e6).toFixed(2) }} s</span>
        </div>
        <p>
          后轴航向 {{ row.rear_pose_dr[2].toFixed(1) }}°
          <template v-if="wheels.length">
            <span v-for="w in wheels" :key="w.id"> · {{ w.name }} {{ w.angle.toFixed(1) }}°</span>
            <br />截至当前最小净距 {{ row.min_gap_so_far_m.toFixed(3) }} m
          </template>
          <span v-if="data.reason">
            · {{ data.direction === 'left' ? '左转' : '右转' }} · #{{ data.seed }} ·
            {{ data.reason === 'success' ? '通过' : data.reason }} · 最小车身净距
            {{ data.min_gap_m.toFixed(3) }} m</span
          >
        </p>
      </template>
      <p v-else>选择左侧行程以查看轨迹和锥桶</p>
    </section>
    <aside class="sets">
      <h2>训练集</h2>
      <select v-model="version" @change="restore" aria-label="已保存版本">
        <option value="">当前选择</option>
        <option v-for="(_, id) in state.versions" :key="id">{{ id }}</option>
      </select>
      <div class="counts">
        <div>
          训练行程<b>{{ train.length }}</b>
        </div>
        <div>
          验证行程<b>{{ valid.length }}</b>
        </div>
      </div>
      <p>整条行程只属于一个集合。切换筛选条件会保留已选行程。</p>
      <button class="wide" @click="setRole(Object.keys(split), '')">清空选择</button>
      <button class="wide" :disabled="!train.length || !valid.length" @click="save">
        <Save />保存训练集
      </button>
      <button class="wide primary" :disabled="!version || job.status === 'running'" @click="start">
        开始训练 <ArrowRight />
      </button>
      <p role="status">{{ message }}</p>
      <hr />
      <h2>轨迹预测</h2>
      <p>历史 4 帧 · 预测未来 20 个位置</p>
      <div v-if="job.run">
        <strong>{{ job.run }}</strong>
        <p>
          {{ { running: '训练中', done: '训练完成', failed: '训练失败' }[job.status] }} · {{ job.epoch }} /
          {{ job.epochs }}
        </p>
        <progress :value="job.epoch" :max="job.epochs"></progress>
        <p v-if="job.metrics">
          <Check /> ADE {{ job.metrics.network.ade_m.toFixed(3) }} m<br />FDE
          {{ job.metrics.network.fde_m.toFixed(3) }} m
        </p>
      </div>
    </aside>
  </main>
</template>
