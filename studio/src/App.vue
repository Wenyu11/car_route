<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  Route,
  Database,
  Activity,
  ChartNoAxesCombined,
  CircleHelp,
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  X,
  AlertTriangle,
  LoaderCircle,
  ArrowRight,
} from '@lucide/vue'
import { active, api, count, phases, reasons } from './common.js'
import Library from './Library.vue'
import Review from './Review.vue'
import RouteMap from './RouteMap.vue'
import Signals from './Signals.vue'
import Experiments from './Experiments.vue'

const tabs = {
  demos: ['轨迹筛选', Route],
  sets: ['训练集', Database],
  jobs: ['训练任务', Activity],
  eval: ['模型评估', ChartNoAxesCombined],
}
const tab = ref('demos'),
  source = ref('demos'),
  contrast = ref(''),
  cache = ref({})
const state = ref(),
  visible = ref([]),
  selected = ref(new Set()),
  row = ref(null),
  frame = ref(0)
const speed = ref(1),
  playing = ref(false),
  busy = ref(false),
  loading = ref(true),
  error = ref('')
const modal = ref(''),
  name = ref(''),
  version = ref(null),
  toast = ref('')
const running = computed(() => state.value?.jobs.find(active))
const demos = computed(() => tab.value === 'demos')
const browse = computed(() => demos.value || tab.value === 'eval')
const rows = computed(() => cache.value[source.value] || [])
const samples = computed(
  () =>
    cache.value.demos?.reduce((n, r) => n + (selected.value.has(r.seed) ? r.actions.length * 2 : 0), 0) || 0,
)
const index = computed(() => visible.value.indexOf(row.value))
const options = computed(() => {
  const result = { 'released-ppo': '发布模型 · PPO', 'released-bc': '发布模型 · BC' }
  for (const job of state.value.jobs.filter((j) => j.phase === 'done')) {
    for (const stage of ['ppo', 'bc'])
      result[job.id + '-' + stage] = job.name + ' · ' + job.id.slice(0, 6) + ' · ' + stage.toUpperCase()
  }
  return result
})
const compare = computed(() =>
  cache.value[contrast.value]?.find(
    (r) => r.seed === row.value?.seed && r.direction === row.value?.direction,
  ),
)
let playback,
  polling,
  timer,
  request = 0
function notify(text) {
  toast.value = text
  clearTimeout(timer)
  timer = setTimeout(() => {
    toast.value = ''
  }, 3300)
}
function choose(r) {
  playing.value = false
  row.value = r
  if (!r) return
  const bend = r.poses.findIndex((p) => Math.abs(p[2]) >= 0.67)
  frame.value = bend >= 0 ? bend : r.poses.length - 1
}
function update(rows) {
  visible.value = rows
  if (!rows.includes(row.value)) choose(rows[0])
}
function advance(delta) {
  const next = visible.value[index.value + delta]
  if (next) choose(next)
}
function seek(i) {
  playing.value = false
  frame.value = Math.max(0, Math.min(row.value.poses.length - 1, i))
}
watch([playing, speed], () => {
  clearInterval(playback)
  if (!playing.value || !row.value) return
  if (frame.value >= row.value.poses.length - 1) frame.value = 0
  playback = setInterval(() => {
    frame.value++
    if (frame.value >= row.value.poses.length - 1) playing.value = false
  }, 100 / speed.value)
})
function key(e) {
  if (!row.value || !browse.value || modal.value || e.target.closest('input,textarea,select,button')) return
  if (e.code === 'Space') {
    e.preventDefault()
    playing.value = !playing.value
  }
  if (e.key === 'ArrowLeft') seek(frame.value - 1)
  if (e.key === 'ArrowRight') seek(frame.value + 1)
}
async function load(key) {
  if (!cache.value[key]) cache.value[key] = await api('episodes/' + key)
}
async function show(page, key) {
  const token = ++request
  playing.value = false
  error.value = ''
  modal.value = ''
  tab.value = page
  contrast.value = ''
  if (!browse.value) {
    loading.value = false
    return
  }
  loading.value = true
  row.value = null
  source.value = key || (page === 'demos' ? 'demos' : 'released-ppo')
  try {
    await load(source.value)
  } catch (e) {
    if (token === request) error.value = e.message
  } finally {
    if (token === request) loading.value = false
  }
}
async function overlay(key) {
  contrast.value = key
  if (!key) return
  try {
    await load(key)
  } catch (e) {
    notify(e.message)
    contrast.value = ''
  }
}
function toggle(seeds, value) {
  for (const seed of seeds) {
    if (value && state.value.labels[seed]?.mark !== 'exclude') selected.value.add(seed)
    else selected.value.delete(seed)
  }
}
async function perform(action) {
  if (busy.value) return
  busy.value = true
  try {
    await action()
  } catch (e) {
    notify(e.message)
  } finally {
    busy.value = false
  }
}
function annotate(seed, mark, note) {
  perform(async () => {
    state.value.labels[seed] = await api('labels', { source: state.value.source, seed, mark, note })
    if (mark === 'keep' || mark === 'exclude') toggle([seed], mark === 'keep')
    notify('已保存 #' + seed + ' 的标记和备注')
  })
}
function promptSave() {
  name.value = '直角弯示范 ' + (state.value.versions.length + 1)
  playing.value = false
  modal.value = 'save'
}
function save() {
  perform(async () => {
    version.value = await api('sets', {
      source: state.value.source,
      name: name.value,
      seeds: [...selected.value],
    })
    state.value.versions.unshift(version.value)
    modal.value = 'saved'
  })
}
function openSet(v) {
  version.value = v
  if (selected.value.size) modal.value = 'replace'
  else restore()
}
function restore() {
  selected.value = new Set()
  toggle(version.value.seeds, true)
  const n = version.value.seeds.length - selected.value.size
  show('demos')
  notify(
    n ? '已载入，跳过当前已剔除的 ' + n + ' 条' : '已载入 ' + version.value.name + '，可在筛选中只看已选',
  )
}
function train() {
  perform(async () => {
    await api('train/' + version.value.id, {})
    state.value.jobs = await api('jobs')
    show('jobs')
  })
}
function stop() {
  perform(async () => {
    state.value.jobs = await api('stop/' + version.value.id, {})
    modal.value = ''
  })
}
async function refresh() {
  try {
    const jobs = await api('jobs')
    if (running.value && jobs.find((j) => j.id === running.value.id)?.phase === 'done')
      notify('训练已完成，可查看离线验证轨迹')
    state.value.jobs = jobs
  } catch (e) {
    notify('无法获取训练进度，请检查本机服务')
  }
}
onMounted(async () => {
  try {
    state.value = await api('state')
    await show('demos')
    polling = setInterval(() => {
      if (running.value && !busy.value) refresh()
    }, 1800)
    window.addEventListener('keydown', key)
  } catch (e) {
    error.value = e.message
    loading.value = false
  }
})
onUnmounted(() => {
  clearInterval(playback)
  clearInterval(polling)
  clearTimeout(timer)
  window.removeEventListener('keydown', key)
})
function dialog(action, item = null) {
  playing.value = false
  version.value = item
  modal.value = action
}
async function copy(path) {
  try {
    await navigator.clipboard.writeText(path)
    notify('已复制 ' + path)
  } catch {
    notify(path)
  }
}
</script>

<template>
  <header>
    <div class="brand row"><img src="/mark.svg" width="34" alt="" />CarRoute</div>
    <nav class="row">
      <button v-for="([text, icon], k) in tabs" :key="k" :class="{ active: tab === k }" @click="show(k)">
        <component :is="icon" />{{ text }}<i v-if="k === 'jobs' && running" class="dot"></i>
      </button>
    </nav>
    <button v-if="running" class="status" @click="show('jobs')">
      <i class="dot"></i>{{ phases[running.phase] }}中
    </button>
    <span v-else class="status row"><i class="dot"></i>本地运行</span>
    <button class="icon" title="使用帮助" aria-label="使用帮助" @click="dialog('help')">
      <CircleHelp />
    </button>
  </header>
  <div v-if="error" class="empty">
    <AlertTriangle />
    <p>{{ error }}</p>
    <button class="link" @click="show('demos')">返回示范库</button>
  </div>
  <div v-else-if="loading" class="empty">
    <LoaderCircle class="spin" />
    <p>{{ tab === 'eval' ? '正在载入评估轨迹…' : '正在载入训练示范…' }}</p>
  </div>
  <main v-else-if="browse" class="workspace" :class="{ evaluation: !demos }">
    <div class="row source" v-if="!demos">
      <label
        >回放来源
        <select :value="source" @change="show('eval', $event.target.value)">
          <optgroup label="离线验证">
            <option v-for="(text, k) in options" :key="k" :value="k">{{ text }}</option>
          </optgroup>
          <optgroup label="CARLA 实测" v-if="Object.keys(state.reports).length">
            <option v-for="(text, k) in state.reports" :key="k" :value="k">{{ text }}</option>
          </optgroup>
        </select></label
      >
      <label v-if="options[source]"
        >同场景对照
        <select :value="contrast" @change="overlay($event.target.value)">
          <option value="">不叠加</option>
          <option v-for="(text, k) in options" :key="k" :value="k" :disabled="k === source">
            {{ text }}
          </option>
        </select></label
      >
      <small>{{
        contrast && !compare ? '正在加载对照轨迹…' : options[source] ? '离线验证 · 只读' : 'CARLA 记录 · 只读'
      }}</small>
    </div>
    <Library
      :key="source"
      :rows="rows"
      :row="row"
      :labels="state.labels"
      :demos="demos"
      :selected="selected"
      @toggle="toggle"
      @choose="choose"
      @visible="update"
    />
    <template v-if="row">
      <div class="middle">
        <section class="card preview">
          <div class="row preview-head">
            <h2>
              轨迹回放 <span>#{{ row.seed }}</span>
            </h2>
            <span class="badge" :class="{ bad: !row.success }">{{
              reasons[row.reason] || (row.success ? '通过' : '未通过')
            }}</span>
            <small>{{ demos ? '离线示范' : options[source] ? '离线验证' : 'CARLA' }}</small>
            <div class="row arrows">
              <button title="上一条" :disabled="index <= 0" @click="advance(-1)"><ChevronLeft /></button>
              <span>{{ index + 1 }} / {{ visible.length }}</span>
              <button title="下一条" :disabled="index + 1 >= visible.length" @click="advance(1)">
                <ChevronRight />
              </button>
            </div>
          </div>
          <RouteMap
            :key="source + row.seed + row.direction"
            :row="row"
            :frame="frame"
            :compare="compare"
            @seek="seek"
          />
          <div class="row playback">
            <button title="上一帧" :disabled="!frame" @click="seek(frame - 1)"><SkipBack /></button>
            <button class="play" :aria-label="playing ? '暂停' : '播放'" @click="playing = !playing">
              <Pause v-if="playing" /><Play v-else />
            </button>
            <button title="下一帧" :disabled="frame >= row.poses.length - 1" @click="seek(frame + 1)">
              <SkipForward />
            </button>
            <input
              type="range"
              aria-label="回放帧"
              min="0"
              :max="row.poses.length - 1"
              :value="frame"
              @input="seek(Number($event.target.value))"
            />
            <span>{{ frame + 1 }} / {{ row.poses.length }} 帧</span>
            <select v-model.number="speed" aria-label="回放倍速">
              <option v-for="n of [0.5, 1, 2, 4]" :key="n" :value="n">{{ n }}×</option>
            </select>
          </div>
        </section>
        <Signals :row="row" :frame="frame" @seek="seek" />
      </div>
      <Review
        :row="row"
        :label="demos ? state.labels[row.seed] : null"
        :frame="frame"
        :selected="selected"
        :samples="samples"
        :busy="busy"
        @annotate="annotate"
        @save="promptSave"
        @seek="seek"
      />
    </template>
    <div v-else class="card empty blank">
      <p>请调整左侧筛选条件</p>
      <button v-if="demos && selected.size" class="primary" @click="promptSave">
        保存已选的 {{ selected.size }} 条轨迹
      </button>
    </div>
  </main>
  <Experiments
    v-else
    :tab="tab"
    :state="state"
    :running="running"
    @browse="show('demos')"
    @eval="show('eval', $event)"
    @open="openSet"
    @train="dialog('train', $event)"
    @stop="dialog('stop', $event)"
    @copy="copy"
  />
  <div v-if="modal" class="shade" @click.self="modal = ''">
    <section class="dialog card" role="dialog" aria-modal="true">
      <button class="close icon" @click="modal = ''" aria-label="关闭"><X /></button>
      <template v-if="modal === 'save'">
        <h2>保存训练集</h2>
        <p>
          已选 {{ selected.size }} 条完整轨迹，共
          {{ count(samples) }} 个样本。每步包含原始位姿和扰动位姿各一份专家标签。
        </p>
        <label>训练集名称<input v-model.trim="name" maxlength="64" @keyup.enter="name && save()" /></label>
        <button class="primary" :disabled="busy || !name" @click="save">保存新版本</button>
      </template>
      <template v-if="modal === 'saved'">
        <h2>训练集已保存</h2>
        <p>{{ version.name }} · {{ version.id }}</p>
        <button class="link" @click="show('sets')">查看全部版本 <ArrowRight /></button>
        <button v-if="!running" class="primary" @click="modal = 'train'">配置训练</button>
      </template>
      <template v-if="modal === 'train'">
        <h2>开始离线训练</h2>
        <p>{{ version.name }} · {{ version.seeds.length }} 条轨迹 · {{ count(version.samples) }} 个样本</p>
        <p>
          用保存时的版本训练 BC 共 {{ state.epochs }} 轮，再运行 PPO 约
          {{ count(state.steps) }} 步。每阶段使用独立的 64 个场景验证。权重会写入新目录。
        </p>
        <p>训练期间可继续筛选轨迹。请保持本地服务运行。</p>
        <button class="primary" :disabled="busy || !!running" @click="train"><Play />开始训练</button>
      </template>
      <template v-if="modal === 'replace' || modal === 'stop'">
        <h2>{{ modal === 'replace' ? '载入训练集' : '停止任务' }}</h2>
        <p>
          {{
            modal === 'replace'
              ? '载入后会替换当前勾选，已保存的其他版本不受影响。'
              : '停止后将保留任务记录，未完成的训练无法续跑。'
          }}
        </p>
        <button class="primary" :disabled="busy" @click="modal === 'replace' ? restore() : stop()">
          确认{{ modal === 'replace' ? '载入' : '停止' }}
        </button>
      </template>
      <template v-if="modal === 'help'">
        <h2>使用轨迹工作台</h2>
        <p>
          点击轨迹或曲线可跳帧，拖动地图平移。空格播放或暂停，左右方向键逐帧移动。1× 每秒显示 10
          帧，无真实时间含义。
        </p>
        <p>
          离线示范统一为左转。净距是矩形车身到锥桶表面的最短距离，非正值表示碰撞。点击最小净距可定位风险帧。
        </p>
        <p>
          勾选整集加入训练集。「保留」自动勾选，「剔除」阻止新选择。失败轨迹也有专家纠偏标签。保存版本后可在训练集页发起训练。
        </p>
        <p>离线验证和 CARLA 评估仅供回放。数据留在本机，未保存的勾选刷新后会丢失。</p>
      </template>
    </section>
  </div>
  <div v-if="toast" class="toast" role="status">{{ toast }}</div>
</template>
