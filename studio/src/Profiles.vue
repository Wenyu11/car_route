<script setup>
import SizeReview from './SizeReview.vue'
import { onUnmounted, computed, ref, watch } from 'vue'
import { CarFront, CornerUpLeft, SlidersHorizontal, Save, ScanLine, ArrowRight } from '@lucide/vue'
import { state, profile, modeName, switchProfile, api, act, pending, running } from './workspace'
const dims = {
  length: '车长',
  width: '车宽',
  height: '车高',
  wheelbase: '轴距',
  front_track: '前轮距',
  rear_track: '后轮距',
  rear_overhang: '后悬',
}
const names = { FL: '左前', FR: '右前', RL: '左后', RR: '右后' }
const fields = {
  spacing: '锥桶间距 (m)',
  cone_radius: '锥桶半径 (m)',
  exit_len: '出口长度 (m)',
  speed: '车速 (m/s)',
  history_before_entry: '提前缓存帧数',
  start_jitter: '横向偏差 ± (m)',
  noise_std: '感知噪声 σ (m)',
  dropout: '漏检概率 (0–1)',
  prediction_weight: '预测评分权重',
}
const templates = computed(() => state.value.profiles.filter((p) => p.form))
const source = ref(profile.value.form ? profile.value.id : templates.value[0].id)
const draft = ref({}),
  result = ref(null),
  upload = ref(null)
function importTrial(e) {
  const file = e.target.files[0]
  if (!file) return
  act(async () => {
    try {
      if (file.size > 65536) throw Error('请选择小于 64 KiB 的试跑 JSON 配置。')
      const doc = JSON.parse(await file.text())
      const prepared = await api('recipes/prepare', doc)
      sessionStorage.setItem('carroute-trial-' + prepared.id, JSON.stringify(prepared.trial))
      location.assign('/?' + new URLSearchParams({ profile: prepared.id, view: 'train', recipe: '1' }))
    } finally {
      upload.value.value = ''
    }
  })
}
const d = computed(() => draft.value.dimensions)
const sc = computed(() => draft.value.scene)
const wheels = computed(() => (draft.value.mode === 'front' ? ['FL', 'FR'] : Object.keys(names)))
const busy = computed(() => pending.value || running.value)
const base = computed(() => templates.value.find((p) => p.id === source.value))
const identical = computed(
  () => JSON.stringify(spec(false)) === JSON.stringify({ ...base.value.form, name: '' }),
)
function load() {
  const next = JSON.parse(JSON.stringify(base.value.form))
  next.name = ''
  const rear = templates.value.find((p) => p.mode === 'four').form.steering
  for (const k of ['RL', 'RR']) if (!next.steering[k]) next.steering[k] = { ...rear[k] }
  draft.value = next
}
function spec(includeName = true) {
  return {
    ...draft.value,
    name: includeName ? draft.value.name.trim() : '',
    steering: Object.fromEntries(wheels.value.map((k) => [k, draft.value.steering[k]])),
  }
}
load()
const sizes = ref(null),
  task = ref(null),
  original = ref(null)
const options = ref({ step: 0.1, margin: 0.1, length_limit: 4, width_limit: 4 })
let generation = 0,
  applying = false
function cancel() {
  generation++
  if (task.value?.id) api('sizes/' + task.value.id + '/cancel', {}).catch(() => {})
  task.value = null
}
onUnmounted(cancel)
watch(
  [d, sc, () => draft.value.mode, () => draft.value.steering, options],
  () => {
    if (!applying) {
      cancel()
      result.value = sizes.value = original.value = null
    }
  },
  { deep: true, flush: 'sync' },
)
function undo() {
  draft.value = { ...original.value, name: draft.value.name }
}
async function poll(id, g) {
  if (g !== generation) return
  try {
    const reply = await api('sizes/' + id)
    if (g !== generation) return
    if (reply.status === 'running') {
      task.value = reply
      setTimeout(() => poll(id, g), 600)
      return
    }
    task.value = null
    if (reply.status === 'cancelled') return
    if (reply.error) throw Error(reply.error)
    sizes.value = reply.result
    const best = reply.result.recommended
    if (best?.delta.some(Boolean)) {
      original.value = JSON.parse(JSON.stringify(draft.value))
      applying = true
      sc.value.inner_length = [...best.inner_length]
      sc.value.width = [...best.width]
      applying = false
    }
  } catch (e) {
    task.value = null
    act(async () => {
      throw e
    })
  }
}
function preview() {
  act(async () => {
    cancel()
    const g = generation
    const specNow = spec()
    const checks = await api('profiles/preview', specNow)
    if (g !== generation) return
    result.value = checks
    sizes.value = original.value = null
    const started = await api('sizes', { profile: specNow, ...options.value })
    if (g !== generation) return
    task.value = started
    poll(started.id, g)
  })
}
function save() {
  act(async () => {
    const { id } = await api('profiles', spec())
    switchProfile(id, 'train')
  })
}
</script>
<template>
  <div class="profiles">
    <div class="pagehead">
      <div>
        <h1>车型与场景</h1>
        <p>复制已有方案，修改车身、转向约束与锥桶布局。每个方案独立保存行程、模型与报告。</p>
      </div>
      <input ref="upload" type="file" hidden accept=".json" aria-label="试跑配置文件" @change="importTrial" />
      <button :disabled="busy" @click="upload.click()">导入试跑配置</button>
    </div>
    <div class="card templates">
      <label
        >选择模板<select aria-label="选择模板" v-model="source" @change="load" :disabled="busy">
          <option v-for="p in templates" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select></label
      >
      <label
        >新方案名称<input v-model="draft.name" maxlength="60" placeholder="例如 试验车 A · 右角弯"
      /></label>
      <button class="primary" v-if="identical" :disabled="busy" @click="switchProfile(source, 'train')">
        使用此方案训练<ArrowRight />
      </button>
      <button v-else class="primary" :disabled="busy || !draft.name.trim()" @click="save">
        <Save />另存并配置训练
      </button>
    </div>
    <fieldset class="profilefields" :disabled="busy">
      <div class="profile-left">
        <div class="card panel">
          <h2><CarFront />车身尺寸 <small>单位 m</small></h2>
          <div class="triple">
            <label v-for="(name, key) in dims" :key="key"
              >{{ name }}<input type="number" step="0.001" v-model.number="d[key]"
            /></label>
            <label
              >前悬（自动）<output :class="{ warn: d.length <= d.rear_overhang + d.wheelbase }"
                >{{ (d.length - d.wheelbase - d.rear_overhang).toFixed(3) }} m</output
              ></label
            >
          </div>
        </div>
        <div class="card panel">
          <h2><SlidersHorizontal />转向约束</h2>
          <div class="modes">
            <button
              v-for="id in ['four', 'front']"
              :key="id"
              :class="{ active: id === draft.mode }"
              @click="draft.mode = id"
            >
              {{ modeName[id] }}
            </button>
          </div>
          <small
            >实际轮角向左为正。{{
              draft.mode === 'front'
                ? '后轮保持 0°，仅前轮参与转向。'
                : '各轮在同一瞬时转动中心约束下协调转向。'
            }}</small
          >
          <div class="limits">
            <small>轮位</small><small>下限 °</small><small>上限 °</small><small>变化率 °/s</small>
            <template v-for="k in wheels" :key="k"
              ><b>{{ names[k] }}</b>
              <input
                v-for="[field, title] in [
                  ['min_deg', '下限'],
                  ['max_deg', '上限'],
                  ['rate_deg_s', '变化率'],
                ]"
                :key="field"
                :aria-label="names[k] + title"
                type="number"
                step=".1"
                v-model.number="draft.steering[k][field]"
              />
            </template>
          </div>
        </div>
      </div>
      <div class="profile-left">
        <div class="card panel">
          <h2><CornerUpLeft />严格直角弯 <small>锥桶中心距 · 90°</small></h2>
          <label
            >场景类型<select v-model="sc.kind">
              <option v-for="(title, id) in state.scenarioTypes" :key="id" :value="id">{{ title }}</option>
            </select></label
          >
          <div class="diagram">
            <svg viewBox="0 0 360 112" role="img" aria-label="入口内侧长度和走廊宽度示意图">
              <path
                d="M20 42H219V9M20 94H271V9"
                fill="none"
                stroke="#148471"
                stroke-width="5"
                stroke-dasharray=".1 10.3"
                stroke-linecap="round"
              />
              <path
                d="M20 19V31M219 19V31M20 25H219M282 42H298M282 94H298M290 42V94"
                stroke="#69839a"
                fill="none"
              />
              <rect x="67" y="10" width="105" height="28" fill="#f5f9fb" />
              <text x="119" y="29" text-anchor="middle">入口内侧长度</text>
              <text x="301" y="73">宽度</text>
              <path d="M40 68H101M93 60L101 68L93 76" fill="none" stroke="#164358" stroke-width="2" />
            </svg>
          </div>
          <div
            class="fields"
            v-for="[key, name] in [
              ['inner_length', '入口长度'],
              ['width', '走廊宽度'],
            ]"
            :key="key"
          >
            <label v-for="(bound, i) in ['最小', '最大']" :key="bound"
              >{{ name }} · {{ bound }} (m)<input type="number" step=".01" v-model.number="sc[key][i]"
            /></label>
          </div>
          <div class="triple">
            <label v-for="(name, key) in fields" :key="key"
              >{{ name
              }}<input
                type="number"
                :step="key === 'history_before_entry' ? 1 : 0.01"
                v-model.number="sc[key]"
            /></label>
          </div>
        </div>
        <div class="card panel">
          <div class="paneltitle">
            <h2><ScanLine />示范预检</h2>
            <button :disabled="!!task" @click="preview">{{ pending ? '处理中…' : '检查左右弯' }}</button>
          </div>
          <div class="fields">
            <label
              >目标净距 (m)<input type="number" step=".01" min="0" max="1" v-model.number="options.margin"
            /></label>
            <label
              >搜索步长 (m)<select v-model.number="options.step">
                <option :value="0.1">0.10</option>
                <option :value="0.05">0.05</option>
              </select></label
            >
            <label
              >最多加长 (m)<input
                type="number"
                min="0"
                max="10"
                step=".1"
                v-model.number="options.length_limit"
            /></label>
            <label
              >最多加宽 (m)<input
                type="number"
                min="0"
                max="10"
                step=".1"
                v-model.number="options.width_limit"
            /></label>
          </div>
          <p>先检查原始草稿（92000），再复核边界和随机布局。净距不足时自动搜索并填入草稿。</p>
          <div v-if="task">
            <progress :value="task.checked" :max="task.total || 1"></progress
            ><button @click="cancel">取消搜索 · {{ task.checked }} / {{ task.total }}</button>
          </div>
          <button v-if="original" @click="undo">撤销尺寸修改</button>
          <small v-if="result && original">以下为调整前的单场检查，调整后结果见下方尺寸建议。</small>
          <div v-if="result" class="fields">
            <div v-for="(r, i) in result" :key="i" class="tag" :class="r.ok ? 'sim' : 'danger'">
              {{ i ? '右转' : '左转' }} · {{ r.ok ? '通过 ' + r.frames + ' 帧' : r.message }}
            </div>
          </div>
          <small v-if="draft.mode === 'front'"
            >原始窄弯可能无法通过。宽场地示例只用于验证训练流程，其结果不能代替窄弯表现。</small
          >
        </div>
      </div>
    </fieldset>
    <SizeReview v-if="sizes" :report="sizes" />
  </div>
</template>
<style scoped>
.templates,
.limits,
.triple,
.profilefields,
.profile-left,
.modes {
  display: grid;
  gap: 12px;
  min-width: 0;
}
.templates {
  grid-template-columns: 1fr 1fr auto;
  align-items: end;
  padding: 16px 20px;
}
.templates label {
  display: grid;
  gap: 5px;
  font-size: 13px;
  min-width: 0;
}
.templates button {
  min-height: 37px;
}
.profilefields {
  border: none;
  padding: 0;
  margin: 16px 0;
  grid-template-columns: 1fr 1.06fr;
  align-items: start;
  gap: 16px;
}
.triple {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
.triple label {
  font-size: 12px;
}
.limits {
  grid-template-columns: 44px repeat(3, minmax(0, 1fr));
  align-items: center;
  gap: 8px;
}
.limits b {
  font-size: 12px;
}
output {
  padding: 8px;
  background: #f5f9fb;
  border-radius: 7px;
}
.modes {
  grid-template-columns: 1fr 1fr;
  background: #eff4f6;
  padding: 4px;
  border-radius: 8px;
}
.modes button {
  background: transparent;
  border: 0;
}
.modes .active {
  background: white;
  color: var(--green);
  box-shadow: 0 1px 4px #0c3a4a22;
}
.diagram {
  background: #f5f9fb;
  border-radius: 8px;
}
.diagram svg {
  width: 100%;
  height: 112px;
  fill: #416378;
  font-size: 13px;
}
.tag {
  font-size: 13px;
  padding: 9px;
}
@media (max-width: 1030px) {
  .profilefields,
  .templates {
    grid-template-columns: 1fr;
  }
}
</style>
