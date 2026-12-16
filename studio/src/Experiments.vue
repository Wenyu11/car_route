<script setup>
import { computed, ref, watch, reactive } from 'vue'
import TrainingPlan from './TrainingPlan.vue'
import StageCharts from './StageCharts.vue'
import Deployment from './Deployment.vue'
import ReportReview from './ReportReview.vue'
import {
  Play,
  Activity,
  ArrowRight,
  Star,
  Box,
  ChartLine,
  History,
  ExternalLink,
  ClipboardCheck,
} from '@lucide/vue'
import {
  state,
  page,
  navigate,
  plan,
  job,
  running,
  labels,
  version,
  versionName,
  selectedModel,
  modelName,
  rate,
  time,
  act,
  notify,
  sync,
  startJob,
  api,
  pending,
  replay,
  statuses,
  modeName,
  profile,
} from './workspace'
const title = ref(''),
  epochs = ref(state.value.epochs),
  auto = ref(true),
  picked = ref('')
const versions = computed(() =>
  Object.keys(state.value.versions).sort((a, b) =>
    state.value.versionInfo[b].created.localeCompare(state.value.versionInfo[a].created),
  ),
)
const dataset = computed(() => state.value.versions[version.value])
const quick = ref(!!profile.value.form && !version.value)
const method = ref('scratch')
const baseModel = ref(selectedModel.value)
const first = ref(2000),
  count = ref(10),
  threeWay = ref(true)
const settings = reactive({
  architecture: state.value.defaultArchitecture,
  seed: 321,
  batch_size: 32,
  learning_rate: 0.001,
  optimizer_name: 'Adam',
  objective: 'smooth_l1',
})
if (quick.value) {
  epochs.value = 1
  plan.pairs = 1
}
const pipeline = ref({
  target: 'trajectory',
  method: 'bc',
  transfer_encoder: false,
  dagger: { rounds: 5, pairs: 10, epochs: 3, first: 40000, beta: 0.5, decay: 0.5, learning_rate: 0.0001 },
  ppo: {
    steps: 10240,
    rollout: 512,
    batch: 64,
    first: 120000,
    learning_rate: 0.0003,
    reward: { outcome: 10, gap: 2, heading: 1, smooth: 0.1, progress: 1 },
  },
})
const initialOptions = computed(() =>
  state.value.models.filter((m) =>
    pipeline.value.target === 'steering'
      ? pipeline.value.transfer_encoder
        ? m.architecture === 'rear_xy_v1'
        : m.architecture === 'steering_cnn_gru_v1'
      : state.value.architectures[m.architecture],
  ),
)
const importKey = 'carroute-trial-' + state.value.profile
const imported =
  new URLSearchParams(location.search).has('recipe') && JSON.parse(sessionStorage.getItem(importKey))
if (imported) {
  sessionStorage.removeItem(importKey)
  quick.value = true
  first.value = imported.first
  count.value = imported.count
  threeWay.value = imported.three_way
  epochs.value = imported.epochs
  title.value = imported.name
  Object.assign(settings, imported.settings)
  if (imported.pipeline) pipeline.value = imported.pipeline
  Object.assign(plan, imported.test)
  history.replaceState(null, '', '/?' + new URLSearchParams({ profile: state.value.profile, view: 'train' }))
}
watch(quick, (enabled) => {
  if (enabled) {
    method.value = 'scratch'
    auto.value = true
    epochs.value = 1
    plan.pairs = 1
  } else epochs.value = state.value.epochs
})
watch(version, (id) => {
  if (id && page.value === 'library') quick.value = false
})
watch(method, (m) => (settings.learning_rate = m === 'tune' ? 0.0001 : 0.001))
watch([method, quick, () => pipeline.value.target, () => pipeline.value.method], () => {
  if (method.value !== 'tune' || quick.value) {
    if (['dagger', 'ppo'].includes(pipeline.value.method))
      pipeline.value.method = pipeline.value.target === 'planning' ? 'bc_ppo' : 'bc'
  }
  if (method.value !== 'tune' || pipeline.value.method === 'dagger') pipeline.value.transfer_encoder = false
  if (pipeline.value.target === 'steering') settings.objective = 'smooth_l1'
})
watch([method, baseModel, initialOptions], ([m, id, opts]) => {
  if (m !== 'tune') return
  const item = opts.find((v) => v.id === id) || opts[0]
  baseModel.value = item?.id || ''
  if (item && state.value.architectures[item.architecture]) settings.architecture = item.architecture
})
function exportRecipe() {
  const doc = {
    format: detail.value.trial.pipeline ? 'carroute-trial-v2' : 'carroute-trial-v1',
    profile: profile.value.form,
    trial: detail.value.trial,
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = 'trial-' + detail.value.run + '.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 500)
}
function reuse(id, tune = false) {
  version.value = id
  quick.value = false
  method.value = tune ? 'tune' : 'scratch'
  pipeline.value.target = model.value?.metrics?.steering ? 'steering' : 'trajectory'
  pipeline.value.method = 'bc'
  baseModel.value = selectedModel.value
  navigate('train')
}
const reports = computed(() => [...state.value.reports].reverse())
const models = computed(() => [...state.value.models].reverse())
const model = computed(() => models.value.find((m) => m.id === selectedModel.value))
const tasks = computed(() => [...state.value.jobs].sort((a, b) => b.created.localeCompare(a.created)))
const detail = computed(() => tasks.value.find((x) => x.run === picked.value) || job.value)
const trainMode = computed(() => page.value === 'train')
const formal = ref(true)
const release = reactive({ ...state.value.releasePlan })
const isRelease = computed(() => page.value === 'evaluate' && formal.value)
const needsCarla = computed(() =>
  isRelease.value
    ? release.mode !== 'offline'
    : (!trainMode.value || quick.value || auto.value) && plan.mode === 'carla',
)
const verdicts = { passed: '验收通过', failed: '未达标', incomplete: '验收未完成' }
const modes = { both: '离线与 CARLA', offline: '离线', carla: 'CARLA' }
const reportId = ref('')
function savePlan() {
  act(async () => {
    await api('release-plan', release)
    await sync()
    notify('已保存当前方案的验收规则')
  })
}
const progress = computed(() =>
  detail.value.stage === 'train'
    ? detail.value.phase_progress || [detail.value.epoch, detail.value.epochs]
    : [detail.value.completed, detail.value.planned || detail.value.test?.pairs * 2],
)
const fitModel = computed(() =>
  trainMode.value ? models.value.find((m) => m.id === detail.value.model) : model.value,
)
function figure(file) {
  return (
    '/api/models/' + fitModel.value.id + '/' + file + '?profile=' + encodeURIComponent(state.value.profile)
  )
}
function curve(points) {
  const peak = Math.max(...detail.value.losses, ...(detail.value.validation_losses || []), 1e-12)
  return points
    .map((v, i) => 5 + (390 * i) / Math.max(1, points.length - 1) + ',' + (92 - (84 * v) / peak))
    .join(' ')
}
watch(
  () => job.value.run,
  () => (picked.value = ''),
)
function run() {
  picked.value = ''
  if (trainMode.value)
    startJob(quick.value ? 'trial' : 'train/' + version.value, {
      name: title.value,
      epochs: epochs.value,
      settings,
      pipeline:
        profile.value.form && (pipeline.value.target !== 'trajectory' || pipeline.value.method !== 'bc')
          ? pipeline.value
          : null,
      initialize_from: method.value === 'tune' ? baseModel.value : null,
      ...(quick.value ? { first: first.value, count: count.value, three_way: threeWay.value } : {}),
      test: quick.value || auto.value ? plan : null,
    })
  else {
    reportId.value = ''
    startJob(
      (isRelease.value ? 'release/' : 'evaluate/') + selectedModel.value,
      isRelease.value ? release : plan,
    )
  }
}
function pin() {
  act(async () => {
    await api('prefer/' + selectedModel.value, {})
    await sync()
    notify('已设置工作区首选模型')
  })
}
function failures(report) {
  const counts = {}
  for (const d of state.value.drives.filter((d) => d.report === report.id && d.reason !== 'success')) {
    const name = statuses[d.reason] || d.reason
    counts[name] = (counts[name] || 0) + 1
  }
  return Object.entries(counts)
    .map(([k, v]) => k + ' ' + v)
    .join(' · ')
}
function openModel(key) {
  selectedModel.value = key
  navigate('models')
}
function last(id) {
  return reports.value.find((r) => r.model === id)
}
</script>
<template>
  <div>
    <div class="pagehead">
      <div v-if="trainMode">
        <h1>训练任务</h1>
        <p>{{ profile.name }} · {{ modeName[profile.mode] }} · 轨迹与转向学习</p>
      </div>
      <div v-if="page === 'models'">
        <h1>模型库</h1>
        <p>{{ models.length }} 个可用模型 · 选择模型查看验证误差与闭环表现</p>
      </div>
      <div v-if="page === 'evaluate'">
        <h1>闭环评估</h1>
        <p>左右弯成对测试 · {{ modeName[profile.mode] }} · 车速 {{ state.scenario.speed }} m/s</p>
      </div>
      <button v-if="trainMode" @click="navigate('library')">管理数据集<ArrowRight /></button>
      <button v-if="page === 'models'" class="primary" @click="navigate('evaluate')">
        评估所选模型<ArrowRight />
      </button>
    </div>
    <template v-if="page === 'models'">
      <div class="card tablebox">
        <div class="paneltitle">
          <h2><Box />模型对比</h2>
          <small>误差单位为米 · 不同验证集或评估条件需分开解读</small>
        </div>
        <table>
          <thead>
            <tr>
              <th>模型 / 版本</th>
              <th>训练 / 验证 / 测试</th>
              <th>验证 ADE</th>
              <th>验证 FDE</th>
              <th>验证 RMSE</th>
              <th>转向 MAE / PPO 回报</th>
              <th>最近闭环</th>
              <th>最小净距</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="m in models"
              :key="m.id"
              :class="{ highlight: selectedModel === m.id }"
              @click="selectedModel = m.id"
            >
              <td>
                <button class="plain">
                  <Star v-if="state.preferred === m.id" fill="currentColor" />{{ m.name }}</button
                ><small>{{ m.version ? versionName(m.version) : '合成基线' }} · {{ m.id }}</small>
              </td>
              <td>
                {{ m.metrics.train_drives }} / {{ m.metrics.validation_drives }} /
                {{ m.metrics.test_drives || 0 }}
              </td>
              <td>{{ m.metrics.network?.ade_m.toFixed(4) ?? '—' }}</td>
              <td>{{ m.metrics.network?.fde_m.toFixed(4) ?? '—' }}</td>
              <td>{{ m.metrics.network?.rmse_m?.toFixed(4) ?? '—' }}</td>
              <td>
                {{
                  m.metrics.steering
                    ? m.metrics.steering.mae_deg.toFixed(2) + '°'
                    : (m.metrics.ppo?.reward.toFixed(2) ?? '—')
                }}
              </td>
              <td>
                {{ last(m.id) ? rate(last(m.id)) : '未评估'
                }}<small v-if="last(m.id)"
                  >{{ last(m.id).passed }} / {{ last(m.id).total }} · {{ last(m.id).town || '离线' }}</small
                >
              </td>
              <td>{{ last(m.id) ? last(m.id).min_gap.toFixed(3) + ' m' : '—' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="pair" v-if="model">
        <div class="card panel">
          <h2><ClipboardCheck />{{ model.name }}</h2>
          <dl>
            <dt>当前方案</dt>
            <dd>{{ profile.name }}</dd>
            <dt>模型架构</dt>
            <dd>{{ state.architectures[model.architecture] || model.architecture }}</dd>
            <dt>训练方式</dt>
            <dd>
              {{
                model.id === 'baseline'
                  ? '项目参考权重，未针对当前自定义方案重新训练'
                  : model.parent
                    ? '微调自 ' + modelName(model.parent.id)
                    : '从头训练'
              }}
            </dd>
            <template v-if="model.training">
              <dt>训练参数</dt>
              <dd>
                {{ model.algorithm.toUpperCase() }} · {{ model.epochs }} 轮 ·
                {{ model.training.optimizer_name }} · {{ model.training.objective }} · 学习率
                {{ model.training.learning_rate }} · 批量 {{ model.training.batch_size }} · 种子
                {{ model.training.seed }}
              </dd>
            </template>
            <dt>创建时间</dt>
            <dd>{{ time(model.created) }}</dd>
            <dt>验证窗口</dt>
            <dd>{{ model.metrics.validation_windows.toLocaleString() }}</dd>
            <dt>权重位置</dt>
            <dd>
              <code>{{ model.id === 'baseline' ? '项目目录' : state.workspace }} / {{ model.location }}</code>
            </dd>
            <dt>SHA-256</dt>
            <dd>
              <code>{{ model.sha256 }}</code>
            </dd>
          </dl>
          <div class="row">
            <button @click="pin" :disabled="pending || model.id === state.preferred">
              <Star />{{ model.id === state.preferred ? '首选模型' : '设为首选' }}
            </button>
            <button v-if="model.version && state.versions[model.version]" @click="reuse(model.version)">
              复用训练集
            </button>
            <button
              v-if="!model.metrics.ppo && model.version && state.versions[model.version]"
              @click="reuse(model.version, true)"
            >
              继续微调
            </button>
          </div>
          <Deployment :key="model.id" :model="model" />
        </div>
        <div class="card panel">
          <h2><ChartLine />评估记录</h2>
          <div v-for="r in reports.filter((r) => r.model === selectedModel)" :key="r.id" class="summary">
            <div>
              <b>{{ r.town || '离线' }} · {{ rate(r) }}</b
              ><small>{{ r.passed }} / {{ r.total }} 次 · 种子 {{ r.seed }} · {{ time(r.created) }}</small>
            </div>
            <button @click="replay(r.id)">回放<ArrowRight /></button>
          </div>
          <p v-if="!last(selectedModel)">还未评估此模型，可发起离线或 CARLA 测试。</p>
        </div>
      </div>
    </template>
    <template v-else>
      <div class="pair">
        <form class="card panel" @submit.prevent="run">
          <h2><Play />{{ trainMode ? '配置训练' : '发起评估' }}</h2>
          <template v-if="trainMode">
            <div class="fields" v-if="profile.form">
              <button type="button" :class="{ primary: quick }" @click="quick = true">快速试跑</button>
              <button type="button" :class="{ primary: !quick }" @click="quick = false">已有数据集</button>
            </div>
            <template v-if="quick">
              <small v-if="imported">已载入试跑参数。请核对车型和评估环境，再启动任务。</small>
              <p>只用仿真示范。每轮验证，最后评估独立测试集（如有）和闭环场景。</p>
              <label
                >数据划分<select v-model="threeWay">
                  <option :value="true">8:1:1 · 训练 / 验证 / 测试</option>
                  <option :value="false">8:2 · 训练 / 验证</option>
                </select></label
              >
              <div class="fields">
                <label
                  >示范起始编号<input v-model.number="first" required type="number" min="0" max="1000000000"
                /></label>
                <label
                  >示范行程数<input v-model.number="count" required type="number" min="4" max="100"
                /></label>
              </div>
            </template>
            <template v-else>
              <label
                >数据集版本<select required v-model="version" aria-label="训练数据集">
                  <option value="">请选择已保存的数据集</option>
                  <option v-for="id in versions" :key="id" :value="id">
                    {{ versionName(id) }} · {{ id.slice(0, 5) }}
                  </option>
                </select></label
              >
              <small v-if="dataset"
                >{{ dataset.train.length }} 条训练 · {{ dataset.validation.length }} 条验证 ·
                {{ dataset.holdout?.length || 0 }} 条测试 · 库指纹
                {{ dataset.fingerprint.slice(0, 12) }}</small
              >
              <button type="button" v-else @click="navigate('library')">前往划分并保存数据集</button>
              <label
                >训练方式<select v-model="method">
                  <option value="scratch">从头训练</option>
                  <option value="tune">已有权重微调</option>
                </select></label
              >
              <label v-if="method === 'tune'"
                >初始模型<select v-model="baseModel" required>
                  <option v-for="m in initialOptions" :key="m.id" :value="m.id">
                    {{ m.name }} · {{ m.id }}
                  </option>
                </select></label
              >
            </template>
            <TrainingPlan v-if="profile.form" v-model="pipeline" :quick="quick" :tune="method === 'tune'" />
            <small v-if="pipeline.target === 'steering'">模型架构 · Steering CNN + GRU</small>
            <label v-else
              >模型架构<select v-model="settings.architecture" :disabled="method === 'tune'">
                <option v-for="(name, id) in state.architectures" :key="id" :value="id">{{ name }}</option>
              </select></label
            >
            <div class="fields">
              <label
                >模型名称<input placeholder="默认按版本命名" v-model.trim="title" maxlength="60"
              /></label>
              <label v-if="pipeline.method.startsWith('bc')"
                >训练轮数<input type="number" min="1" max="200" required v-model.number="epochs"
              /></label>
            </div>
            <details v-if="pipeline.method.startsWith('bc')">
              <summary>
                训练参数 · {{ settings.optimizer_name }} · {{ settings.objective }} ·
                {{ settings.learning_rate }}
              </summary>
              <div class="fields">
                <label
                  >优化器<select v-model="settings.optimizer_name">
                    <option>Adam</option>
                    <option>AdamW</option>
                  </select></label
                >
                <label
                  >损失函数<select v-model="settings.objective">
                    <option value="smooth_l1">Smooth L1</option>
                    <option v-if="pipeline.target !== 'steering'" value="mse">MSE</option>
                  </select></label
                >
                <label
                  >学习率<input
                    v-model.number="settings.learning_rate"
                    type="number"
                    required
                    step="any"
                    min="0.00000001"
                    max="0.1"
                /></label>
                <label
                  >批大小<input v-model.number="settings.batch_size" type="number" required min="1" max="128"
                /></label>
                <label
                  >训练种子<input
                    v-model.number="settings.seed"
                    type="number"
                    required
                    min="0"
                    max="2147483647"
                /></label>
              </div>
            </details>
            <label v-if="!quick" class="check"
              ><input type="checkbox" v-model="auto" />训练完成后自动评估</label
            >
          </template>
          <label v-else
            >评估模型<select v-model="selectedModel" required>
              <option v-for="m in models" :value="m.id" :key="m.id">{{ m.name }} · {{ m.id }}</option>
            </select></label
          >
          <div v-if="!trainMode" class="fields">
            <button type="button" :class="{ primary: formal }" @click="formal = true">正式验收</button>
            <button type="button" :class="{ primary: !formal }" @click="formal = false">普通评估</button>
          </div>
          <template v-if="isRelease">
            <label
              >验收环境<select v-model="release.mode">
                <option value="offline">仅离线</option>
                <option value="carla">仅 CARLA</option>
                <option value="both">离线与 CARLA 均需通过</option>
              </select></label
            >
            <div class="fields">
              <label
                >布局组数<input required min="1" max="100" type="number" v-model.number="release.pairs"
              /></label>
              <label
                >综合通过率 (%)<input
                  required
                  min="1"
                  max="100"
                  type="number"
                  v-model.number="release.threshold"
              /></label>
            </div>
            <label
              >验收起始种子<input
                required
                min="0"
                max="1000000000"
                type="number"
                v-model.number="release.seed"
            /></label>
            <div class="chart">
              <b
                >每个环境 {{ 2 * release.pairs }} 次，至少通过
                {{ Math.ceil((2 * release.pairs * release.threshold) / 100) }} 次</b
              >
              <small>每组左右弯各一次。启动验收会保存本方案的规则，并为本次任务留存快照。</small>
            </div>
            <small v-if="needsCarla">请使用本机空闲异步 CARLA 0.9.16 实例，任务会放置并清理测试锥桶。</small>
            <button type="button" :disabled="pending || running" @click="savePlan">保存验收规则</button>
          </template>
          <template v-else-if="!trainMode || auto">
            <label
              >评估环境<select v-model="plan.mode">
                <option value="offline">本地离线仿真</option>
                <option value="carla" :disabled="!state.carlaPort">
                  CARLA 0.9.16 · {{ state.carlaPort ? '本机端口 ' + state.carlaPort : '未配置 --carla-port' }}
                </option>
              </select></label
            >
            <small v-if="plan.mode === 'carla'">请使用空闲的异步测试实例。任务会创建并清理本次锥桶。</small>
            <div class="fields">
              <label
                >起始种子<input type="number" min="0" max="1000000000" required v-model.number="plan.seed"
              /></label>
              <label
                >测试对数<input type="number" min="1" max="100" required v-model.number="plan.pairs"
              /></label>
            </div>
          </template>
          <p v-if="needsCarla && !state.carlaPort" class="warn">
            本机未配置 CARLA 端口。可选择离线模式，或启用端口后重试。
          </p>
          <button
            class="primary stretch"
            :disabled="
              pending ||
              running ||
              (trainMode && !quick && (!dataset || (method === 'tune' && !baseModel))) ||
              (needsCarla && !state.carlaPort)
            "
          >
            <Play />{{
              running
                ? '任务运行中'
                : trainMode
                  ? auto
                    ? '开始训练并评估'
                    : '开始训练'
                  : isRelease
                    ? '开始正式验收'
                    : '开始闭环评估'
            }}
          </button>
        </form>
        <div class="card panel">
          <div class="paneltitle">
            <h2><Activity />{{ picked ? '任务详情' : '最近任务' }}</h2>
            <span class="tag" :class="detail.error ? 'danger' : 'sim'">{{ labels[detail.status] }}</span>
          </div>
          <template v-if="detail.run">
            <b>{{ detail.name }}</b><small
              >{{ time(detail.created) }} · {{ detail.run }}
              <template v-if="detail.version"> · {{ versionName(detail.version) }}</template></small
            >
            <div v-if="detail.phase">
              <b
                >阶段 {{ detail.phase_index }} / {{ detail.phase_count }} ·
                {{ detail.phase.toUpperCase() }}</b
              >
              <p v-if="detail.phase_progress">
                {{ detail.phase === 'ppo' ? '已采集决策步' : '已采集行程' }}
                {{ detail.phase_progress.join(' / ') }}
              </p>
              <button class="plain" v-for="s in detail.stages" :key="s.id" @click="openModel(s.id)">
                {{ s.name }} ↗
              </button>
            </div>
            <div class="spread">
              {{ detail.stage !== 'train' ? '评估进度' : detail.phase_progress ? '采集进度' : '训练轮次' }}
              <b>{{ progress.join(' / ') }}</b>
            </div>
            <progress :value="progress[0]" :max="progress[1]" />
            <small v-if="detail.test"
              >{{ modes[detail.test.mode] }} · 种子 {{ detail.test.seed }} · 已通过 {{ detail.passed }} /
              {{ detail.completed }} 次</small
            >
            <div class="chart" v-if="detail.formal">
              <b :class="{ warn: detail.status !== 'running' && detail.verdict !== 'passed' }">{{
                detail.status === 'running' ? '验收中' : verdicts[detail.verdict]
              }}</b>
              <p>每个环境 {{ detail.test.pairs * 2 }} 次 · 综合通过率 ≥ {{ detail.test.threshold }}%</p>
              <div v-for="r in reports.filter((r) => r.run === detail.run)" :key="r.id">
                {{ r.town || '离线' }} · {{ r.passed }} / {{ r.total }} · {{ verdicts[r.verdict] }}
              </div>
            </div>
            <div v-if="detail.losses?.length" class="chart">
              <small style="color: #087d70">训练损失 {{ detail.loss.toFixed(6) }}</small>
              <small style="color: #325fcc" v-if="detail.validation_losses?.length">
                · 验证损失 {{ detail.validation_losses.at(-1).toFixed(6) }}</small
              >
              <svg viewBox="0 0 400 100" v-if="detail.losses.length > 1">
                <path d="M0 30H400 M0 60H400 M0 90H400" stroke="#d7e2ea" stroke-dasharray="3 3" />
                <polyline fill="none" stroke="#0f907e" stroke-width="2.3" :points="curve(detail.losses)" />
                <polyline
                  v-if="detail.validation_losses?.length"
                  fill="none"
                  stroke="#325fcc"
                  stroke-width="2.3"
                  :points="curve(detail.validation_losses)"
                />
              </svg>
            </div>
            <div class="fields" v-if="detail.metrics?.network">
              <div
                v-for="[key, title] in [
                  ['ade_m', '验证 ADE'],
                  ['fde_m', '验证 FDE'],
                ]"
                :key="key"
              >
                <small>{{ title }}</small><strong class="metric"
                  >{{ detail.metrics.network[key].toFixed(4) }} m</strong
                >
              </div>
            </div>
            <p class="warn" v-if="detail.error">{{ detail.error }}</p>
            <small v-if="detail.settings"
              >{{
                detail.pipeline?.target === 'steering'
                  ? '转向 CNN + GRU'
                  : state.architectures[detail.settings.architecture || state.defaultArchitecture]
              }}
              · {{ detail.initialize_from ? '微调自 ' + modelName(detail.initialize_from) : '从头训练' }} ·
              <template v-if="detail.phase === 'ppo'"
                >PPO · Adam · 学习率 {{ detail.pipeline.ppo.learning_rate }} · 批量
                {{ detail.pipeline.ppo.batch }}</template
              >
              <template v-else
                >{{ detail.settings.optimizer_name }} · {{ detail.settings.objective }} · 学习率
                {{
                  detail.phase === 'dagger'
                    ? detail.pipeline.dagger.learning_rate
                    : detail.settings.learning_rate
                }}
                · 批量 {{ detail.settings.batch_size }}</template
              >
              · 种子 {{ detail.settings.seed }}</small
            >
            <button v-if="detail.trial && profile.form" @click="exportRecipe">导出试跑配置</button>
            <div class="row">
              <button v-if="detail.metrics" @click="openModel(detail.model)">查看模型</button
              ><button v-if="detail.report" @click="replay(detail.report)">评估回放<ExternalLink /></button>
            </div>
          </template>
          <div v-else class="empty"><ChartLine />提交任务后将显示进度和指标</div>
        </div>
      </div>
      <ReportReview v-if="!trainMode && reports.length" v-model="reportId" :reports="reports" />
      <div class="card tablebox" v-if="trainMode">
        <div class="paneltitle">
          <h2><History />任务记录</h2>
          <small>训练与评估 · {{ tasks.length }} 个任务</small>
        </div>
        <table v-if="tasks.length">
          <thead>
            <tr>
              <th>任务 / 模型</th>
              <th>数据集</th>
              <th>创建时间</th>
              <th>状态</th>
              <th>详情</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="t in tasks"
              :key="t.run"
              :class="{ highlight: t.run === detail.run }"
              @click="picked = t.run"
            >
              <td>
                <b>{{ t.name }}</b><small
                  >{{ t.version ? '训练 ' + t.epochs + ' 轮' : '评估' }} · {{ t.run }}</small
                >
              </td>
              <td>{{ t.version ? versionName(t.version) : '—' }}</td>
              <td>{{ time(t.created) }}</td>
              <td>
                {{ labels[t.status]
                }}<small v-if="t.formal && t.status !== 'running'">{{ verdicts[t.verdict] }}</small>
              </td>
              <td><button class="plain" @click="picked = t.run">查看</button></td>
            </tr>
          </tbody>
        </table>
        <p v-else>尚未提交任务</p>
      </div>
      <div v-else class="card tablebox">
        <div class="paneltitle">
          <h2><History />评估报告</h2>
          <small>通过数 / 测试数 · 净距按车身矩形估算</small>
        </div>
        <table v-if="reports.length">
          <thead>
            <tr>
              <th>模型 / 环境</th>
              <th>通过率</th>
              <th>左转</th>
              <th>右转</th>
              <th>最小净距</th>
              <th>复盘</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in reports" :key="r.id">
              <td>
                <b>{{ modelName(r.model) }}</b><small>{{
                  r.release ? '正式 · ' + verdicts[r.verdict] : '普通评估'
                }}</small
                ><small>{{ r.town || '离线' }} · 种子 {{ r.seed }} · {{ time(r.created) }}</small>
              </td>
              <td>
                <b>{{ rate(r) }}</b><small>{{ failures(r) || r.passed + ' / ' + r.total }}</small>
              </td>
              <td>{{ r.left.join(' / ') }}</td>
              <td>{{ r.right.join(' / ') }}</td>
              <td>{{ r.min_gap.toFixed(3) }} m</td>
              <td>
                <div class="row">
                  <button @click="reportId = r.id">详情</button>
                  <button @click="replay(r.id)">回放</button
                  ><button v-if="r.passed < r.total" @click="replay(r.id, true)">只看失败</button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
        <p v-else>运行一次评估后在此查看报告</p>
      </div>
    </template>
    <StageCharts v-if="fitModel?.pipeline" :key="fitModel.id" :model="fitModel" />
    <div v-if="fitModel?.metrics.network" class="card panel fit-panel">
      <div class="paneltitle">
        <h2><ChartLine />拟合评估 · {{ fitModel.name }}</h2>
        <div v-if="fitModel.metrics.history" class="row">
          <a :href="figure('fit.svg')" :download="fitModel.id + '-fit.svg'">下载 SVG</a>
          <a :href="figure('history.csv')" :download="fitModel.id + '-history.csv'">导出 CSV</a>
        </div>
      </div>
      <template v-if="fitModel.metrics.history">
        <div class="fit-scroll">
          <img :src="figure('fit.svg')" alt="训练和验证损失曲线与预测位置误差曲线" />
        </div>
        <small
          >若训练损失继续下降而验证损失持续上升，请检查过拟合。{{
            fitModel.metrics.test ? '测试集只评估最终权重。' : '本次未划分独立测试集。'
          }}</small
        >
      </template>
      <small v-else>该模型没有逐轮验证记录。重新训练后可查看拟合曲线。</small>
    </div>
  </div>
</template>
<style scoped>
.fit-panel {
  margin-top: 18px;
}
.fit-panel a {
  color: var(--green);
  font-size: 14px;
  font-weight: 600;
}
.fit-scroll {
  overflow-x: auto;
}
.fit-scroll img {
  width: 100%;
  min-width: 790px;
  display: block;
}
</style>
