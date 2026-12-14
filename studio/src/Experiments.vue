<script setup>
import { computed, ref, watch } from 'vue'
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
const reports = computed(() => [...state.value.reports].reverse())
const models = computed(() => [...state.value.models].reverse())
const model = computed(() => models.value.find((m) => m.id === selectedModel.value))
const tasks = computed(() => [...state.value.jobs].sort((a, b) => b.created.localeCompare(a.created)))
const detail = computed(() => tasks.value.find((x) => x.run === picked.value) || job.value)
const trainMode = computed(() => page.value === 'train')
const progress = computed(() =>
  detail.value.stage === 'train'
    ? [detail.value.epoch, detail.value.epochs]
    : [detail.value.completed, detail.value.test?.pairs * 2],
)
const curve = computed(() => {
  const points = detail.value.losses || []
  const peak = Math.max(...points, 1e-12)
  return points
    .map((v, i) => 5 + (390 * i) / Math.max(1, points.length - 1) + ',' + (92 - (84 * v) / peak))
    .join(' ')
})
watch(
  () => job.value.run,
  () => (picked.value = ''),
)
function run() {
  picked.value = ''
  if (trainMode.value)
    startJob('train/' + version.value, {
      name: title.value,
      epochs: epochs.value,
      test: auto.value ? plan : null,
    })
  else startJob('evaluate/' + selectedModel.value, plan)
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
        <p>按完整行程训练后轴轨迹模型，预测未来 2 秒的 20 个位置</p>
      </div>
      <div v-if="page === 'models'">
        <h1>模型库</h1>
        <p>{{ models.length }} 个可用模型 · 选择模型查看验证误差与闭环表现</p>
      </div>
      <div v-if="page === 'evaluate'">
        <h1>闭环评估</h1>
        <p>
          左右弯成对测试 · {{ state.vehicle.steering ? '四轮独立转向' : '前轮转向' }} · 车速
          {{ state.scenario.speed }} m/s
        </p>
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
              <th>训练 / 验证</th>
              <th>平均误差 ADE</th>
              <th>末点误差 FDE</th>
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
              <td>{{ m.metrics.train_drives }} / {{ m.metrics.validation_drives }}</td>
              <td>{{ m.metrics.network.ade_m.toFixed(4) }}</td>
              <td>{{ m.metrics.network.fde_m.toFixed(4) }}</td>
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
            <button
              v-if="model.version && state.versions[model.version]"
              @click="
                () => {
                  version = model.version
                  navigate('train')
                }
              "
            >
              复用训练集
            </button>
          </div>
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
            <label
              >数据集版本<select required v-model="version" aria-label="训练数据集">
                <option value="">请选择已保存的数据集</option>
                <option v-for="id in versions" :key="id" :value="id">
                  {{ versionName(id) }} · {{ id.slice(0, 5) }}
                </option>
              </select></label
            >
            <small v-if="dataset"
              >{{ dataset.train.length }} 条训练 · {{ dataset.validation.length }} 条验证 · 库指纹
              {{ dataset.fingerprint.slice(0, 12) }}</small
            >
            <button type="button" v-else @click="navigate('library')">前往划分并保存数据集</button>
            <div class="fields">
              <label
                >模型名称<input placeholder="默认按版本命名" v-model.trim="title" maxlength="60"
              /></label>
              <label
                >训练轮数<input type="number" min="1" max="200" required v-model.number="epochs"
              /></label>
            </div>
            <label class="check"><input type="checkbox" v-model="auto" />训练完成后自动评估</label>
          </template>
          <label v-else
            >评估模型<select v-model="selectedModel" required>
              <option v-for="m in models" :value="m.id" :key="m.id">{{ m.name }} · {{ m.id }}</option>
            </select></label
          >
          <template v-if="!trainMode || auto">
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
          <button class="primary stretch" :disabled="pending || running || (trainMode && !dataset)">
            <Play />{{
              running ? '任务运行中' : trainMode ? (auto ? '开始训练并评估' : '开始训练') : '开始闭环评估'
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
            <div class="spread">
              {{ detail.stage === 'train' ? '训练轮次' : '评估进度' }} <b>{{ progress.join(' / ') }}</b>
            </div>
            <progress :value="progress[0]" :max="progress[1]" />
            <small v-if="detail.test"
              >{{ detail.test.mode === 'offline' ? '离线' : 'CARLA' }} · 种子 {{ detail.test.seed }} · 已通过
              {{ detail.passed }} / {{ detail.completed }} 次</small
            >
            <div v-if="detail.losses?.length" class="chart">
              <small>训练损失 {{ detail.loss.toFixed(6) }}</small>
              <svg viewBox="0 0 400 100" v-if="detail.losses.length > 1">
                <path d="M0 30H400 M0 60H400 M0 90H400" stroke="#d7e2ea" stroke-dasharray="3 3" />
                <polyline fill="none" stroke="#0f907e" stroke-width="2.3" :points="curve" />
              </svg>
            </div>
            <div class="fields" v-if="detail.metrics">
              <div
                v-for="[key, title] in [
                  ['ade_m', '平均误差'],
                  ['fde_m', '末点误差'],
                ]"
                :key="key"
              >
                <small>{{ title }}</small><strong class="metric"
                  >{{ detail.metrics.network[key].toFixed(4) }} m</strong
                >
              </div>
            </div>
            <p class="warn" v-if="detail.error">{{ detail.error }}</p>
            <div class="row">
              <button v-if="detail.metrics" @click="openModel(detail.model)">查看模型</button
              ><button v-if="detail.report" @click="replay(detail.report)">评估回放<ExternalLink /></button>
            </div>
          </template>
          <div v-else class="empty"><ChartLine />提交任务后将显示进度和指标</div>
        </div>
      </div>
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
              <td>{{ labels[t.status] }}</td>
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
                <b>{{ modelName(r.model) }}</b><small
                  >{{ r.town || '离线' }} · 种子 {{ r.seed }} · {{ time(r.created) }}</small
                >
              </td>
              <td>
                <b>{{ rate(r) }}</b><small>{{ failures(r) || r.passed + ' / ' + r.total }}</small>
              </td>
              <td>{{ r.left.join(' / ') }}</td>
              <td>{{ r.right.join(' / ') }}</td>
              <td>{{ r.min_gap.toFixed(3) }} m</td>
              <td>
                <div class="row">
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
  </div>
</template>
