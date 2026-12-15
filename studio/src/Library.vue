<script setup>
import { ref, computed, watch } from 'vue'
import {
  Plus,
  FileUp,
  Archive,
  ArchiveRestore,
  Search,
  ArrowRight,
  PenLine,
  Save,
  X,
  FolderOpen,
  RotateCcw,
  Database,
  Route,
  ChartLine,
} from '@lucide/vue'
import Trajectory from './Trajectory.vue'
import StageCharts from './StageCharts.vue'
const corrections = computed(() => state.value.models.filter((m) => m.detail?.collected).reverse())
const round = ref('')
const showCorrections = ref(false)
const correction = computed(() => corrections.value.find((r) => r.id === round.value) || corrections.value[0])
import {
  state,
  act,
  notify,
  pending,
  version,
  review,
  navigate,
  versionName,
  statuses,
  api,
  sync,
  error,
  selectedModel,
  running,
  modelName,
} from './workspace'
const sources = { all: '全部', sim: '仿真', real: '实车', eval: '评估回放', archived: '归档' }
const source = ref('all'),
  query = ref(''),
  filter = ref(''),
  report = ref('')
const active = ref(''),
  data = ref(null),
  split = ref({}),
  modal = ref(''),
  note = ref(''),
  file = ref(null)
const name = ref(''),
  count = ref(4),
  first = ref(0),
  marked = ref([])
const listings = computed(() => state.value.drives)
const current = computed(() => listings.value.find((d) => d.key === active.value))
const base = computed(() =>
  listings.value.filter((d) =>
    source.value === 'archived'
      ? d.archived
      : !d.archived && (source.value === 'all' ? d.source !== 'eval' : d.source === source.value),
  ),
)
const shown = computed(() =>
  base.value.filter(
    (d) =>
      [d.key, d.note, d.origin, d.seed].join(' ').toLowerCase().includes(query.value.toLowerCase().trim()) &&
      (!report.value || d.report === report.value) &&
      (!filter.value ||
        (filter.value === 'failed' && d.reason !== 'success') ||
        (filter.value === 'success' && d.reason === 'success') ||
        (filter.value === 'issue' && (!d.windows || d.gaps || d.empty)) ||
        (filter.value === 'usable' && d.windows > 0) ||
        (filter.value === 'supplement' && d.key.includes('@'))),
  ),
)
const ready = computed(() => shown.value.filter((d) => d.windows && !d.archived).map((d) => d.key))
const roles = (role) => Object.keys(split.value).filter((k) => split.value[k] === role)
const train = computed(() => roles('train')),
  valid = computed(() => roles('validation')),
  holdout = computed(() => roles('holdout'))
const ids = computed(() =>
  marked.value.length ? marked.value.filter((k) => ready.value.includes(k)) : ready.value,
)
const archived = computed(() => source.value === 'archived')
const evaluation = computed(() => source.value === 'eval')
const selection = computed(() => (marked.value.length ? marked.value : [active.value]))
const selectable = computed(() => shown.value.map((d) => d.key))
const versions = computed(() =>
  Object.keys(state.value.versions).sort((a, b) =>
    state.value.versionInfo[b].created.localeCompare(state.value.versionInfo[a].created),
  ),
)
function switchSource(next) {
  source.value = next
  report.value = ''
  filter.value = ''
  query.value = ''
  marked.value = []
}
watch(review, (r) => {
  if (r) {
    switchSource('eval')
    report.value = r.id
    filter.value = r.failed ? 'failed' : ''
    review.value = null
  }
})
watch(
  shown,
  (list) => {
    marked.value = marked.value.filter((k) => list.some((d) => d.key === k))
    if (!list.some((d) => d.key === active.value)) active.value = list[0]?.key || ''
  },
  { immediate: true },
)
let ticket = 0
watch(
  active,
  async (id) => {
    const t = ++ticket
    data.value = null
    if (!id) return
    try {
      const resp = await api('drive?key=' + encodeURIComponent(id))
      if (ticket === t) data.value = resp
    } catch (e) {
      error.value = e.message
    }
  },
  { immediate: true },
)
function setRole(keys, role) {
  for (const k of keys) split.value[k] = role
  version.value = ''
}
function restore() {
  const v = state.value.versions[version.value]
  split.value = v
    ? Object.fromEntries(
        ['train', 'validation', 'holdout'].flatMap((role) => (v[role] || []).map((k) => [k, role])),
      )
    : {}
}
restore()
watch(version, (id) => {
  if (id) restore()
})
function autoSplit(threeWay) {
  // 同一布局的左右镜像和补充示范进入同一分组，防止场景泄漏。
  const groups = [...new Set(ids.value.map((k) => k.split('@')[0]))]
  if (groups.length < (threeWay ? 3 : 2)) return notify('可用场景数少于分组数')
  const end = groups.length - (threeWay ? Math.max(1, Math.floor(groups.length / 10)) : 0)
  const cut = Math.min(end - 1, Math.floor(0.8 * groups.length))
  const mapping = new Map(groups.map((k, i) => [k, i < cut ? 'train' : i < end ? 'validation' : 'holdout']))
  for (const key of ids.value) setRole([key], mapping.get(key.split('@')[0]))
}
function open(type) {
  if (
    type === 'predict' &&
    !state.value.architectures[state.value.models.find((m) => m.id === selectedModel.value)?.architecture]
  )
    selectedModel.value = 'baseline'
  file.value = null
  note.value = marked.value.length ? '' : current.value?.note || ''
  name.value = ''
  modal.value = type
  if (type === 'generate')
    first.value = listings.value.reduce(
      (n, d) => (/^sim\/\d+$/.test(d.key) ? Math.max(n, Number(d.key.slice(4)) + 1) : n),
      1000,
    )
}
function submit() {
  act(async () => {
    const kind = modal.value
    if (kind === 'predict') {
      const key = active.value
      const model = selectedModel.value
      const result = await api('predict/' + model, { key })
      if (active.value === key) {
        const frames = data.value.frames.map((f) => ({ ...f, predicted_xy: result.paths[f.ts_us] }))
        data.value = {
          frames,
          vehicle: state.value.vehicle,
          comparison: { model, ade: result.ade_m, fde: result.fde_m, rmse: result.rmse_m },
        }
      }
    } else if (kind === 'save') {
      const result = await api('sets', {
        fingerprint: state.value.fingerprint,
        name: name.value,
        train: train.value,
        validation: valid.value,
        holdout: holdout.value,
      })
      await sync()
      version.value = result.id
      notify('已保存版本 · ' + versionName(result.id))
    } else if (kind === 'note' || kind === 'archive') {
      const keys = selection.value.slice()
      await api('library/edit', {
        keys,
        ...(kind === 'note' ? { note: note.value.trim() } : { archived: !archived.value }),
      })
      if (kind === 'archive' && !archived.value) setRole(keys, '')
      marked.value = []
      await sync()
      notify('已更新 ' + keys.length + ' 条行程')
    } else {
      const body =
        kind === 'generate'
          ? { first: first.value, count: count.value }
          : kind === 'import'
            ? file.value
            : { key: active.value }
      if (!body) return
      const result = await api('library/' + kind, body)
      await sync()
      switchSource(kind === 'import' ? 'real' : 'sim')
      active.value = result.keys[0]
      notify('新增 ' + result.keys.length + ' 条行程')
    }
    modal.value = ''
  })
}
const titles = {
  generate: '生成仿真行程',
  import: '导入实车数据',
  note: '编辑标注',
  archive: '更新归档状态',
  save: '保存数据集版本',
  rebuild: '生成同场景专家示范',
  predict: '单行程预测对比',
}
</script>
<template>
  <div>
    <div class="pagehead">
      <div>
        <h1>数据管理</h1>
        <p>
          {{ listings.filter((d) => d.source !== 'eval' && !d.archived).length }} 条在库行程 <span>·</span>
          {{
            listings
              .filter((d) => !d.archived)
              .reduce((n, d) => n + d.windows, 0)
              .toLocaleString()
          }}
          个可用窗口 <span>·</span> {{ versions.length }} 个数据集版本
        </p>
      </div>
      <div class="row">
        <button @click="open('import')"><FileUp />导入实车</button
        ><button class="primary" @click="open('generate')"><Plus />生成仿真</button>
      </div>
    </div>
    <details v-if="correction" class="card panel" @toggle="showCorrections = $event.target.open">
      <summary>DAgger 纠正样本 · {{ corrections.length }} 批</summary>
      <p>采集时的专家纠正只用于对应任务的训练。原始行程和验证、测试集保持不变。</p>
      <label
        >选择采集批次<select v-model="round">
          <option v-for="r in corrections" :value="r.id" :key="r.id">{{ r.name }} · {{ r.id }}</option>
        </select></label
      >
      <StageCharts v-if="showCorrections" :model="correction" :key="correction.id" />
    </details>
    <div class="library">
      <div class="card catalog">
        <div class="navtabs">
          <button
            v-for="(title, id) in sources"
            :key="id"
            :class="{ selected: source === id }"
            @click="switchSource(id)"
          >
            {{ title }}
          </button>
        </div>
        <div class="filters">
          <label class="search"
            ><Search /><input aria-label="搜索行程编号" v-model="query" placeholder="搜索行程、标注或种子"
          /></label>
          <select aria-label="质量筛选" v-model="filter">
            <option value="">{{ evaluation ? '全部结果' : '全部质量' }}</option>
            <template v-if="evaluation"
              ><option value="failed">未通过</option>
              <option value="success">通过</option></template
            >
            <template v-else
              ><option value="usable">有效窗口</option>
              <option value="issue">需检查</option>
              <option value="supplement">补充示范</option></template
            >
          </select>
        </div>
        <select class="reportSelect" v-if="evaluation" v-model="report" aria-label="评估报告">
          <option value="">所有评估报告</option>
          <option v-for="r in state.reports" :key="r.id" :value="r.id">{{ r.name }} · {{ r.id }}</option>
        </select>
        <div class="listhead">
          <label
            ><input
              v-if="!evaluation"
              type="checkbox"
              aria-label="选择筛选结果"
              :checked="shown.length > 0 && marked.length === shown.length"
              @change="marked = $event.target.checked ? selectable : []"
            />
            {{ marked.length ? '已选 ' + marked.length : '行程 ' + shown.length }}</label
          >
          <div class="row" v-if="marked.length">
            <button @click="open('note')">标注</button
            ><button @click="open('archive')">{{ archived ? '恢复' : '归档' }}</button>
          </div>
          <span v-else>{{ evaluation ? '净距 / 结果' : archived ? '归档状态' : '数据分组' }}</span>
        </div>
        <div class="scroll">
          <article v-for="d in shown" :key="d.key" :class="{ chosen: active === d.key }">
            <input
              v-if="!evaluation"
              type="checkbox"
              :aria-label="'勾选 ' + d.key"
              :value="d.key"
              v-model="marked"
            />
            <button class="entry" @click="active = d.key" :title="d.note || d.key">
              <b
                ><span class="tag" :class="d.source">{{
                  evaluation ? (d.direction === 'left' ? '左转' : '右转') : sources[d.source]
                }}</span>
                {{ evaluation ? '#' + d.seed : d.key.split('/')[1] }}
                <small v-if="d.note">{{ d.note }}</small></b
              >
              <small
                >{{ d.frames }} 帧 · {{ evaluation ? d.gap.toFixed(3) + ' m' : d.windows + ' 个窗口' }}
                <em v-if="d.gaps || d.empty || (!evaluation && !d.windows)">需检查</em></small
              >
            </button>
            <span v-if="evaluation" class="tag" :class="d.reason === 'success' ? 'sim' : 'danger'">{{
              statuses[d.reason] || d.reason
            }}</span>
            <select
              v-else-if="d.windows && !archived"
              :aria-label="d.key"
              :value="split[d.key] || ''"
              @change="setRole([d.key], $event.target.value)"
            >
              <option value="">未分组</option>
              <option value="train">训练</option>
              <option value="validation">验证</option>
              <option value="holdout">测试</option>
            </select>
            <small v-else>{{ archived ? '已归档' : '只读' }}</small>
          </article>
          <div class="empty" v-if="!shown.length">
            <FolderOpen />{{
              source === 'real' && !base.length ? '未加载实车数据，请导入 JSONL' : '没有匹配的行程'
            }}
          </div>
        </div>
        <div class="bulk" v-if="!archived && !evaluation">
          <small>{{ marked.length ? '勾选行程' : '筛选结果' }}</small>
          <button @click="autoSplit(true)" :disabled="ids.length < 3" title="训练、验证、测试">
            8:1:1 划分</button
          ><button @click="autoSplit(false)" :disabled="ids.length < 2">8:2 划分</button>
          <button
            v-for="[role, title] in [
              ['train', '训练'],
              ['validation', '验证'],
              ['holdout', '测试'],
              ['', '移除'],
            ]"
            :key="role"
            @click="
              setRole(
                ids.filter((k) => ready.includes(k)),
                role,
              )
            "
            :disabled="!ids.length"
          >
            {{ title }}
          </button>
        </div>
      </div>
      <section class="card detail">
        <template v-if="current">
          <div class="detailhead">
            <h2><Route /> {{ evaluation ? '回放 #' + current.seed : current.key }}</h2>
            <button v-if="evaluation && current.rebuild" @click="open('rebuild')"><Plus />补充示范</button>
            <div class="row" v-if="!evaluation && !marked.length">
              <button class="plain" :disabled="!current.windows || !data || running" @click="open('predict')">
                <ChartLine />预测对比
              </button>
              <button class="plain" @click="open('note')"><PenLine />标注</button>
              <button class="plain" @click="open('archive')">
                <component :is="archived ? ArchiveRestore : Archive" />{{ archived ? '恢复' : '归档' }}
              </button>
            </div>
          </div>
          <div class="subinfo" v-if="!evaluation">
            {{ current.duration.toFixed(1) }} 秒 · {{ current.windows }} 个窗口 · {{ current.gaps }} 个断点 ·
            {{ current.empty }} 个空帧 <b>{{ current.note || current.origin }}</b>
          </div>
          <div class="subinfo" v-else>
            {{ state.reports.find((r) => r.id === current.report)?.name }} ·
            {{ data?.site?.town || '离线' }} · {{ statuses[current.reason] || current.reason }}
          </div>
          <div class="compare" v-if="data?.comparison">
            <span>开环 · {{ modelName(data.comparison.model) }}</span>
            <b>ADE {{ data.comparison.ade.toFixed(4) }} m</b>
            <b>FDE {{ data.comparison.fde.toFixed(4) }} m</b>
            <b>RMSE {{ data.comparison.rmse.toFixed(4) }} m</b>
            <button
              class="icon"
              aria-label="清除预测对比"
              @click="data = { frames: data.frames.map(({ predicted_xy, ...f }) => f) }"
            >
              <X />
            </button>
          </div>
          <Trajectory
            :key="active + (data?.comparison?.model || '')"
            v-if="data?.frames.length"
            :data="data"
          />
          <div class="empty" v-else>加载中…</div>
        </template>
        <div class="empty" v-else><Route />选择行程查看轨迹</div>
      </section>
    </div>
    <div class="card splitbar">
      <div class="row">
        <Database /><b>数据集</b>
        <select v-model="version" @change="restore" aria-label="已保存版本">
          <option value="">当前草稿</option>
          <option v-for="id in versions" :key="id" :value="id">
            {{ versionName(id) }} · {{ id.slice(0, 5) }}
          </option>
        </select>
        <span
          >训练 <b>{{ train.length }}</b></span
        ><span
          >验证 <b>{{ valid.length }}</b></span
        ><span
          >测试 <b>{{ holdout.length }}</b></span
        >
        <button
          class="icon"
          title="清空当前分组"
          aria-label="清空当前分组"
          @click="
            () => {
              version = ''
              split = {}
            }
          "
        >
          <RotateCcw />
        </button>
      </div>
      <div class="row">
        <button @click="open('save')" :disabled="!train.length || !valid.length"><Save />保存训练集</button>
        <button class="primary" :disabled="!version" @click="navigate('train')">
          配置训练<ArrowRight />
        </button>
      </div>
    </div>
    <div v-if="modal" class="overlay" @click.self="!pending && (modal = '')">
      <form class="card dialog" @submit.prevent="submit" role="dialog" :aria-label="titles[modal]">
        <h2>
          {{ titles[modal]
          }}<button type="button" class="icon" :disabled="pending" @click="modal = ''"><X /></button>
        </h2>
        <template v-if="modal === 'generate'">
          <p>使用当前车型与严格直角弯配置，按编号交替生成左右转示范。</p>
          <label
            >起始编号<input type="number" required min="0" max="1000000000" v-model.number="first"
          /></label>
          <label>行程数<input type="number" min="1" max="100" required v-model.number="count" /></label>
        </template>
        <template v-if="modal === 'import'">
          <p v-if="!state.allowReal">
            当前输出位置在仓库内。使用 --out 指定仓库外受控目录并重启，再导入实车数据。
          </p>
          <template v-else
            ><p>仅选择已脱敏的 DR 行程。数据保存在本机工作目录，导入前请确认该位置获准存放实车数据。</p>
            <code>{{ state.workspace }}</code>
            <label
              >JSONL 文件 · UTF-8 · 最大 64 MiB<input
                required
                type="file"
                accept=".jsonl"
                @change="file = $event.target.files[0]"
            /></label>
            <small
              >每行提供 episode_id、ts_us、rear_pose_dr、cones_dr。重复编号或时间错序将拒绝整批导入。</small
            >
          </template>
        </template>
        <template v-if="modal === 'note'"
          ><label
            >标注 {{ selection.length }} 条行程<input
              v-model="note"
              maxlength="120"
              placeholder="例如 短入口 · 右转 · 需复查" /></label
          ><small>将替换所选行程的现有标注，留空可清除。</small></template
        >
        <p v-if="modal === 'archive'">
          {{ archived ? '恢复' : '归档' }} {{ selection.length }} 条行程。原始数据和已保存版本保持不变。
        </p>
        <template v-if="modal === 'save'"
          ><label>版本名称<input v-model="name" maxlength="60" placeholder="例如 短入口基线 V1" /></label>
          <p>
            {{ train.length }} 条训练 · {{ valid.length }} 条验证 ·
            {{ holdout.length }} 条测试。验证集每轮评估，测试集只评估最终权重。
          </p></template
        >
        <p v-if="modal === 'rebuild'">
          按当前评估布局与初始位姿重新运行专家控制器。仅将成功的示范加入仿真库。训练使用后，后续独立评估需更换种子。
        </p>
        <template v-if="modal === 'predict'">
          <label
            >预测模型<select v-model="selectedModel">
              <option
                v-for="m in state.models.filter((x) => state.architectures[x.architecture])"
                :key="m.id"
                :value="m.id"
              >
                {{ m.name }} · {{ m.id }}
              </option>
            </select></label
          >
          <p>
            在本机对比未来 2
            秒的预测轨迹与已记录的后轴实迹。仅统计完整窗口，未划分的行程也可查看。该误差不能代表闭环通过率。
          </p>
        </template>
        <div class="row end">
          <button type="button" :disabled="pending" @click="modal = ''">取消</button
          ><button class="primary" :disabled="pending || (modal === 'import' && (!state.allowReal || !file))">
            {{ pending ? '处理中…' : '确认' }}
          </button>
        </div>
      </form>
    </div>
  </div>
</template>
