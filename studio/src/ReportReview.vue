<script setup>
import { computed, ref, watch } from 'vue'
import { ChartLine } from '@lucide/vue'
import { modelName, rate, state, statuses, time } from './workspace'

const props = defineProps({ reports: { type: Array, required: true } })
const selected = defineModel({ type: String })
const panel = ref(null)
const reference = ref('')
const report = computed(() => props.reports.find((r) => r.id === selected.value) || props.reports[0])
const other = computed(() => props.reports.find((r) => r.id === reference.value))
const comparable = computed(() =>
  Boolean(report.value.comparison_key && report.value.comparison_key === other.value?.comparison_key),
)
const modelFor = (r) => state.value.models.find((m) => m.id === r.model)
const name = (r) => [modelName(r.model), r.town || '离线', r.seed, time(r.created), r.id].join(' · ')
const href = (file) =>
  '/api/reports/' + report.value.id + '/' + file + '?profile=' + encodeURIComponent(state.value.profile)
const pct = (v) => (100 * v).toFixed(1) + '%'
const metres = (v) => (v === undefined ? '—' : v.toFixed(4) + ' m')
const metrics = (r) => modelFor(r)?.metrics
const splits = [
  ['validation', '验证集'],
  ['holdout', '独立测试集'],
]
function matchSplit(split) {
  const hashes = modelFor(report.value)?.split_hashes
  return Boolean(hashes?.[split] && hashes[split] === modelFor(other.value)?.split_hashes?.[split])
}
function splitMetrics(r, split) {
  const m = metrics(r)
  const metrics = split === 'validation' ? m : m?.test
  return metrics?.network || metrics?.steering
}
function angleMetrics(r, split) {
  return splitMetrics(r, split)?.mae_deg !== undefined
}
function sameOutput(split) {
  return (
    splitMetrics(report.value, split) &&
    splitMetrics(other.value, split) &&
    angleMetrics(report.value, split) === angleMetrics(other.value, split)
  )
}
watch(selected, (key) => {
  if (key) panel.value?.scrollIntoView({ block: 'start' })
})
watch(
  () => report.value.id,
  () => {
    reference.value = ''
  },
)
</script>
<template>
  <section class="card panel report-review" ref="panel">
    <div class="paneltitle">
      <h2><ChartLine />闭环结果与模型对比</h2>
      <div class="row">
        <a :href="href('summary.json')" download>下载 JSON 摘要</a>
        <a :href="href('cases.csv')" download>导出场次 CSV</a>
      </div>
    </div>
    <div class="fields">
      <label
        >当前报告<select :value="report.id" @change="selected = $event.target.value">
          <option v-for="r in reports" :value="r.id" :key="r.id">{{ name(r) }}</option>
        </select></label
      >
      <label
        >对照报告<select v-model="reference">
          <option value="">选择一份历史报告</option>
          <option v-for="r in reports.filter((x) => x.id !== report.id)" :value="r.id" :key="r.id">
            {{ name(r) }}
          </option>
        </select></label
      >
    </div>
    <div class="numbers">
      <div>
        <small>综合通过率</small><b>{{ rate(report) }}</b
        ><small>{{ report.passed }} / {{ report.total }} 次</small>
      </div>
      <div>
        <small>最小净距</small><b>{{ metres(report.min_gap) }}</b
        ><small>车身到锥桶</small>
      </div>
      <div>
        <small>净距第 5 百分位</small><b>{{ metres(report.p05_gap) }}</b
        ><small>含失败场次</small>
      </div>
      <div>
        <small>净距中位数</small><b>{{ metres(report.median_gap) }}</b
        ><small>均值 {{ metres(report.mean_gap) }}</small>
      </div>
    </div>
    <div v-if="report.controls" class="numbers">
      <div>
        <small>平均累计请求变化</small>
        <b>{{ report.controls.mean_total_change_deg.toFixed(1) }}°</b>
        <small>逐轮绝对变化量之和</small>
      </div>
      <div>
        <small>最大执行轮角变化率</small>
        <b>{{ report.controls.max_wheel_rate_deg_s?.toFixed(2) ?? '—' }}°/s</b>
        <small>请求角或执行速率越界 {{ report.controls.limit_violations }} 次</small>
      </div>
      <div>
        <small>接近转角上限或下限</small>
        <b>{{ pct(report.controls.near_lock_rate) }}</b>
        <small>距限值不超过 0.1° 的转向轮请求</small>
      </div>
      <div v-if="report.controls.decisions">
        <small>偏离几何建议的决策</small>
        <b>{{ report.controls.changed }} / {{ report.controls.decisions }}</b>
        <small>仅统计可选择的起转和回正时刻</small>
      </div>
      <div v-if="report.controls.inference_p95_ms != null">
        <small>单帧模型推理 P95</small>
        <b>{{ report.controls.inference_p95_ms.toFixed(2) }} ms</b>
        <small>含策略动作，排除仿真及场景通信</small>
      </div>
    </div>
    <small v-if="report.layout_interval95"
      >{{ report.layout_count }} 组布局 · 通过率 95% 保守区间
      {{ report.layout_interval95.map(pct).join(' – ') }}（假设布局相互独立）</small
    >
    <p v-if="report.release">
      本环境验收 · 要求 {{ report.release.threshold }}% ·
      {{ report.verdict === 'passed' ? '达标' : report.verdict === 'failed' ? '未达标' : '未完成' }} ·
      整体结论见对应任务
    </p>
    <div class="row" v-if="report.passed !== report.total">
      <span v-for="(count, reason) in report.failures" :key="reason" class="tag danger"
        >{{ statuses[reason] || reason }} {{ count }}</span
      >
    </div>
    <template v-if="other">
      <p class="warn" v-if="!comparable">
        条件不同或历史报告缺少信息，无法直接比较。请用相同车型、控制器、环境和布局重新评估。
      </p>
      <template v-else>
        <b
          >同条件比较 · 当前相对对照
          {{ ((report.passed / report.total - other.passed / other.total) * 100).toFixed(2) }} 个百分点</b
        >
        <div class="bar" v-for="(r, i) in [report, other]" :key="r.id">
          <span>{{ i ? '对照' : '当前' }} · {{ modelName(r.model) }}</span>
          <div>
            <i :style="{ width: pct(r.passed / r.total), background: i ? '#4163b2' : '#087d70' }"></i>
          </div>
          <span>{{ rate(r) }} · 最小净距 {{ metres(r.min_gap) }}</span>
        </div>
        <div v-for="[split, label] in splits" :key="split">
          <small v-if="!matchSplit(split)">{{ label }}指纹不同或缺失，跳过该组开环对比。</small>
          <small v-else-if="!sameOutput(split)">{{ label }}缺少同类开环指标，仅比较闭环结果。</small>
          <template v-else-if="angleMetrics(report, split)">
            <b>{{ label }} · 请求角 MAE / RMSE / 最大误差</b>
            <p v-for="(r, i) in [report, other]" :key="r.id">
              {{ i ? '对照' : '当前' }} ·
              {{
                ['mae_deg', 'rmse_deg', 'max_deg']
                  .map((k) => splitMetrics(r, split)[k].toFixed(3) + '°')
                  .join(' / ')
              }}
            </p>
          </template>
          <template v-else>
            <b>{{ label }} · ADE / FDE / RMSE</b>
            <p v-for="(r, i) in [report, other]" :key="r.id">
              {{ i ? '对照' : '当前' }} ·
              {{ ['ade_m', 'fde_m', 'rmse_m'].map((k) => metres(splitMetrics(r, split)?.[k])).join(' / ') }}
            </p>
          </template>
        </div>
      </template>
    </template>
  </section>
</template>
<style scoped>
.report-review {
  margin: 18px 0;
  scroll-margin-top: 84px;
}
.report-review a {
  color: var(--green);
  font-size: 14px;
  font-weight: 600;
}
.report-review label,
.report-review select {
  min-width: 0;
  max-width: 100%;
}
.numbers {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(164px, 1fr));
  gap: 12px;
}
.numbers div {
  display: grid;
  gap: 7px;
  background: #f4f8fa;
  border-radius: 10px;
  padding: 15px;
}
.numbers b {
  font-size: 22px;
  font-variant-numeric: tabular-nums;
}
.bar {
  display: grid;
  grid-template-columns: 1fr 2fr 1.4fr;
  gap: 14px;
  align-items: center;
  font-size: 14px;
}
.bar div,
.bar i {
  height: 10px;
  display: block;
  border-radius: 8px;
  background: #e9eff3;
}
.paneltitle {
  flex-wrap: wrap;
}
</style>
