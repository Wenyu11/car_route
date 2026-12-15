<script setup>
import { computed } from 'vue'
const props = defineProps({ report: Object })
const rows = computed(() =>
  [
    ['原始', props.report.original],
    ['不碰桶边界', props.report.boundary],
    ['净距推荐', props.report.recommended],
  ].filter((r) => r[1]),
)
function box(w) {
  const x = w.cones.map((p) => p[0]),
    y = w.cones.map((p) => -p[1])
  return [
    Math.min(...x) - 3,
    Math.min(...y) - 3,
    Math.max(...x) - Math.min(...x) + 6,
    Math.max(...y) - Math.min(...y) + 6,
  ].join(' ')
}
function transform([x, y, t]) {
  return 'translate(' + x + ' ' + -y + ') rotate(' + (-t * 180) / Math.PI + ')'
}
</script>
<template>
  <section class="card panel sizing">
    <h2>尺寸搜索 · {{ report.checked }} 组候选</h2>
    <p>
      按加长与加宽总量排序 · 步长 {{ report.step }} m · 目标净距 {{ (report.margin * 100).toFixed(0) }} cm
    </p>
    <div class="examples">
      <div v-for="[name, item] in rows" :key="name">
        <b>{{ name }}</b>
        <p>入口 {{ item.inner_length.join('–') }} m<br />宽度 {{ item.width.join('–') }} m</p>
        <svg :viewBox="box(item.worst)" role="img" :aria-label="name + '最小净距轨迹'">
          <circle
            v-for="([x, y], i) in item.worst.cones"
            :key="i"
            :cx="x"
            :cy="-y"
            :r="report.radius"
            fill="#ec9248"
          />
          <rect
            v-for="p in item.worst.path.filter((_, i) => i % 6 === 0)"
            :transform="transform(p)"
            :width="report.body[0]"
            :height="report.body[1]"
            :x="report.body[2] - report.body[0] / 2"
            :y="-report.body[1] / 2"
            fill="#078a7620"
          />
          <polyline
            fill="none"
            stroke="#058474"
            stroke-width=".1"
            :points="item.worst.path.map(([x, y]) => x + ',' + -y).join(' ')"
          />
          <rect
            :transform="transform(item.worst.path[item.worst.danger])"
            :width="report.body[0]"
            :height="report.body[1]"
            :x="report.body[2] - report.body[0] / 2"
            :y="-report.body[1] / 2"
            fill="none"
            stroke="#c8354d"
            stroke-width=".09"
          />
        </svg>
        <small
          >{{ item.count }} 次预检 · {{ item.worst.direction }} ·
          {{ (100 * item.worst.min_gap).toFixed(2) }} cm</small
        >
      </div>
    </div>
    <small>红框标出最小净距附近的车身。失败候选在首项不合格时停止。结果仅适用于当前专家与抽样条件。</small>
    <p v-if="!report.recommended" class="warn">
      搜索范围内未找到合格尺寸，保留草稿。{{ Object.keys(report.failures).join('、') }}
    </p>
    <p v-else-if="report.recommended.delta.some(Boolean)">已填入草稿，原方案不变。另存后独立验收。</p>
    <p v-else>原始场景满足净距要求。</p>
  </section>
</template>
<style scoped>
.sizing {
  margin-top: 16px;
}
.examples {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 14px;
}
.examples > div {
  background: #f4f8fb;
  border-radius: 10px;
  padding: 14px;
}
.examples svg {
  width: 100%;
  height: 200px;
}
</style>
