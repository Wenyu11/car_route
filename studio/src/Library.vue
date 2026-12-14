<script setup>
import { computed, ref, watch, nextTick } from 'vue'
import { Search, SlidersHorizontal, X, BookmarkCheck, Flag, Ban } from '@lucide/vue'
import { metric, fixed, reasons, marks } from './common.js'
const props = defineProps({ rows: Array, row: Object, labels: Object, demos: Boolean, selected: Set })
const emit = defineEmits(['choose', 'toggle', 'visible'])
const search = ref(''),
  status = ref('all'),
  filter = ref(false),
  mark = ref(''),
  order = ref('result')
const onlySelected = ref(false),
  direction = ref(''),
  gap = ref(''),
  panel = ref()
const extended = computed(
  () => mark.value || onlySelected.value || direction.value || gap.value !== '' || order.value !== 'result',
)
const statusRows = computed(() =>
  props.rows.filter(
    (r) =>
      String(r.seed).includes(search.value.trim()) &&
      (!direction.value || r.direction === direction.value) &&
      (!onlySelected.value || props.selected.has(r.seed)) &&
      (gap.value === '' || metric(r) <= Number(gap.value)) &&
      (!mark.value || mark.value === (props.labels[r.seed]?.mark || 'none')),
  ),
)
const passed = computed(() => statusRows.value.filter((r) => r.success).length)
const tabs = computed(() => [
  ['all', '全部', statusRows.value.length],
  ['ok', '通过', passed.value],
  ['fail', '未通过', statusRows.value.length - passed.value],
])
const visible = computed(() => {
  const rows = statusRows.value.filter((r) => status.value === 'all' || r.success === (status.value === 'ok'))
  if (order.value === 'gap') return rows.sort((a, b) => metric(a) - metric(b))
  if (order.value === 'steps') return rows.sort((a, b) => b.actions.length - a.actions.length)
  if (order.value === 'seed') return rows.sort((a, b) => a.seed - b.seed)
  return rows.sort((a, b) => Number(b.success) - Number(a.success))
})
function clear() {
  search.value = mark.value = direction.value = gap.value = ''
  onlySelected.value = false
  order.value = 'result'
  status.value = 'all'
}
const eligible = computed(() =>
  visible.value.filter((r) => props.labels[r.seed]?.mark !== 'exclude').map((r) => r.seed),
)
const all = computed(() => eligible.value.length > 0 && eligible.value.every((s) => props.selected.has(s)))
const miniature = (r) =>
  r.poses
    .map(([x, y]) => (x + r.entry) * 3 + 4 + ',' + (r.direction === 'left' ? 33 - y * 2.7 : 6 - y * 2.7))
    .join(' ')
watch(visible, (rows) => emit('visible', rows), { immediate: true })
watch(
  () => props.row,
  async () => {
    await nextTick()
    panel.value?.querySelector('.current')?.scrollIntoView({ block: 'nearest' })
  },
)
</script>

<template>
  <aside class="card library">
    <div class="row lib-head">
      <h2>{{ demos ? '训练轨迹' : '评估轨迹' }}</h2>
      <span class="total">{{ rows.length }}</span>
      <button
        class="icon"
        :class="{ tinted: extended || filter }"
        title="筛选和排序"
        aria-label="筛选和排序"
        @click="filter = !filter"
      >
        <SlidersHorizontal />
      </button>
    </div>
    <label class="search row"
      ><Search /><input v-model="search" placeholder="搜索轨迹编号" aria-label="搜索轨迹编号" />
      <button v-if="search" @click="search = ''"><X /></button>
    </label>
    <div v-if="filter" class="filters">
      <label v-if="demos"
        >标记<select v-model="mark">
          <option value="">全部标记</option>
          <option v-for="(v, k) in marks" :key="k" :value="k">{{ v }}</option>
        </select></label
      >
      <label v-else
        >方向<select v-model="direction">
          <option value="">全部方向</option>
          <option value="left">左转</option>
          <option value="right">右转</option>
        </select></label
      >
      <label
        >{{ rows[0]?.gaps ? '最小净距' : '最大横偏' }} ≤<input
          v-model="gap"
          type="number"
          step=".01"
          placeholder="不限 (m)"
      /></label>
      <label
        >排序<select v-model="order">
          <option value="result">优先显示通过</option>
          <option value="seed">编号升序</option>
          <option value="gap">按距离升序</option>
          <option value="steps">按步数降序</option>
        </select></label
      >
      <div class="row">
        <label v-if="demos"><input type="checkbox" v-model="onlySelected" />只看已选</label
        ><button @click="clear" class="link">重置筛选</button>
      </div>
    </div>
    <div class="tabs row">
      <button
        v-for="[key, name, n] of tabs"
        :key="key"
        @click="status = key"
        :class="{ chosen: status === key }"
      >
        {{ name }} {{ n }}
      </button>
    </div>
    <div class="entries" ref="panel">
      <div v-for="r in visible" :key="r.seed + r.direction" class="entry row" :class="{ current: row === r }">
        <input
          v-if="demos"
          type="checkbox"
          :aria-label="'选择 ' + r.seed"
          :checked="selected.has(r.seed)"
          :disabled="labels[r.seed]?.mark === 'exclude'"
          @change="emit('toggle', [r.seed], $event.target.checked)"
        />
        <button class="row" @click="emit('choose', r)">
          <svg width="52" height="40" viewBox="0 0 52 40" class="mini" :class="{ bad: !r.success }">
            <path
              :d="r.direction === 'left' ? 'M4 33H39V6' : 'M4 6H39V33'"
              fill="none"
              stroke="#b9c5cf"
              stroke-dasharray="3,3"
            />
            <polyline
              :points="miniature(r)"
              fill="none"
              stroke="currentColor"
              stroke-width="2.4"
              stroke-linecap="round"
            />
          </svg>
          <span class="desc">
            <span class="row"
              ><strong>#{{ r.seed }}</strong>
              <component
                v-if="demos"
                :is="{ keep: BookmarkCheck, exclude: Ban, review: Flag }[labels[r.seed]?.mark]"
                class="tiny"
              />
              <span class="badge" :class="{ bad: !r.success }">{{
                reasons[r.reason] || (r.success ? '通过' : '未通过')
              }}</span>
            </span>
            <small
              >{{ r.poses.length }} 帧 ·
              {{ r.gaps ? '净距' : r.direction === 'left' ? '左转横偏' : '右转横偏' }}
              {{ fixed(metric(r)) }} m</small
            >
          </span>
        </button>
      </div>
      <div v-if="!visible.length" class="empty">
        <p>没有符合条件的轨迹</p>
        <button class="link" @click="clear">清除筛选</button>
      </div>
    </div>
    <div v-if="demos" class="row select-all">
      <label class="row"
        ><input
          type="checkbox"
          :checked="all"
          :disabled="!eligible.length"
          @change="emit('toggle', eligible, !all)"
        />全选筛选结果 ({{ eligible.length }})</label
      >
      <button class="link" :disabled="!selected.size" @click="emit('toggle', [...selected], false)">
        清空已选
      </button>
    </div>
    <div v-else class="select-all">评估通过率 {{ passed }} / {{ statusRows.length }}</div>
  </aside>
</template>
