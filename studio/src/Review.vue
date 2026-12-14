<script setup>
import { computed, ref, watch } from 'vue'
import { BookmarkCheck, Flag, Ban, Database, Save, LocateFixed, LockKeyhole, ArrowUpRight } from '@lucide/vue'
import { marks, reasons, metric, fixed, count } from './common.js'
const props = defineProps({
  row: Object,
  frame: Number,
  label: Object,
  selected: Set,
  samples: Number,
  busy: Boolean,
})
const emit = defineEmits(['annotate', 'save', 'seek'])
const pose = computed(() => props.row.poses[props.frame])
const minIndex = computed(
  () => props.row.gaps?.indexOf(metric(props.row)) ?? props.row.lateral.indexOf(metric(props.row)),
)
const note = ref('')
watch(
  () => [props.row, props.label],
  () => {
    note.value = props.label?.note || ''
  },
  { immediate: true },
)
function tag(mark) {
  emit('annotate', props.row.seed, props.label?.mark === mark ? 'none' : mark, note.value)
}
</script>

<template>
  <aside class="card review">
    <div class="details">
      <h2>轨迹详情</h2>
      <dl>
        <div>
          <dt>场景</dt>
          <dd>严格直角弯 · {{ row.direction === 'left' ? '左转' : '右转' }}</dd>
        </div>
        <div>
          <dt>车辆</dt>
          <dd>{{ row.vehicle === 'model3' ? 'Tesla Model 3' : row.vehicle }}</dd>
        </div>
        <div>
          <dt>走廊宽度</dt>
          <dd>{{ fixed(row.half * 2) }} m</dd>
        </div>
        <div>
          <dt>轨迹长度</dt>
          <dd>
            {{
              fixed(
                row.poses
                  .slice(1)
                  .reduce((v, p, i) => v + Math.hypot(p[0] - row.poses[i][0], p[1] - row.poses[i][1]), 0),
              )
            }}
            m
          </dd>
        </div>
        <div>
          <dt>最大横偏</dt>
          <dd>{{ fixed(Math.max(...row.lateral)) }} m</dd>
        </div>
        <div v-if="row.targets">
          <dt>训练样本</dt>
          <dd>{{ row.actions.length * 2 }} 条</dd>
        </div>
      </dl>
      <button
        class="gap row"
        :class="{ bad: metric(row) <= 0 }"
        @click="emit('seek', minIndex)"
        title="跳转到对应帧"
      >
        <LocateFixed /><span>{{ row.gaps ? '最小净距' : '峰值横偏' }}</span
        ><b>{{ fixed(metric(row), 3) }} m</b><ArrowUpRight />
      </button>
      <h3>
        当前帧 <small>#{{ frame + 1 }}</small>
      </h3>
      <dl>
        <div>
          <dt>位置 X / Y</dt>
          <dd>{{ fixed(pose[0]) }} / {{ fixed(pose[1]) }} m</dd>
        </div>
        <div>
          <dt>航向角</dt>
          <dd>{{ fixed((pose[2] * 180) / Math.PI, 1) }}°</dd>
        </div>
        <div v-if="row.speed">
          <dt>速度</dt>
          <dd>{{ fixed(row.speed[frame]) }} m/s</dd>
        </div>
        <div v-if="row.gaps">
          <dt>车身净距</dt>
          <dd>{{ fixed(row.gaps[frame], 3) }} m</dd>
        </div>
      </dl>
      <template v-if="row.targets">
        <h3>人工标记</h3>
        <div class="row marks">
          <button
            v-for="(icon, k) in { keep: BookmarkCheck, review: Flag, exclude: Ban }"
            :key="k"
            :class="{ tinted: label?.mark === k }"
            :disabled="busy"
            @click="tag(k)"
          >
            <component :is="icon" />{{ marks[k] }}
          </button>
        </div>
        <textarea
          v-model="note"
          placeholder="添加备注，例如入弯偏早…"
          rows="2"
          maxlength="240"
          aria-label="轨迹备注"
        ></textarea>
        <button
          v-if="note !== (label?.note || '')"
          class="link"
          :disabled="busy"
          @click="emit('annotate', row.seed, label?.mark || 'none', note)"
        >
          保存备注
        </button>
      </template>
      <template v-else>
        <h3>评估结果</h3>
        <p>{{ reasons[row.reason] || row.reason }} · {{ row.actions.length }} 步</p>
        <p class="muted"><LockKeyhole /> 评估数据仅供回放，不参与训练集筛选。</p>
      </template>
    </div>
    <div v-if="row.targets" class="selection">
      <div class="row">
        <Database /> 已选 <b>{{ selected.size }}</b> 条 <small>{{ count(samples) }} 个样本</small>
      </div>
      <button class="primary" :disabled="!selected.size" @click="emit('save')"><Save />保存训练集</button>
    </div>
  </aside>
</template>
