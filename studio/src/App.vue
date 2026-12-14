<script setup>
import { onMounted, onUnmounted, computed } from 'vue'
import {
  Database,
  Boxes,
  ChartNoAxesCombined,
  FlaskConical,
  ChevronRight,
  ShieldCheck,
  X,
  RefreshCw,
  CarFront,
  Activity,
} from '@lucide/vue'
import Library from './Library.vue'
import Experiments from './Experiments.vue'
import { state, page, navigate, sync, act, job, running, message, error, labels, api } from './workspace'
const pages = [
  ['library', '数据管理', Database],
  ['train', '训练任务', FlaskConical],
  ['models', '模型库', Boxes],
  ['evaluate', '闭环评估', ChartNoAxesCombined],
]
const heading = computed(() => pages.find((x) => x[0] === page.value)[1])
const stage = computed(() => (job.value.stage === 'train' ? '训练' : '评估'))
const amount = computed(() =>
  job.value.stage === 'train'
    ? [job.value.epoch, job.value.epochs]
    : [job.value.completed, job.value.test?.pairs * 2],
)
let timer
onMounted(async () => {
  await act(sync)
  timer = setInterval(() => {
    if (running.value) sync().catch((e) => (error.value = e.message))
  }, 1200)
})
onUnmounted(() => clearInterval(timer))
function stop() {
  act(async () => {
    await api('stop/' + job.value.run, {})
    await sync()
  })
}
</script>
<template>
  <div v-if="state" class="shell">
    <aside class="rail">
      <div class="brand"><img src="/mark.svg" alt="" />CarRoute</div>
      <small class="railhead">模型开发</small>
      <nav>
        <button
          v-for="[id, title, icon] in pages"
          :key="id"
          :class="{ active: id === page }"
          @click="navigate(id)"
        >
          <component :is="icon" />{{ title }}
        </button>
      </nav>
      <div class="environment">
        <small>当前车辆</small>
        <strong><CarFront /> {{ Math.round(state.vehicle.length * 1000) }} mm</strong>
        <div>{{ state.vehicle.steering ? '四轮独立转向' : '前轮转向' }} · 10 Hz</div>
        <hr />
        <span><ShieldCheck />仅本机访问</span>
      </div>
    </aside>
    <div class="content">
      <header>
        <span class="crumb"
          >模型工作台 <ChevronRight /> <b>{{ heading }}</b></span
        >
        <div class="row">
          <button
            class="plain"
            v-if="running"
            @click="navigate(job.stage === 'train' ? 'train' : 'evaluate')"
          >
            <Activity />{{ stage }}中 {{ amount[0] }} / {{ amount[1] }}
          </button>
          <button v-if="running" :disabled="job.stopping" @click="stop">
            {{ job.stopping ? '停止中' : '停止任务' }}
          </button>
          <span v-else class="connection"><i /> 本地服务在线</span>
          <button class="icon" title="刷新工作区" aria-label="刷新工作区" @click="act(sync)">
            <RefreshCw />
          </button>
        </div>
      </header>
      <main>
        <Library v-show="page === 'library'" />
        <Experiments v-show="page !== 'library'" />
      </main>
    </div>
  </div>
  <div v-else class="loading">
    {{ error || '正在加载本机工作区…' }}<button v-if="error" @click="act(sync)">重试</button>
  </div>
  <div v-if="state && (error || message)" class="toast" role="status" :class="{ bad: error }">
    {{ error || message
    }}<button
      aria-label="关闭提示"
      @click="
        () => {
          error = ''
          message = ''
        }
      "
    >
      <X />
    </button>
  </div>
</template>
