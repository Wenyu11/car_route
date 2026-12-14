<script setup>
import {
  Plus,
  Play,
  FolderOpen,
  Activity,
  Database,
  ClipboardCopy,
  Square,
  ChartNoAxesCombined,
} from '@lucide/vue'
import { stamp, count, phases, active } from './common.js'
defineProps({ tab: String, state: Object, running: Object })
const emit = defineEmits(['open', 'train', 'stop', 'eval', 'browse', 'copy'])
</script>
<template>
  <main class="experiments">
    <div class="row heading">
      <div>
        <h1>{{ tab === 'sets' ? '训练集版本' : '训练任务' }}</h1>
        <p>
          {{
            tab === 'sets'
              ? '每次保存都会生成新版本。载入后可以继续调整筛选范围。'
              : '使用所选示范做行为克隆，再与离线环境交互进行 PPO 微调。'
          }}
        </p>
      </div>
      <button class="primary" @click="emit('browse')"><Plus />筛选轨迹</button>
    </div>
    <div class="card table" v-if="tab === 'sets'">
      <div class="set gridrow thead">
        <span>训练集 / 版本</span><span>轨迹</span><span>样本</span><span>保存时间</span><span>操作</span>
      </div>
      <div v-for="v in state.versions" :key="v.id" class="set gridrow">
        <div>
          <b>{{ v.name }}</b><small>{{ v.id }}</small>
        </div>
        <span>{{ v.seeds.length }} 条</span><span>{{ count(v.samples) }}</span
        ><span>{{ stamp(v.created) }}</span>
        <div class="row buttons">
          <button title="复制清单路径" @click="emit('copy', state.folder + '/sets/' + v.id + '.json')">
            <ClipboardCopy />
          </button>
          <button @click="emit('open', v)"><FolderOpen />载入</button>
          <button class="primary" @click="emit('train', v)" :disabled="!!running"><Play />训练</button>
        </div>
      </div>
      <div v-if="!state.versions.length" class="empty">
        <Database />
        <h2>还没有训练集</h2>
        <p>在轨迹筛选页勾选示范，然后保存第一个版本。</p>
        <button class="link" @click="emit('browse')">去筛选轨迹</button>
      </div>
    </div>
    <div class="card table" v-else>
      <div class="job gridrow thead">
        <span>任务 / 训练集</span><span>进度</span><span>BC 离线通过</span><span>PPO 离线通过</span
        ><span>操作</span>
      </div>
      <div v-for="j in state.jobs" :key="j.id" class="job gridrow">
        <div>
          <b>{{ j.name }}</b><small>{{ stamp(j.created) }} · {{ j.count }} 条</small
          ><small>版本 {{ j.version }}</small>
        </div>
        <div>
          <span class="badge" :class="{ bad: j.phase === 'failed' }">{{ phases[j.phase] }}</span>
          <small v-if="active(j) && j.total && j.phase !== 'validating'"
            >{{ count(j.current) }} / {{ count(j.total) }}</small
          >
          <progress v-if="active(j)" :max="j.total || 1" :value="j.current || undefined"></progress>
        </div>
        <span>{{ j.phase === 'done' ? j.bc_success + ' / ' + j.validation_n : '—' }}</span>
        <span>{{ j.phase === 'done' ? j.ppo_success + ' / ' + j.validation_n : '—' }}</span>
        <div class="row buttons">
          <button title="复制输出目录" @click="emit('copy', state.folder + '/runs/' + j.id)">
            <ClipboardCopy />
          </button>
          <button v-if="active(j)" @click="emit('stop', j)"><Square />停止</button>
          <button v-if="j.phase === 'done'" class="primary" @click="emit('eval', j.id + '-ppo')">
            <ChartNoAxesCombined />查看轨迹
          </button>
        </div>
      </div>
      <div v-if="!state.jobs.length" class="empty">
        <Activity />
        <h2>暂无训练任务</h2>
        <p>从保存好的训练集选择一个版本开始训练。</p>
      </div>
    </div>
    <p class="muted path">
      本机目录 <code>{{ state.folder }}/{{ tab === 'sets' ? 'sets' : 'runs' }}/</code>
    </p>
  </main>
</template>
