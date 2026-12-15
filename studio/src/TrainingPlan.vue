<script setup>
import { computed } from 'vue'
import { state } from './workspace'
const props = defineProps({ quick: Boolean, tune: Boolean })
const pipeline = defineModel({ required: true })
const methods = computed(() =>
  Object.keys(state.value.pipelines).filter(
    (k) =>
      k.includes('ppo') === (pipeline.value.target === 'planning') &&
      ((!props.quick && props.tune) || !['ppo', 'dagger'].includes(k)),
  ),
)
const p = computed(() => pipeline.value.ppo)
const d = computed(() => pipeline.value.dagger)
function resetMethod() {
  pipeline.value.method = pipeline.value.target === 'planning' ? 'bc_ppo' : 'bc'
  pipeline.value.transfer_encoder = false
}
const rewards = {
  outcome: '通过与失败',
  gap: '最小净距',
  heading: '出口航向',
  smooth: '转向变化',
  progress: '驶出进度',
}
</script>
<template>
  <div class="trainingplan">
    <label
      >学习目标<select v-model="pipeline.target" @change="resetMethod">
        <option value="trajectory">后轴轨迹预测</option>
        <option value="steering">直接输出转向角</option>
        <option value="planning">规划决策 · PPO</option>
      </select></label
    >
    <label
      >训练算法<select v-model="pipeline.method">
        <option v-for="k in methods" :key="k" :value="k">
          {{ state.pipelines[k].map((m) => (m === 'dagger' ? 'DAgger' : m.toUpperCase())).join(' → ') }}
        </option>
      </select></label
    >
    <small v-if="pipeline.target === 'steering'"
      >使用 4 帧感知、DR 和上次请求，输出 FL / FR / RL / RR 目标角。仅支持带专家标签的仿真行程。</small
    >
    <small v-else-if="pipeline.target === 'planning'"
      >冻结轨迹模型，仅在可选时机学习起转与回正。需要安装 PPO 依赖。</small
    >
    <small v-else>输出 2 秒内的 20 个后轴位置。</small>
    <small v-if="!tune">单独训练 DAgger 或 PPO 时，请选择已有数据集和已有权重微调。</small>
    <label class="check" v-if="tune && pipeline.target === 'steering' && pipeline.method.startsWith('bc')"
      ><input type="checkbox" v-model="pipeline.transfer_encoder" />从轨迹 CNN 迁移编码器</label
    >
    <details v-if="pipeline.method.includes('dagger')">
      <summary>DAgger · {{ d.rounds }} 次迭代 · 每次 {{ 2 * d.pairs }} 场</summary>
      <div class="fields">
        <label
          v-for="(title, key) in {
            rounds: '迭代次数',
            pairs: '每轮布局数',
            epochs: '每轮训练轮数',
            first: '采集起始种子',
            beta: '初始专家概率',
            decay: '概率衰减系数',
            learning_rate: '纠正学习率',
          }"
          :key="key"
          >{{ title }}<input type="number" required step="any" min="0" v-model.number="d[key]"
        /></label>
      </div>
    </details>
    <details v-if="pipeline.target === 'planning'">
      <summary>PPO · {{ p.steps }} 个决策步</summary>
      <div class="fields">
        <label
          v-for="(title, key) in {
            steps: '总决策步数',
            rollout: '每次采集步数',
            batch: 'PPO 批量',
            first: '交互起始种子',
            learning_rate: '策略学习率',
          }"
          :key="key"
          >{{ title }}<input type="number" required step="any" min="0" v-model.number="p[key]"
        /></label>
      </div>
      <small>奖励权重 · 回合结束时结算</small>
      <div class="fields">
        <label v-for="(title, key) in rewards" :key="key"
          >{{ title }}<input type="number" required step="any" min="0" v-model.number="p.reward[key]"
        /></label>
      </div>
    </details>
  </div>
</template>
<style scoped>
.trainingplan {
  display: grid;
  gap: 10px;
  padding: 14px;
  background: #f2f8f7;
  border: 1px solid #d7e9e7;
  border-radius: 12px;
}
.trainingplan details {
  background: #fff;
  padding: 9px;
  border-radius: 8px;
}
.trainingplan small {
  line-height: 1.65;
}
</style>
