<script setup>
import { computed, ref } from 'vue'
import { api, state, act } from './workspace'
import SignalPlot from './SignalPlot.vue'
const props = defineProps({ model: Object })
const m = computed(() => props.model.metrics)
const episodes = ref([]),
  e = ref(0),
  t = ref(0)
const ep = computed(() => episodes.value[e.value])
const sample = computed(() => ep.value?.points[t.value])
function getCorrections() {
  act(async () => (episodes.value = await api('corrections/' + props.model.id)))
}
function series(key, name) {
  return { name, values: m.value.history.map((r) => r[key]) }
}
const rounds = computed(() => {
  const data = []
  let stage = props.model
  while (stage?.detail?.queries && data.length < 25) {
    data.unshift(stage.detail)
    if (stage.detail.iteration === 1) break
    stage = state.value.models.find((m) => m.id === stage.parent?.id)
  }
  return data
})
const steering = computed(() => m.value.steering)
function path(points) {
  return points.map(([x, y]) => x + ',' + -y).join(' ')
}
function fmt(angles) {
  return angles.map((v) => v.toFixed(1) + '°').join(' / ')
}
</script>
<template>
  <section class="card panel stages">
    <div class="paneltitle">
      <h2>{{ model.algorithm.toUpperCase() }} · {{ model.name }}</h2>
      <a
        v-if="!m.network"
        :href="'/api/models/' + model.id + '/history.csv?profile=' + state.profile"
        download
        >导出 CSV</a
      >
    </div>
    <template v-if="steering">
      <p>
        验证 MAE {{ steering.mae_deg.toFixed(3) }}° · RMSE {{ steering.rmse_deg.toFixed(3) }}° · 最大误差
        {{ steering.max_deg.toFixed(2) }}°
      </p>
      <small v-if="m.test"
        >独立测试 MAE {{ m.test.steering.mae_deg.toFixed(3) }}° · RMSE
        {{ m.test.steering.rmse_deg.toFixed(3) }}°</small
      >
      <div class="plots">
        <SignalPlot
          title="损失 / 轮次"
          :series="[series('train_loss', '训练'), series('validation_loss', '验证')]"
        />
        <SignalPlot
          title="请求角误差 / 轮次"
          unit="°"
          :series="[series('mae_deg', 'MAE'), series('rmse_deg', 'RMSE')]"
        />
      </div>
      <p>每轮验证均使用模型自己的历史请求。曲线末值见图例。</p>
    </template>
    <template v-if="m.ppo">
      <p>
        策略更新 {{ m.history.length }} 次 · {{ m.ppo.steps }} 个决策步 · {{ m.ppo.episodes }} 场交互 · 近 50
        场滚动均值
      </p>
      <div class="plots">
        <SignalPlot
          v-for="(name, key) in {
            reward: '累计回报',
            success: '交互通过率',
            policy_gradient_loss: '策略损失',
            value_loss: '价值损失',
            entropy_loss: '负策略熵',
            gap: '最小净距 (m)',
          }"
          :key="key"
          :title="name + ' / 更新轮次'"
          :series="[series(key, name)]"
        />
      </div>
    </template>
    <template v-if="model.detail?.queries">
      <p>
        采集 {{ model.detail.total }} 场 · 专家干预 {{ model.detail.interventions }} 次 · 新增
        {{ model.detail.collected }} 个样本 · 累计 {{ model.detail.aggregate }} 个 · 跳过
        {{ model.detail.unavailable }} 个
      </p>
      <small
        >第 {{ model.detail.iteration }} 轮 · 混合策略通过 {{ model.detail.passed }}/{{
          model.detail.total
        }}
        场 · 专家执行概率 {{ (model.detail.beta * 100).toFixed(1) }}% · 独立评估见闭环报告</small
      >
      <div v-if="rounds.length > 1" class="plots">
        <SignalPlot
          title="纠正样本 / 迭代"
          :series="[
            { name: '新增', values: rounds.map((r) => r.collected) },
            { name: '干预', values: rounds.map((r) => r.interventions) },
            { name: '跳过', values: rounds.map((r) => r.unavailable) },
          ]"
        />
        <SignalPlot
          title="混合策略通过率 / 迭代"
          unit="%"
          :series="[{ name: '通过率', values: rounds.map((r) => (100 * r.passed) / r.total) }]"
        />
      </div>
      <div style="margin-top: 12px"></div>
      <button v-if="!episodes.length" @click="getCorrections">查看纠正样本</button>
      <div v-if="ep">
        <div class="fields">
          <label
            >采集行程<select v-model.number="e" @change="t = 0">
              <option v-for="(r, i) in episodes" :key="i" :value="i">
                {{ r.seed }} · {{ r.direction === 'left' ? '左' : '右' }} · {{ r.points.length }} 个样本
              </option>
            </select></label
          >
          <label v-if="sample"
            >纠正时刻<select v-model.number="t">
              <option v-for="(pt, i) in ep.points" :key="pt.tick" :value="i">
                {{ (pt.tick / 10).toFixed(1) }} s · {{ pt.mixed ? '执行专家' : '执行模型' }}
              </option>
            </select></label
          >
        </div>
        <div v-if="sample" class="plots">
          <svg viewBox="-19 -20 35 40" role="img" aria-label="专家纠正与闭环轨迹">
            <circle v-for="([x, y], i) in ep.cones" :key="i" :cx="x" :cy="-y" r=".17" fill="#deb070" />
            <polyline
              :points="path(ep.frames.map((f) => f.rear_pose_dr))"
              fill="none"
              stroke="#325fcc"
              stroke-width=".22"
            />
            <polyline
              :points="path([ep.frames[sample.tick].rear_pose_dr, ...sample.path])"
              fill="none"
              stroke="#087d70"
              stroke-dasharray=".45 .2"
              stroke-width=".19"
            />
            <circle
              :cx="ep.frames[sample.tick].rear_pose_dr[0]"
              :cy="-ep.frames[sample.tick].rear_pose_dr[1]"
              r=".38"
              fill="#d46718"
            />
          </svg>
          <div>
            <b>左前 / 右前 / 左后 / 右后</b>
            <p>原模型请求<br />{{ fmt(sample.learner) }}</p>
            <p>专家纠正<br />{{ fmt(sample.teacher) }}</p>
            <small>蓝线为实际采集轨迹，绿虚线为从橙点出发的专家分支。</small>
          </div>
        </div>
        <p v-else>此场没有可恢复的纠正样本。</p>
      </div>
    </template>
  </section>
</template>
<style scoped>
.stages {
  margin-top: 16px;
}
.stages a {
  color: #087d70;
}
.plots {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(275px, 1fr));
  gap: 12px;
  margin-top: 12px;
}
.plots svg {
  height: 260px;
  width: 100%;
  background: #f4f8fa;
  border-radius: 8px;
}
</style>
