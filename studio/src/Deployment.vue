<script setup>
import { computed, ref } from 'vue'
import { Download, Cpu } from '@lucide/vue'
import { act, api, notify, pending, running, state } from './workspace'

const props = defineProps({ model: { type: Object, required: true } })
const exporting = ref('')
const eligible = computed(() => props.model.architecture === state.value.deployment?.architecture)
function download(format) {
  act(async () => {
    const model = props.model
    exporting.value = format
    try {
      const file = await api('models/' + model.id + '/export/' + format, {}, true)
      const url = URL.createObjectURL(file)
      const a = document.createElement('a')
      a.href = url
      a.download = 'steering-' + model.sha256.slice(0, 12) + '.' + format
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 30000)
      notify('CPU 数值比对通过，已生成 ' + a.download)
    } finally {
      exporting.value = ''
    }
  })
}
</script>

<template>
  <section class="deployment">
    <h3><Cpu :size="18" /> ONNX Runtime 部署</h3>
    <template v-if="eligible">
      <p>四帧锥桶栅格、相对位姿、上次请求 → 四轮目标角（°）</p>
      <small>固定批量 1 · FP32 · FL / FR / RL / RR · 正值左转</small>
      <div class="row">
        <button
          class="primary"
          :disabled="pending || running || !state.deployment.available"
          @click="download('zip')"
        >
          <Download />{{ exporting === 'zip' ? '校验并打包中…' : '导出部署包' }}
        </button>
        <button :disabled="pending || running || !state.deployment.available" @click="download('onnx')">
          {{ exporting === 'onnx' ? '正在校验…' : '仅下载 ONNX' }}
        </button>
      </div>
      <p class="warn" v-if="!state.deployment.available">请先安装 requirements-deploy.txt 并重启工作台。</p>
      <small v-else
        >部署包包含模型、车型参数、Python / C++ SDK 和合成回放。CPU
        校验通过后可下载，板端性能及车辆适配需另行验证。</small
      >
    </template>
    <p v-else-if="!state.deployment" class="warn">请重启新版工作台服务以启用导出。</p>
    <p v-else>
      当前模型{{
        model.metrics.ppo ? '依赖轨迹跟踪和时机决策' : '预测后轴轨迹'
      }}。请选择“直接输出转向角”训练出的模型，导出单个四轮角 ONNX。
    </p>
  </section>
</template>

<style scoped>
.deployment {
  margin-top: 18px;
  padding: 16px;
  background: #f2f8f8;
  border: 1px solid #d5e7e5;
  border-radius: 12px;
}
.deployment h3 {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  font-size: 16px;
}
.deployment p {
  font-size: 14px;
  margin: 10px 0 4px;
}
.deployment .row {
  margin: 14px 0 10px;
}
</style>
