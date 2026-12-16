import assert from 'node:assert/strict'
import { chromium } from 'playwright'
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1500, height: 1050 } })
const url = 'http://127.0.0.1:' + process.env.STUDIO_PORT
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
const button = (name) => page.getByRole('button', { name, exact: true })
const field = (name) => page.getByLabel(name)
async function shot(name) {
  if (process.env.STUDIO_TEST_SHOTS)
    await page.screenshot({ path: '../artifacts/' + name + '.png', fullPage: true })
}
try {
  await page.goto(url + '/?view=profiles')
  await field('选择模板').selectOption('front')
  await button('检查左右弯').click()
  await button('撤销尺寸修改').waitFor({ timeout: 200000 })
  assert.equal(await field('入口长度 · 最小 (m)').inputValue(), '5.9')
  await shot('recommended')
  await button('撤销尺寸修改').click()
  assert.equal(await field('入口长度 · 最小 (m)').inputValue(), '4.6')
  for (const [recipe, goal] of [
    ['5380-steering-bc_dagger', 'steering'],
    ['5380-planning-bc_dagger_ppo', 'planning'],
  ]) {
    await page.goto(url + '/?view=profiles')
    await field('试跑配置文件').setInputFiles('../configs/examples/' + recipe + '.json')
    await page.getByText(/已载入试跑参数/).waitFor()
    assert.equal(await field('学习目标').inputValue(), goal)
    await field('示范行程数').fill('4')
    await page.getByLabel('训练轮数', { exact: true }).fill('1')
    await field('测试对数').fill('1')
    await page.locator('.trainingplan summary').filter({ hasText: 'DAgger' }).click()
    await field('每轮布局数').fill('1')
    if (goal === 'planning') {
      await page.locator('.trainingplan summary').filter({ hasText: 'PPO' }).click()
      for (const key of ['总决策步数', '每次采集步数', 'PPO 批量']) await field(key).fill('8')
    }
    const accepted = page.waitForResponse((r) => r.url().endsWith('/api/trial'), { timeout: 120000 })
    await button('开始训练并评估').click()
    const res = await accepted
    assert.ok(res.ok(), await res.text())
    await page.waitForFunction(
      (id) =>
        document.body.innerText.includes(id) &&
        ['完成', '失败'].includes(document.querySelector('.panel .tag')?.innerText),
      (await res.json()).run,
      { timeout: 300000 },
    )
    assert.equal(
      await page.locator('.panel .tag').first().innerText(),
      '完成',
      await page.locator('body').innerText(),
    )
    await page.locator('.stages:visible').waitFor()
    if (goal === 'steering') {
      await button('查看纠正样本').click()
      await field('采集行程').waitFor()
    }
    await shot('pipeline-' + goal)
    await button('评估回放').click()
    await page.getByText('轮角曲线与起转时机').click()
    await page.locator('.angle-plots').waitFor()
    await shot('playback-' + goal)
    if (goal === 'steering' && process.env.STUDIO_TEST_EXPORT) {
      await page.locator('nav button').filter({ hasText: '模型库' }).click()
      await page.locator('tbody tr').filter({ hasText: '5380 steering bc_dagger' }).first().click()
      for (const [name, extension] of [
        ['导出部署包', '.zip'],
        ['仅下载 ONNX', '.onnx'],
      ]) {
        const [dl] = await Promise.all([
          page.waitForEvent('download', { timeout: 60000 }),
          button(name).click(),
        ])
        assert.ok(dl.suggestedFilename().endsWith(extension))
        assert.equal(await dl.failure(), null)
      }
      await shot('deployment')
      console.log('ONNX downloads passed')
    }
    console.log(goal, 'passed')
  }
  assert.deepEqual(errors, [])
} catch (e) {
  console.error(errors, (await page.locator('body').innerText()).slice(-1000))
  throw e
} finally {
  await browser.close()
}
