// Run via python -m tests.studio_browser with a dedicated temporary workspace.
import assert from 'node:assert/strict'
import { chromium } from 'playwright'
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
page.setDefaultTimeout(15000)
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
const button = (name) => page.getByRole('button', { name, exact: true })
const click = (name) => button(name).click()
const confirm = async () => {
  await click('确认')
  await page.getByRole('dialog').waitFor({ state: 'hidden' })
}
const shot = async (name) => {
  if (process.env.STUDIO_TEST_SHOTS)
    await page.screenshot({ path: '../artifacts/platform-' + name + '.png', fullPage: true })
}
try {
  await page.goto('http://127.0.0.1:' + process.env.STUDIO_PORT)
  await page.locator('.plot').waitFor()
  await click('生成仿真')
  await page.getByLabel('行程数', { exact: true }).fill('2')
  await confirm()
  assert.equal(await page.locator('.entry').count(), 6)
  await click('标注')
  await page.getByRole('dialog').getByRole('textbox').fill('短入口')
  await confirm()
  await page.getByLabel('搜索行程编号').fill('短入口')
  assert.equal(await page.locator('.entry').count(), 1)
  await page.getByRole('main').locator('section').getByText('归档').click()
  await confirm()
  await click('归档')
  assert.equal(await page.locator('.entry').count(), 1)
  await click('恢复')
  await confirm()
  await click('导入实车')
  const fake = Array.from({ length: 30 }, (_, i) =>
    JSON.stringify({
      episode_id: 55,
      ts_us: i * 100000,
      rear_pose_dr: [0.15 * i, 0, 0],
      cones_dr: [
        [6, 2],
        [6, -2],
      ],
    }),
  ).join('\n')
  await page
    .locator('input[type=file]')
    .setInputFiles({ name: 'dummy.jsonl', mimeType: 'application/octet-stream', buffer: Buffer.from(fake) })
  await confirm()
  await page.getByText('real/55', { exact: true }).waitFor()
  await click('预测对比')
  await confirm()
  await page.locator('.compare').getByText(/ADE/).waitFor()
  await page.getByText('┄ 网络预测').waitFor()
  await click('仿真')
  await click('8:2 划分')
  await click('保存训练集')
  await page.getByLabel('版本名称').fill('测试集 A')
  await confirm()
  await click('配置训练')
  await page.getByLabel('模型名称').fill('流程验证')
  await page.getByLabel('测试对数').fill('1')
  await page.getByLabel('评估环境').selectOption(process.env.STUDIO_MODE)
  await click('开始训练并评估')
  await button('评估回放').waitFor({ timeout: 120000 })
  await shot('train')
  await click('查看模型')
  await click('设为首选')
  await button('首选模型').waitFor()
  await shot('models')
  await click('闭环评估')
  await page.locator('tbody').getByText('1 / 1').first().waitFor()
  if (process.env.STUDIO_MODE === 'carla') await page.locator('tbody').getByText(/Town/).waitFor()
  await shot('eval')
  await click('回放')
  await page.locator('section').getByText(/左转/).waitFor()
  await click('补充示范')
  await confirm()
  await page.getByText('sim/92000@left', { exact: true }).waitFor()
  await page.reload()
  await page.locator('.plot').waitFor()
  await page.getByLabel('质量筛选').selectOption('supplement')
  assert.equal(await page.locator('.entry').count(), 1)
  await click('模型库')
  await page.getByText('流程验证').first().waitFor()
  assert.deepEqual(errors, [])
  console.log('Browser lifecycle passed with ' + process.env.STUDIO_MODE)
} catch (e) {
  console.log(errors, (await page.locator('body').innerText()).slice(-550))
  throw e
} finally {
  await browser.close()
}
