import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const browser = await chromium.launch()
try {
  const page = await browser.newPage({ viewport: { width: 1410, height: 830 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('http://127.0.0.1:' + (process.env.STUDIO_PORT || 8765))
  await page.waitForSelector('.plot')
  await page.getByRole('button', { name: '实车', exact: true }).click()
  await page.getByText(/未加载实车/).waitFor()
  await page.getByRole('button', { name: '仿真', exact: true }).click()
  await page.getByLabel('sim/1000', { exact: true }).selectOption('train')
  await page.getByLabel('sim/1001', { exact: true }).selectOption('validation')
  assert.ok(await page.getByRole('button', { name: '保存训练集' }).isEnabled())
  await page.getByLabel('搜索行程编号').fill('1001')
  assert.equal(await page.locator('.entry').count(), 1)
  await page.getByLabel('搜索行程编号').fill('')
  await page.waitForSelector('.plot')
  if (process.env.STUDIO_FOUR_WHEEL) {
    await page.getByRole('button', { name: '评估回放', exact: true }).click()
    await page.getByText(/截至当前最小净距/).waitFor()
    await page.getByText(/网络预测/).waitFor()
    for (const wheel of ['左前', '右前', '左后', '右后']) {
      assert.ok((await page.locator('section').innerText()).includes(wheel))
    }
    await page.getByLabel('行程帧').press('Home')
    await page.getByText(/左前 0.0°/).waitFor()
    await page.locator('.entry').nth(1).click()
    await page.locator('section').getByText(/右转/).waitFor()
  }
  if (process.env.STUDIO_SCREEN) await page.screenshot({ path: process.env.STUDIO_SCREEN })
  assert.deepEqual(errors, [])
  console.log('Studio filters, split and playback passed')
} finally {
  await browser.close()
}
