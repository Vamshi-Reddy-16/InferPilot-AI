import { expect, test } from '@playwright/test'

test('Studio shell exposes the primary workspaces', async ({ page }) => {
  await page.goto('/')
  await expect(page).toHaveTitle('InferPilot Studio')
  if (await page.getByText('Sign in to InferPilot Studio', { exact: true }).isVisible()) {
    await page.getByLabel('API key').fill(process.env.INFERPILOT_TEST_API_KEY ?? '')
    await page.getByRole('button', { name: 'Continue' }).click()
  }
  await expect(page.getByText('InferPilot Studio', { exact: true })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Overview' })).toBeVisible()
  await page.screenshot({ path: 'test-results/studio-overview.png', fullPage: true })
  await page.getByRole('link', { name: 'Routing Intelligence' }).click()
  await expect(page.getByRole('heading', { name: 'Routing Intelligence' })).toBeVisible()
  await page.getByRole('link', { name: 'Inference Playground' }).click()
  await expect(page.getByRole('heading', { name: 'Inference Playground' })).toBeVisible()
  await page.getByRole('textbox', { name: 'Prompt' }).fill('Say hello in one sentence.')
  await page.getByRole('button', { name: /Send/ }).click()
  await expect(page.getByText('mock', { exact: false }).first()).toBeVisible({ timeout: 10000 })
  for (const [label, heading] of [['Routing Intelligence', 'Routing Intelligence'], ['Model Registry', 'Model Registry'], ['Benchmark & ML Lab', 'Benchmark & ML Lab'], ['Cache Intelligence', 'Cache Intelligence'], ['Request Explorer', 'Request Explorer'], ['Settings', 'Settings']] as const) {
    const link = page.getByRole('link', { name: label })
    if (await link.count()) {
      await link.click()
      await expect(page.getByRole('heading', { name: heading })).toBeVisible()
    }
  }
  await page.getByRole('button', { name: 'Toggle theme' }).click()
  await expect(page.locator('.theme-light')).toBeVisible()
})
