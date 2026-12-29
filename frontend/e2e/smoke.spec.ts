import { expect, test } from '@playwright/test'

test('Studio shell exposes the primary workspaces', async ({ page }) => {
  await page.goto('/')
  await expect(page).toHaveTitle('InferPilot Studio')
  await expect(page.getByText('InferPilot Studio')).toBeVisible()
  await expect(page.getByRole('link', { name: 'Overview' })).toBeVisible()
  await page.getByRole('link', { name: 'Routing Intelligence' }).click()
  await expect(page.getByRole('heading', { name: 'Routing Intelligence' })).toBeVisible()
  await page.getByRole('link', { name: 'Inference Playground' }).click()
  await expect(page.getByRole('heading', { name: 'Inference Playground' })).toBeVisible()
})
