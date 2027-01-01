#!/usr/bin/env node
// Fetch NVIDIA's cuBLAS once: npx atse-engine-prepare
import { prepare } from './index.js'

try {
  await prepare((percent) => process.stderr.write(`\r${percent} %`))
  console.log('\rready')
} catch (e) {
  console.error(`\n${e.message}`)
  process.exitCode = 1
}
