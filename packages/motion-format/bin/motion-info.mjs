#!/usr/bin/env node
/* global process, console */
import { readFileSync } from 'node:fs';
import { parse, summary } from '../src/index.js';

const path = process.argv[2];
if (!path) {
  console.error('Usage: motion-info <file.motion.json>');
  process.exit(2);
}
try {
  const file = parse(readFileSync(path, 'utf8'));
  console.log(JSON.stringify(summary(file), null, 2));
} catch (e) {
  console.error(e.message);
  process.exit(1);
}
