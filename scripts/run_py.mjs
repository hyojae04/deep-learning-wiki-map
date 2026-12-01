import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const isWin = process.platform === 'win32';

const candidates = isWin
  ? [resolve(root, '.venv', 'Scripts', 'python.exe'), 'python', 'py']
  : [resolve(root, '.venv', 'bin', 'python'), resolve(root, '.venv', 'bin', 'python3'), 'python3', 'python'];

const pythonBin = candidates.find(cmd => !cmd.includes(root) || existsSync(cmd)) ?? (isWin ? 'python' : 'python3');
const args = process.argv.slice(2);

const res = spawnSync(pythonBin, args, {
  stdio: 'inherit',
  cwd: root,
  env: {
    ...process.env,
    HF_HUB_DISABLE_XET: process.env.HF_HUB_DISABLE_XET ?? '1',
  },
});
if (res.error) {
  console.error(`Python 실행 실패 (${pythonBin}): ${res.error.message}`);
  process.exit(1);
}
process.exit(res.status ?? 0);
