# Simulation-Based Inference for Cosmological Random Fields

A [Slidev](https://sli.dev) deck for graduate-level audiences (physics / applied
math / ML) covering the statistical and machine-learning foundations behind
the Dark Matter Maps cosmology project: Gaussian random fields, summary
statistics, neural density estimation with mixture density networks, and
CNN-based representation learning.

## Quick start

Use **Node.js 20.19.0 or newer** (see `.nvmrc`). Slidev depends on `oxc-parser`, which installs a **platform-specific** native binding (`@oxc-parser/binding-darwin-arm64` on Apple Silicon Macs, `@oxc-parser/binding-linux-x64-gnu` on typical Linux PCs, and so on). Those packages are **optional dependencies** of `oxc-parser`. If your Node version is **below** what they declare (`^20.19.0 || >=22.12.0`), npm may skip them and you get:

`Cannot find native binding` / `Cannot find module '@oxc-parser/binding-darwin-arm64'`.

A **macOS-only** entry in root `dependencies` was only a **local workaround** for old Node (20.15): it forced the Darwin binding to install on Mac but **breaks `npm install` on Linux**, so it was removed. The real fix is to **upgrade Node** (recommended), not to commit OS-specific bindings.

```bash
cd presentation
nvm use   # if you use nvm; installs Node from .nvmrc
npm install
npm run dev
```

The deck opens in the browser on http://localhost:3030 with hot reload.

If you truly cannot upgrade Node yet, try `npm install --ignore-engines` (may still be flaky; upgrading is better).

## Build / export

```bash
npm run build      # static site in `dist/`
npm run export     # PDF (requires playwright-chromium)
```

## Files

| file            | role                                       |
| --------------- | ------------------------------------------ |
| `slides.md`     | the deck (single Markdown source)          |
| `package.json`  | Slidev + theme + playwright dependency     |
| `README.md`     | this file                                  |

## Customising

Author / course / date placeholders are in the front-matter block at the very
top of `slides.md`. Search for `# Author`, `# Course`, `# Date`. Custom
styling lives in inline `<style>` blocks below each `:root` section so that
the deck remains a single self-contained Markdown file.
