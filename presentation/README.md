# Simulation-Based Inference for Cosmological Random Fields

A [Slidev](https://sli.dev) deck for graduate-level audiences (physics / applied
math / ML) covering the statistical and machine-learning foundations behind
the Dark Matter Maps cosmology project: Gaussian random fields, summary
statistics, neural density estimation with mixture density networks, and
CNN-based representation learning.

## Quick start

```bash
cd presentation
npm install
npm run dev
```

The deck opens in the browser on http://localhost:3030 with hot reload.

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
