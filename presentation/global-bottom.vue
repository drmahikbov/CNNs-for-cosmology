<script setup lang="ts">
import type { TocItem } from '@slidev/types'
import { computed } from 'vue'
import { useNav } from '@slidev/client/composables/useNav.ts'

const { currentSlideNo, total, tocTree, currentSlideRoute } = useNav()

const pageNumber = computed(() => `${currentSlideNo.value} / ${total.value}`)

/** Top-level TOC branch that contains the current slide (e.g. Part I, Part II). */
function topSectionTitle(items: TocItem[]): string | undefined {
  for (const item of items) {
    if (item.active || item.activeParent)
      return item.title
  }
  return undefined
}

const sectionLabel = computed(() => {
  const fromToc = topSectionTitle(tocTree.value)
  if (fromToc?.trim())
    return fromToc.trim()
  const t = currentSlideRoute.value?.meta?.slide?.title
  return typeof t === 'string' ? t.trim() : ''
})
</script>

<template>
  <div class="slidev-chrome-meta" aria-hidden="true">
    <span v-if="sectionLabel" class="slidev-chrome-section">{{ sectionLabel }}</span>
    <span class="slidev-chrome-page">{{ pageNumber }}</span>
  </div>
</template>

<style>
.slidev-chrome-meta {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 35;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  font-size: 0.75rem;
  line-height: 1.2;
  color: #94a3b8;
}

.slidev-chrome-section {
  position: absolute;
  top: 0.65rem;
  right: 1.25rem;
  max-width: min(52vw, 28rem);
  text-align: right;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.slidev-chrome-page {
  position: absolute;
  bottom: 0.65rem;
  right: 1.25rem;
}

/* Match presentation/style.css — keep in sync so TOC never blocks slides. */
html .slidev-toc,
html .slidev-toc-list,
html ol.slidev-toc-list,
html .slidev-toc-item,
.slidev-layout .slidev-toc,
.slidev-page .slidev-toc,
#page-root .slidev-toc {
  display: none !important;
  visibility: hidden !important;
  width: 0 !important;
  height: 0 !important;
  max-width: 0 !important;
  max-height: 0 !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  pointer-events: none !important;
  position: absolute !important;
  left: -9999px !important;
  clip: rect(0, 0, 0, 0) !important;
}

#slidev-goto-dialog {
  display: none !important;
  visibility: hidden !important;
  pointer-events: none !important;
  opacity: 0 !important;
  width: 0 !important;
  height: 0 !important;
  overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important;
}
</style>
