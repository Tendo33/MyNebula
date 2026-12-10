import { html, type Raw } from './html';
import { icon } from './icons';

export interface SelectOption {
  value: string;
  label: string;
  count?: number;
  disabled?: boolean;
}

export interface SelectProps {
  value: string;
  options: SelectOption[];
  ariaLabel?: string;
  className?: string;
  attrs?: Raw;
  /** Override label shown in the closed trigger (e.g. multi-filter summary). */
  displayLabel?: string;
  /** Values marked as selected in the popup menu when multiple items are active. */
  selectedValues?: Iterable<string>;
}

export interface SelectPlacement {
  side: 'top' | 'bottom';
  align: 'start' | 'end';
  left: number;
  top?: number;
  bottom?: number;
  maxHeight: number;
}

const MENU_GAP = 4;
const VIEWPORT_MARGIN = 8;
const MAX_MENU_HEIGHT = 280;

export const boundarySelectIndex = (options: readonly SelectOption[], edge: 'first' | 'last'): number => {
  if (!options.length) return -1;
  if (edge === 'first') {
    for (let i = 0; i < options.length; i += 1) if (!options[i].disabled) return i;
  } else {
    for (let i = options.length - 1; i >= 0; i -= 1) if (!options[i].disabled) return i;
  }
  return -1;
};

export const stepSelectIndex = (options: readonly SelectOption[], current: number, delta: number): number => {
  if (!options.length || delta === 0) return current;
  const dir = delta > 0 ? 1 : -1;
  let steps = Math.abs(delta);
  let idx = current < 0 || current >= options.length ? (dir > 0 ? -1 : options.length) : current;
  let candidate = idx;
  while (steps > 0) {
    let probe = candidate + dir;
    while (probe >= 0 && probe < options.length && options[probe].disabled) probe += dir;
    if (probe < 0 || probe >= options.length) break;
    candidate = probe;
    steps -= 1;
  }
  return candidate >= 0 && candidate < options.length && !options[candidate].disabled ? candidate : current;
};

export const matchSelectTypeahead = (options: readonly SelectOption[], query: string, currentIndex: number): number => {
  const q = query.trim().toLowerCase();
  if (!q || !options.length) return -1;
  const chars = [...q];
  const repeatedChar = chars.length > 1 && chars.every((c) => c === chars[0]) ? chars[0] : null;
  const needle = repeatedChar ?? q;
  const start = repeatedChar || q.length === 1 ? (currentIndex + 1) % options.length : Math.max(0, currentIndex);
  for (let offset = 0; offset < options.length; offset += 1) {
    const idx = (start + offset) % options.length;
    const opt = options[idx];
    if (!opt.disabled && opt.label.trim().toLowerCase().startsWith(needle)) return idx;
  }
  return -1;
};

export const computeSelectPlacement = (
  triggerRect: { top: number; bottom: number; left: number; right: number; width: number },
  menuSize: { width: number; height: number },
  viewport: { width: number; height: number },
): SelectPlacement => {
  const spaceBelow = viewport.height - triggerRect.bottom - MENU_GAP - VIEWPORT_MARGIN;
  const spaceAbove = triggerRect.top - MENU_GAP - VIEWPORT_MARGIN;
  const desiredHeight = Math.min(menuSize.height, MAX_MENU_HEIGHT);
  const side: 'top' | 'bottom' = spaceBelow < Math.min(desiredHeight, 180) && spaceAbove > spaceBelow ? 'top' : 'bottom';
  const available = side === 'top' ? spaceAbove : spaceBelow;
  const maxHeight = Math.max(96, Math.min(MAX_MENU_HEIGHT, Math.floor(available)));

  let align: 'start' | 'end' = 'start';
  let left = triggerRect.left;
  if (left + menuSize.width > viewport.width - VIEWPORT_MARGIN) {
    align = 'end';
    left = triggerRect.right - menuSize.width;
  }
  const maxLeft = Math.max(VIEWPORT_MARGIN, viewport.width - VIEWPORT_MARGIN - menuSize.width);
  left = Math.round(Math.min(Math.max(VIEWPORT_MARGIN, left), maxLeft));

  return side === 'top'
    ? { side, align, left, bottom: Math.round(viewport.height - triggerRect.top + MENU_GAP), maxHeight }
    : { side, align, left, top: Math.round(triggerRect.bottom + MENU_GAP), maxHeight };
};

export const renderSelect = (props: SelectProps): Raw => {
  const current = props.options.find((o) => o.value === props.value) ?? props.options[0];
  const label = props.displayLabel ?? current?.label ?? '';
  const selectedArr = props.selectedValues ? [...props.selectedValues] : null;
  const cls = props.className ? `select ${props.className}` : 'select';
  return html`<button
    type="button"
    class="${cls}"
    role="combobox"
    aria-haspopup="listbox"
    aria-expanded="false"
    ${props.ariaLabel ? html`aria-label="${props.ariaLabel}"` : ''}
    value="${props.value}"
    data-value="${props.value}"
    data-options="${JSON.stringify(props.options)}"
    ${selectedArr ? html`data-selected="${JSON.stringify(selectedArr)}"` : ''}
    ${props.attrs ?? ''}
  ><span class="select-label truncate">${label}</span><span class="select-chev">${icon('chevronDown')}</span></button>`;
};

const parseOptions = (el: HTMLElement): SelectOption[] => {
  try {
    const parsed = JSON.parse(el.dataset.options ?? '[]');
    return Array.isArray(parsed) ? (parsed as SelectOption[]) : [];
  } catch {
    return [];
  }
};

const parseSelectedSet = (el: HTMLButtonElement): Set<string> => {
  if (el.dataset.selected) {
    try {
      const parsed = JSON.parse(el.dataset.selected);
      if (Array.isArray(parsed)) return new Set(parsed.map(String));
    } catch {
      /* ignore malformed attribute */
    }
  }
  return new Set([el.value]);
};

export const setSelectValue = (el: HTMLElement | null, value: string, displayLabel?: string): void => {
  if (!(el instanceof HTMLButtonElement)) return;
  el.value = value;
  el.dataset.value = value;
  delete el.dataset.selected;
  const opts = parseOptions(el);
  const match = opts.find((o) => o.value === value) ?? opts[0];
  const labelEl = el.querySelector<HTMLElement>('.select-label');
  if (labelEl) labelEl.textContent = displayLabel ?? match?.label ?? '';
};

const triggerFocusSelector = (btn: HTMLElement): string | null => {
  if (btn.id) return `#${CSS.escape(btn.id)}`;
  for (const attr of btn.getAttributeNames()) {
    if (attr.startsWith('data-') && attr !== 'data-value' && attr !== 'data-options' && attr !== 'data-selected') {
      const val = btn.getAttribute(attr);
      return val ? `[${attr}="${CSS.escape(val)}"]` : `[${attr}]`;
    }
  }
  return null;
};

let closeActiveSelect: (() => void) | null = null;

export const closeSelect = (): void => {
  closeActiveSelect?.();
};

export const initSelect = (): void => {
  const host = document.createElement('div');
  host.className = 'select-layer';
  document.body.appendChild(host);

  let activeTrigger: HTMLButtonElement | null = null;
  let options: SelectOption[] = [];
  let activeIndex = -1;
  let closeTimer = 0;
  let typeBuffer = '';
  let typeTimer = 0;
  let suppressClickUntil = 0;

  const resetTriggerAria = (btn: HTMLButtonElement | null) => {
    if (!btn) return;
    btn.setAttribute('aria-expanded', 'false');
    btn.removeAttribute('aria-controls');
    btn.removeAttribute('aria-activedescendant');
  };

  const close = (restoreFocus = false) => {
    if (!activeTrigger) return;
    const trigger = activeTrigger;
    activeTrigger = null;
    options = [];
    activeIndex = -1;
    typeBuffer = '';
    window.clearTimeout(typeTimer);
    window.clearTimeout(closeTimer);
    resetTriggerAria(trigger);
    if (restoreFocus && trigger.isConnected) trigger.focus({ preventScroll: true });

    const menu = host.querySelector<HTMLElement>('.select-menu');
    if (!menu || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      host.innerHTML = '';
      return;
    }
    menu.classList.add('is-exiting');
    menu.inert = true;
    closeTimer = window.setTimeout(() => {
      if (!activeTrigger) host.innerHTML = '';
    }, 140);
  };

  closeActiveSelect = () => close(false);

  const syncActive = (scrollIntoView: boolean) => {
    const menu = host.querySelector<HTMLElement>('.select-menu');
    if (!menu || !activeTrigger) return;
    menu.querySelectorAll<HTMLElement>('.select-option').forEach((item, i) => {
      if (i === activeIndex) item.dataset.active = 'true';
      else delete item.dataset.active;
    });
    if (activeIndex >= 0) {
      activeTrigger.setAttribute('aria-activedescendant', `select-opt-${activeIndex}`);
      if (scrollIntoView) menu.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`)?.scrollIntoView({ block: 'nearest' });
    } else {
      activeTrigger.removeAttribute('aria-activedescendant');
    }
  };

  const positionMenu = () => {
    const menu = host.querySelector<HTMLElement>('.select-menu');
    if (!menu || !activeTrigger) return;
    if (!activeTrigger.isConnected || activeTrigger.getClientRects().length === 0) {
      close(false);
      return;
    }
    const rect = activeTrigger.getBoundingClientRect();
    menu.style.minWidth = `${Math.round(rect.width)}px`;
    menu.style.maxHeight = `${MAX_MENU_HEIGHT}px`;
    const naturalHeight = menu.scrollHeight;
    const width = menu.offsetWidth;
    const placement = computeSelectPlacement(
      rect,
      { width, height: naturalHeight },
      { width: window.innerWidth, height: window.innerHeight },
    );
    menu.dataset.side = placement.side;
    menu.dataset.align = placement.align;
    menu.style.left = `${placement.left}px`;
    menu.style.maxHeight = `${placement.maxHeight}px`;
    if (placement.top != null) {
      menu.style.top = `${placement.top}px`;
      menu.style.bottom = '';
    } else {
      menu.style.top = '';
      menu.style.bottom = `${placement.bottom ?? 0}px`;
    }
  };

  const open = (trigger: HTMLButtonElement, hint: 'selected' | 'first' | 'last' = 'selected') => {
    const nextOptions = parseOptions(trigger);
    if (!nextOptions.length) return;
    window.clearTimeout(closeTimer);
    if (activeTrigger && activeTrigger !== trigger) resetTriggerAria(activeTrigger);

    activeTrigger = trigger;
    options = nextOptions;
    typeBuffer = '';

    const selectedSet = parseSelectedSet(trigger);
    let idx = -1;
    if (hint === 'selected') {
      idx = options.findIndex((o) => !o.disabled && o.value === trigger.value && (selectedSet.size <= 1 || o.value !== ''));
      if (idx < 0) idx = options.findIndex((o) => !o.disabled && selectedSet.has(o.value));
    }
    if (idx < 0) idx = boundarySelectIndex(options, hint === 'last' ? 'last' : 'first');
    activeIndex = idx;

    const sizeClass = trigger.classList.contains('select-xs')
      ? 'select-menu-xs'
      : trigger.classList.contains('select-sm')
        ? 'select-menu-sm'
        : '';
    const ariaLabel = trigger.getAttribute('aria-label') ?? '';

    host.innerHTML = html`<div
      class="select-menu${sizeClass ? ` ${sizeClass}` : ''}"
      id="select-listbox"
      role="listbox"
      ${ariaLabel ? html`aria-label="${ariaLabel}"` : ''}
    >${options.map((opt, i) => {
      const selected = selectedSet.has(opt.value);
      return html`<div
        class="select-option"
        role="option"
        id="select-opt-${i}"
        data-index="${i}"
        aria-selected="${selected}"
        ${opt.disabled ? html`aria-disabled="true"` : ''}
        ${i === activeIndex ? html`data-active="true"` : ''}
      ><span class="select-option-label truncate">${opt.label}</span>${opt.count != null ? html`<span class="select-option-count">${opt.count.toLocaleString()}</span>` : ''}<span class="select-option-check">${icon('check')}</span></div>`;
    })}</div>`.value;

    trigger.setAttribute('aria-expanded', 'true');
    trigger.setAttribute('aria-controls', 'select-listbox');
    positionMenu();
    syncActive(true);
    if (document.activeElement !== trigger) trigger.focus({ preventScroll: true });
  };

  const commit = (index: number) => {
    const opt = options[index];
    const trigger = activeTrigger;
    if (!opt || opt.disabled || !trigger) return;
    const prevValue = trigger.value;
    const hadMulti = trigger.hasAttribute('data-selected');
    const focusSelector = triggerFocusSelector(trigger);

    setSelectValue(trigger, opt.value);
    close(false);

    if (opt.value !== prevValue || hadMulti) {
      trigger.dispatchEvent(new Event('change', { bubbles: true }));
    }
    if (trigger.isConnected) {
      if (document.activeElement !== trigger) trigger.focus({ preventScroll: true });
    } else if (focusSelector) {
      document.querySelector<HTMLElement>(focusSelector)?.focus({ preventScroll: true });
    }
  };

  document.addEventListener('click', (e) => {
    if (performance.now() < suppressClickUntil) return;
    const target = e.target as HTMLElement | null;
    const trigger = target?.closest<HTMLButtonElement>('button.select[role="combobox"]');
    if (!trigger || trigger.disabled) return;
    if (activeTrigger === trigger) close(true);
    else open(trigger, 'selected');
  });

  host.addEventListener('mousedown', (e) => {
    // Keep DOM focus on the combobox trigger when clicking options, while leaving scrollbar dragging intact.
    if ((e.target as HTMLElement | null)?.closest('.select-option')) e.preventDefault();
  });

  host.addEventListener('pointermove', (e) => {
    const optEl = (e.target as HTMLElement | null)?.closest<HTMLElement>('.select-option');
    if (!optEl || !activeTrigger) return;
    const idx = Number(optEl.dataset.index);
    if (!Number.isFinite(idx) || options[idx]?.disabled || idx === activeIndex) return;
    activeIndex = idx;
    syncActive(false);
  });

  host.addEventListener('click', (e) => {
    const optEl = (e.target as HTMLElement | null)?.closest<HTMLElement>('.select-option');
    if (!optEl) return;
    const idx = Number(optEl.dataset.index);
    if (Number.isFinite(idx)) commit(idx);
  });

  document.addEventListener(
    'pointerdown',
    (e) => {
      if (!activeTrigger) return;
      const target = e.target as Node | null;
      if (!target) return;
      if (host.contains(target) || activeTrigger.contains(target) || activeTrigger.closest('label')?.contains(target)) return;
      close(false);
    },
    true,
  );

  window.addEventListener(
    'keydown',
    (e) => {
      if (activeTrigger) {
        if (e.metaKey || e.ctrlKey) {
          close(false);
          return;
        }
        if (e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          close(true);
          return;
        }
        if (e.key === 'Tab') {
          close(false);
          return;
        }
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
          e.preventDefault();
          e.stopPropagation();
          activeIndex = stepSelectIndex(options, activeIndex, e.key === 'ArrowDown' ? 1 : -1);
          syncActive(true);
          return;
        }
        if (e.key === 'PageDown' || e.key === 'PageUp') {
          e.preventDefault();
          e.stopPropagation();
          activeIndex = stepSelectIndex(options, activeIndex, e.key === 'PageDown' ? 6 : -6);
          syncActive(true);
          return;
        }
        if (e.key === 'Home' || e.key === 'End') {
          e.preventDefault();
          e.stopPropagation();
          activeIndex = boundarySelectIndex(options, e.key === 'Home' ? 'first' : 'last');
          syncActive(true);
          return;
        }
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          e.stopPropagation();
          suppressClickUntil = performance.now() + 250;
          if (activeIndex >= 0) commit(activeIndex);
          else close(true);
          return;
        }
        if (e.key.length === 1 && !e.altKey) {
          e.preventDefault();
          e.stopPropagation();
          typeBuffer += e.key;
          window.clearTimeout(typeTimer);
          typeTimer = window.setTimeout(() => {
            typeBuffer = '';
          }, 500);
          const matched = matchSelectTypeahead(options, typeBuffer, activeIndex);
          if (matched >= 0) {
            activeIndex = matched;
            syncActive(true);
          }
          return;
        }
        return;
      }

      const focused = document.activeElement;
      if (!(focused instanceof HTMLButtonElement) || !focused.matches('button.select[role="combobox"]') || focused.disabled) return;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        e.stopPropagation();
        open(focused, e.key === 'ArrowUp' ? 'last' : 'selected');
      }
    },
    true,
  );

  window.addEventListener('resize', () => {
    if (activeTrigger) positionMenu();
  }, { passive: true });

  window.addEventListener(
    'scroll',
    (e) => {
      if (!activeTrigger) return;
      if (e.target instanceof Node && host.contains(e.target)) return;
      positionMenu();
    },
    { capture: true, passive: true },
  );

  document.addEventListener('focusin', (e) => {
    if (!activeTrigger) return;
    const target = e.target as Node | null;
    if (target && target !== activeTrigger && !host.contains(target)) close(false);
  });

  window.addEventListener('hashchange', () => close(false));
  window.addEventListener('popstate', () => close(false));
};
