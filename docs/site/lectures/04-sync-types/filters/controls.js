'use strict';

for (const view of document.querySelectorAll('[data-filter-view]')) {
  const controls = view.querySelector('[data-filter-controls]');
  const range = controls.querySelector('[data-filter-range]');
  const previous = controls.querySelector('[data-filter-prev]');
  const next = controls.querySelector('[data-filter-next]');
  const count = controls.querySelector('[data-filter-count]');
  const frames = view.querySelectorAll('[data-filter-show]');
  const first = Number(range.min);
  const last = Number(range.max);

  function show(step) {
    if (step < first || step > last) return;
    const nextStep = String(step);
    const changed = view.dataset.step !== nextStep;
    view.dataset.step = nextStep;
    for (const part of frames) {
      const visible = part.dataset.filterShow.split(/\s+/).includes(nextStep);
      // Fade only new content. An entering parent already animates its children.
      const entering = changed && visible && part.hasAttribute('hidden') && !part.parentElement.closest('[data-filter-enter]');
      part.toggleAttribute('data-filter-enter', entering);
      part.toggleAttribute('hidden', !visible);
    }
    range.value = step;
    range.setAttribute('aria-valuetext', `Шаг ${step} из ${last}`);
    count.textContent = `${step} из ${last}`;
    previous.setAttribute('aria-disabled', String(step === first));
    next.setAttribute('aria-disabled', String(step === last));
    if (changed) view.dispatchEvent(new Event('filter-step'));
  }

  range.addEventListener('input', () => show(range.valueAsNumber));
  previous.addEventListener('click', () => show(Number(view.dataset.step) - 1));
  next.addEventListener('click', () => show(Number(view.dataset.step) + 1));
  show(first);
  controls.hidden = false;
}
