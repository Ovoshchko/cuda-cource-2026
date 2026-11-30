'use strict';

(() => {
  const view = document.querySelector('#gaussian [data-filter-view]');
  if (!view?.animate) return;
  const table = view.querySelector('.gaussian-map');
  const replay = view.querySelector('[data-gaussian-replay]');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const rows = [...table.tBodies[0].rows];
  const tint = getComputedStyle(view).getPropertyValue('--purple-wash').trim();
  let animations = [];
  let pending = false;

  function cancel() {
    for (const animation of animations) animation.cancel();
    animations = [];
  }

  function play() {
    pending = false;
    cancel();
    if (reduce.matches) return;

    const animate = (node, frames, delay, duration) => {
      animations.push(node.animate(frames, { delay, duration, easing: 'ease-out', fill: 'backwards' }));
    };
    const pulse = (node, delay, duration) => animate(node, [
      { backgroundColor: 'transparent' }, { backgroundColor: tint, offset: .25 }, { backgroundColor: 'transparent' },
    ], delay, duration);
    const reveal = (node, delay, duration = 180) => animate(node, [{ opacity: 0 }, { opacity: 1 }], delay, duration);
    const moveSum = (row, delay) => {
      const sum = row.querySelector('[data-gaussian-sum-value]');
      const from = row.querySelector('.gaussian-row-arrow').getBoundingClientRect();
      const to = sum.getBoundingClientRect();
      const dx = from.x + from.width / 2 - to.x - to.width / 2;
      animate(sum, [
        { transform: `translateX(${dx}px)`, opacity: 0 },
        { transform: `translateX(${dx}px)`, opacity: 1, offset: .12 },
        { transform: 'none', opacity: 1 },
      ], delay, 250);
    };

    pulse(table.querySelector('[data-gaussian-phase="products"]'), 0, 700);
    for (const [i, row] of rows.entries()) {
      const start = i * 160;
      for (const term of row.querySelectorAll('.gaussian-term')) {
        pulse(term, start, 320);
        reveal(term.querySelector('.gaussian-product'), 100 + start);
      }
      moveSum(row, 300 + start);
    }
    pulse(table.querySelector('[data-gaussian-phase="sums"]'), 890, 350);
    reveal(view.querySelector('.gaussian-down'), 930);
    reveal(view.querySelector('.gaussian-finish'), 990);
    const slot = 'abc'[Number(view.dataset.step) - 1];
    reveal(view.querySelector(`[data-filter-result="${slot}"]`), 1200);
  }

  function playInView() {
    if (!pending) return;
    const { top, bottom, height } = table.getBoundingClientRect();
    if (Math.min(bottom, innerHeight) - Math.max(top, 0) >= height * .6) play();
  }

  if ('IntersectionObserver' in window) {
    new IntersectionObserver(playInView, { threshold: .6 }).observe(table);
    view.addEventListener('filter-step', () => {
      cancel();
      pending = !reduce.matches;
      playInView();
    });
  } else {
    view.addEventListener('filter-step', play);
  }
  replay.addEventListener('click', play);
  replay.hidden = reduce.matches;
  reduce.addEventListener('change', () => {
    pending = false;
    cancel();
    replay.hidden = reduce.matches;
  });
})();
