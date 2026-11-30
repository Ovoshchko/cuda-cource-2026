(() => {
  // Buttons augment the static diagram without hiding any of its steps.
  for (const group of document.querySelectorAll('.l04-step-controls[hidden]')) {
    const buttons = [...group.querySelectorAll('button[data-emphasize]')];
    const targets = buttons.map(button => document.getElementById(button.dataset.emphasize));
    if (!buttons.length || targets.some(target => !target)) continue;
    group.hidden = false;
    for (const [index, button] of buttons.entries()) {
      button.addEventListener('click', () => {
        const active = button.getAttribute('aria-pressed') !== 'true';
        buttons.forEach((item, i) => item.setAttribute('aria-pressed', String(i === index && active)));
        targets.forEach((target, i) => target.classList.toggle('l04-step-active', i === index && active));
      });
    }
  }
})();
