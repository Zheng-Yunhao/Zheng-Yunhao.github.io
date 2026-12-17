(() => {
  const system = matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem('theme'); } catch {}
  function render() {
    const dark = choice === 'dark' || (choice !== 'light' && system.matches);
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    document.querySelector('.theme')?.setAttribute('aria-pressed', String(dark));
  }
  render();
  system.addEventListener?.('change', render);
  document.addEventListener('DOMContentLoaded', () => {
    const toggle = document.querySelector('.theme');
    toggle.hidden = false;
    render();
    toggle.addEventListener('click', () => {
      choice = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('theme', choice); } catch {}
      render();
    });
  });
})();
