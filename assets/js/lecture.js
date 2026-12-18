(() => {
  const all = selector => [...document.querySelectorAll(selector)];
  const guide = document.querySelector('.contents');
  const narrow = matchMedia('(max-width: 900px)');
  function layout() { guide.open = !narrow.matches; }
  layout();
  narrow.addEventListener?.('change', layout);
  const links = all('.contents a');
  const chapters = all('.chapter');
  links.forEach(link => link.addEventListener('click', () => {
    if (narrow.matches) guide.open = false;
  }));
  const panel = guide.closest('.guide');
  let current = -1;
  function track() {
    let active = 0;
    chapters.forEach((section,i) => {
      if (section.getBoundingClientRect().top <= 120) active = i;
    });
    if (active === current) return;
    current = active;
    if (!narrow.matches && guide.open && panel.scrollHeight > panel.clientHeight) {
      const item = links[active].getBoundingClientRect();
      const box = panel.getBoundingClientRect();
      if (item.top < box.top || item.bottom > box.bottom) {
        panel.scrollTop += item.top - box.top - box.height / 2;
      }
    }
    links.forEach((link,i) => {
      if (i === active) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
  }
  const proofs = all('details.proof');
  const toggle = document.getElementById('proofs');
  function update() {
    toggle.textContent = proofs.every(p=>p.open) ? 'Collapse all proofs' : 'Expand all proofs';
    track();
  }
  proofs.forEach(p => p.addEventListener('toggle', update));
  toggle.addEventListener('click', () => {
    const open = proofs.some(p=>!p.open);
    const anchor = chapters.find(c=>c.getBoundingClientRect().bottom>0);
    const before = anchor?.getBoundingClientRect().top;
    proofs.forEach(p=>p.open=open);
    if (anchor && !narrow.matches) window.scrollBy(0,anchor.getBoundingClientRect().top-before);
    update();
  });
  document.getElementById('print').addEventListener('click',()=>window.print());
  document.querySelector('.actions').hidden = false;
  for (const button of all('.snippet button')) {
    if (!navigator.clipboard) continue;
    button.hidden = false;
    button.addEventListener('click', async () => {
      const code = button.closest('.snippet').querySelector('code');
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = 'Copied';
      } catch {
        window.getSelection().selectAllChildren(code);
        button.textContent = 'Code selected';
      }
      setTimeout(()=>button.textContent='Copy code',1800);
    });
  }
  // KaTeX can split a base after any binary operator, even inside a norm.
  // Keep those bases together until the author's explicit \allowbreak.
  function groupTerms(line) {
    let term;
    for (const base of [...line.children]) {
      if (!term) {
        term = document.createElement('span');
        line.append(term);
      }
      term.append(base);
      if (base.querySelector(':scope > .allowbreak')) term = null;
    }
    line.classList.add('terms');
  }
  if (window.katex) {
    for (const el of all('.tex')) {
      const tex = el.textContent;
      const displayMode = el.tagName === 'DIV';
      katex.render(tex, el, {displayMode,throwOnError:false,trust:false});
      if (displayMode && tex.includes('\\allowbreak')) {
        const line = el.querySelector('.katex-html');
        if (line) groupTerms(line);
      }
      if (tex === '\\square' && el.closest('.derivation')) el.classList.add('qed');
    }
  }
  // Prefer one line at near-normal size, then wrap before scaling long terms.
  const displays = all('div.tex');
  function fit() {
    const visible = displays.filter(el=>el.clientWidth);
    visible.forEach(el=>el.style.removeProperty('--fit'));
    const scale = visible.map(el=>{
      const terms = el.querySelector('.terms');
      const width = el.clientWidth;
      if (terms) {
        const total = [...terms.children].reduce((sum,t)=>sum+t.getBoundingClientRect().width,0);
        if (total * .88 <= width) return width / total;
      }
      return width / el.scrollWidth;
    });
    visible.forEach((el,i)=>{
      if (scale[i]<1) el.style.setProperty('--fit', Math.max(.82,scale[i]-.02));
    });
    const overflow = visible.map(el=>el.scrollWidth > el.clientWidth);
    visible.forEach((el,i)=>{
      if (overflow[i]) {
        el.tabIndex=0;
        el.setAttribute('aria-label','Scrollable equation');
      } else {
        el.removeAttribute('tabindex');
        el.removeAttribute('aria-label');
      }
    });
  }
  let scheduled;
  function scheduleFit() {
    cancelAnimationFrame(scheduled);
    scheduled = requestAnimationFrame(fit);
  }
  proofs.forEach(p=>p.addEventListener('toggle',()=>{if(p.open) scheduleFit()}));
  window.addEventListener('resize',scheduleFit);
  window.addEventListener('scroll',track,{passive:true});
  document.fonts.ready.then(()=>{
    fit();
    const target = document.getElementById(location.hash.slice(1));
    if (target) target.scrollIntoView();
    update();
  });
})();
