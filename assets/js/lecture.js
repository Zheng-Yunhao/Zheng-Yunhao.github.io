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
  function track() {
    let active = 0;
    chapters.forEach((section,i) => {
      if (section.getBoundingClientRect().top <= 120) active = i;
    });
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
  if (window.katex) {
    for (const el of all('.tex')) {
      katex.render(el.textContent, el, {displayMode:el.tagName==='DIV',throwOnError:false,trust:false});
    }
  }
  // Scale moderately long expressions. Keep larger derivations scrollable.
  const displays = all('div.tex');
  function fit() {
    const visible = displays.filter(el=>el.clientWidth);
    visible.forEach(el=>el.style.removeProperty('--fit'));
    const scale = visible.map(el=>Math.min(1,el.clientWidth/el.scrollWidth));
    visible.forEach((el,i)=>{
      if (scale[i]<1) el.style.setProperty('--fit', Math.max(.82,scale[i]-.01));
      if (scale[i]<.83) {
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
