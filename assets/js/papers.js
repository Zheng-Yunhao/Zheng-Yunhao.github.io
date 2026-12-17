// Keep citations and request links in the publication manager's generated HTML.
(() => {
  const root = document.querySelector('.records');
  const filters = document.getElementById('filters');
  const input = filters.querySelector('input');
  const choices = filters.querySelector('.choices');
  const status = document.getElementById('result');
  const groups = [...root.querySelectorAll('h2, h3')];
  const papers = [...root.querySelectorAll('li')].map(item => {
    const group = item.parentElement.previousElementSibling;
    const text = item.textContent;
    const doi = item.querySelector('a[href*="doi.org/"]')?.href || '';
    const year = text.match(/\(((?:19|20)\d\d)\)/)?.[1] || '';
    const title = item.querySelector('strong');
    const journal = item.querySelector('em');
    if (title && journal && title.parentNode === journal.parentNode) {
      const authors = document.createElement('div');
      authors.className = 'authors';
      const source = document.createElement('div');
      source.className = 'source';
      const links = document.createElement('div');
      links.className = 'links';
      while (title.previousSibling) authors.prepend(title.previousSibling);
      while (title.nextSibling) source.append(title.nextSibling);
      for (const link of source.querySelectorAll('a')) {
        link.textContent = link.textContent.replace(/^\[|\]$/g, '');
        links.append(link);
      }
      title.className = 'paper-title';
      item.replaceChildren(title,authors,source,links);
    }
    return {item, year, selected:group?.id === 'selected-publications',
            text:(text+' '+doi).toLowerCase()};
  });
  if (!papers.length) return;
  const years = [...new Set(papers.map(p=>p.year).filter(Boolean))].sort().reverse();
  let active = 'all';
  const categories = [
    ['all','All publications',()=>true],
    ['selected','Selected',p=>p.selected],
    ...years.map(year=>[year,year,p=>p.year===year])
  ].map(([key,label,test]) => {
    const button = document.createElement('button');
    button.type = 'button';
    const count = document.createElement('span');
    button.append(label,count);
    button.addEventListener('click', () => {
      active = key;
      update();
    });
    choices.append(button);
    return {key,test,button,count};
  });
  function update() {
    if (root.getBoundingClientRect().top < 0 && document.activeElement?.closest('#filters')) {
      filters.closest('.library').scrollIntoView();
    }
    const tokens = input.value.toLowerCase().trim().split(/\s+/);
    const category = categories.find(c=>c.key===active);
    const matches = papers.filter(p=>tokens.every(t=>p.text.includes(t)));
    const shown = new Set(matches.filter(category.test));
    papers.forEach(p=>p.item.hidden=!shown.has(p));
    categories.forEach(c=>{
      c.count.textContent = matches.filter(c.test).length;
      c.button.setAttribute('aria-pressed',String(c===category));
    });
    for (const list of root.querySelectorAll('ul')) {
      list.hidden = !list.querySelector('li:not([hidden])');
    }
    groups.forEach(heading=>{
      let next = heading.nextElementSibling;
      heading.hidden = true;
      while (next && !next.matches('h2, '+heading.localName)) {
        if (next.matches('ul:not([hidden])')) { heading.hidden = false; break; }
        next = next.nextElementSibling;
      }
    });
    status.textContent = !shown.size ? 'No matching papers. Try another search or filter.' :
      input.value.trim() ? shown.size+(shown.size===1?' result':' results') : '';
  }
  input.addEventListener('input',update);
  update();
  filters.hidden = false;
})();
