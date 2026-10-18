/* Progressive presentation only: preserve all text, publication data and links. */
(function () {
  'use strict';
  function init() {
    if (document.documentElement.dataset.academicFlatReady) return;
    document.documentElement.dataset.academicFlatReady = 'true';
    var path = location.pathname;
    var content = document.querySelector('.page__content');
    if (path === '/' && content) {
      content.classList.add('academic-home');
      var research = content.querySelector(':scope > ul');
      if (research) research.classList.add('academic-research-list');
      var news = content.querySelector('h2#news');
      var list = news && news.nextElementSibling;
      if (news && list && list.tagName === 'UL') {
        var section = document.createElement('section');
        section.className = 'academic-news';
        section.setAttribute('aria-labelledby', news.id);
        news.parentNode.insertBefore(section, news);
        section.appendChild(news);
        section.appendChild(list);
        Array.prototype.forEach.call(list.children, function (item) {
          var date = item.firstElementChild;
          if (!date || date.tagName !== 'STRONG' || !/^\[\d{4}-\d{2}\]/.test(date.textContent)) return;
          item.classList.add('academic-news-entry');
          date.classList.add('academic-news-date');
          var body = document.createElement('div');
          while (date.nextSibling) body.appendChild(date.nextSibling);
          item.appendChild(body);
        });
      }
    }
    if (path === '/publications/') {
      var archive = document.querySelector('.archive');
      if (archive) archive.classList.add('academic-publications');
    }
    document.querySelectorAll('.page__content table, .archive table').forEach(function (table, index) {
      if (table.parentElement.classList.contains('academic-table-wrap')) return;
      var wrapper = document.createElement('div');
      wrapper.className = 'academic-table-wrap';
      wrapper.setAttribute('role', 'region');
      wrapper.setAttribute('aria-label', 'Table ' + (index + 1));
      wrapper.tabIndex = 0;
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
    document.querySelectorAll('#site-nav a[href]').forEach(function (link) {
      var url = new URL(link.href, location.href);
      if (url.origin === location.origin && (url.pathname === path || (url.pathname !== '/' && path.indexOf(url.pathname) === 0))) {
        link.setAttribute('aria-current', 'page');
      }
    });
    var theme = document.querySelector('#theme-toggle a');
    if (theme) {
      theme.removeAttribute('aria-labelledby');
      theme.setAttribute('aria-label', 'Toggle color theme');
      theme.tabIndex = 0;
      theme.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          theme.click();
        }
      });
    }
    var menu = document.querySelector('#site-nav > button');
    var hidden = document.querySelector('#site-nav .hidden-links');
    if (menu && hidden) {
      hidden.id = 'academic-hidden-navigation';
      menu.type = 'button';
      menu.setAttribute('aria-label', 'Toggle navigation');
      menu.setAttribute('aria-controls', hidden.id);
      menu.setAttribute('aria-expanded', 'false');
      menu.addEventListener('click', function () {
        requestAnimationFrame(function () { menu.setAttribute('aria-expanded', String(!hidden.classList.contains('hidden'))); });
      });
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
}());
