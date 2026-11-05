/* Language selection for the open science statement only. */
(function () {
  'use strict';

  var storageKey = 'yunhaozheng.open-science.language';
  var root = document.documentElement;
  var copy = {
    zh: {
      lang: 'zh-CN',
      title: '我们关于开放科学的立场与承诺',
      description: '我们支持开放科学，也尊重科学研究背后的劳动。尽可能开放，明确开放承诺，及时兑现承诺，并在开放共享与研究者合理权益之间保持公平的平衡。'
    },
    en: {
      lang: 'en',
      title: 'Our Position and Commitments on Open Science',
      description: 'We support open science and respect the work behind research: share as openly as possible, make clear commitments, deliver on them promptly, and balance open sharing with researchers’ legitimate interests.'
    }
  };

  function valid(language) {
    return language === 'zh' || language === 'en';
  }

  function preferredLanguage() {
    try {
      var saved = window.localStorage.getItem(storageKey);
      if (valid(saved)) return saved;
    } catch (error) {
      // Browser preferences still work when storage is unavailable.
    }
    var languages = navigator.languages;
    if (!languages || !languages.length) languages = [navigator.language || ''];
    for (var index = 0; index < languages.length; index += 1) {
      var language = String(languages[index]).toLowerCase().split('-')[0];
      if (valid(language)) return language;
    }
    return 'en';
  }

  var selected = preferredLanguage();
  // Choose before the body is parsed, so the other translation does not flash.
  root.setAttribute('data-open-science-language', selected);
  root.lang = copy[selected].lang;

  function applyLanguage(language) {
    if (!valid(language)) return;
    selected = language;
    var text = copy[language];
    root.setAttribute('data-open-science-language', language);
    root.lang = text.lang;
    document.title = text.title + ' - Yunhao Zheng';

    var heading = document.querySelector('.page__title');
    if (heading) {
      heading.textContent = text.title;
      heading.setAttribute('data-open-science-localized', 'true');
    }
    document.querySelectorAll('[data-open-science-content]').forEach(function (panel) {
      panel.hidden = panel.getAttribute('data-open-science-content') !== language;
    });
    document.querySelectorAll('button[data-open-science-language]').forEach(function (button) {
      button.setAttribute('aria-pressed', String(button.getAttribute('data-open-science-language') === language));
    });
    document.querySelectorAll('meta[name="description"], meta[property="og:description"], meta[name="twitter:description"], meta[itemprop="description"]').forEach(function (meta) {
      meta.setAttribute('content', text.description);
    });
    document.querySelectorAll('meta[property="og:title"], meta[name="twitter:title"], meta[itemprop="headline"]').forEach(function (meta) {
      meta.setAttribute('content', text.title);
    });
  }

  function init() {
    applyLanguage(selected);
    var switcher = document.querySelector('.open-science-switcher');
    if (!switcher) return;
    switcher.hidden = false;
    switcher.querySelectorAll('button[data-open-science-language]').forEach(function (button) {
      button.addEventListener('click', function () {
        var language = button.getAttribute('data-open-science-language');
        if (!valid(language)) return;
        applyLanguage(language);
        try {
          window.localStorage.setItem(storageKey, language);
        } catch (error) {
          // Switching remains available for this visit when storage is blocked.
        }
      });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
}());
