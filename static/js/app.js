let _attI18nCatalog = null;

function attI18nCatalog() {
  if (_attI18nCatalog) {
    return _attI18nCatalog;
  }
  const el = document.getElementById('att-i18n');
  if (!el) {
    _attI18nCatalog = {};
    return _attI18nCatalog;
  }
  try {
    _attI18nCatalog = JSON.parse(el.textContent) || {};
  } catch (err) {
    _attI18nCatalog = {};
  }
  return _attI18nCatalog;
}

function attText(key, fallback) {
  const value = attI18nCatalog()[key];
  return (value == null || value === '') ? fallback : value;
}

function attFormat(template, vars) {
  return String(template).replace(/\{(\w+)\}/g, (match, name) => (
    vars && Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match
  ));
}

function toggleTheme() {
  const h = document.documentElement;
  const d = h.getAttribute('data-theme');
  const next = d === 'dark' ? 'light' : 'dark';
  h.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
}

// Initialize theme from localStorage
(function() {
  const saved = localStorage.getItem('theme');
  if (saved) {
    document.documentElement.setAttribute('data-theme', saved);
  }
  // Prevent browser from restoring scroll position automatically
  if ('scrollRestoration' in history) {
    history.scrollRestoration = 'manual';
  }
})();

// Reusable functions for mention editing (will be expanded in Stage 4)
function selectCat(btn, cls, color) {
  document.querySelectorAll('.mep-cat').forEach(b => b.classList.remove('sel'));
  btn.classList.add('sel');
  const target = document.getElementById('target-mention');
  if(target) {
    target.className = 'men '+cls+' editing-active';
  }
}

function initEntityPanel() {
  const meetBody = document.querySelector('.meet-body');
  const quotesTarget = document.getElementById('entity-quotes-panel');
  const transcriptCol = document.getElementById('transcript-col');
  const transcriptBody = transcriptCol?.querySelector('.transcript-body') || transcriptCol;
  if (!meetBody || !quotesTarget) {
    return;
  }

  let activeFilter = 'all';
  let entitySearchQuery = '';
  let transcriptSearchQuery = '';
  let transcriptSpeakerFilterId = null;
  let entitySpeakerFilterId = null;
  const entityPanel = meetBody.querySelector('.entity-panel');
  const epTabs = meetBody.querySelector('.ep-tabs');
  const entitySearchInput = entityPanel?.querySelector('[data-entity-search]');
  const entitySearchClear = entityPanel?.querySelector('[data-entity-search-clear]');
  const transcriptSearchInput = transcriptCol?.querySelector('[data-transcript-search]');
  const transcriptSearchClear = transcriptCol?.querySelector('[data-transcript-search-clear]');
  const transcriptSearchMeta = transcriptCol?.querySelector('[data-transcript-search-meta]');
  const turnSearchTextCache = new WeakMap();
  const turnTextHtmlCache = new WeakMap();
  const supportsCssHighlight = typeof CSS !== 'undefined'
    && CSS.highlights
    && typeof Highlight !== 'undefined';
  let floatTip = null;

  function ensureFloatTip() {
    if (!floatTip) {
      floatTip = document.createElement('div');
      floatTip.className = 'ep-float-tip';
      floatTip.setAttribute('role', 'tooltip');
      document.body.appendChild(floatTip);
    }
    return floatTip;
  }

  function hideFloatTip() {
    if (floatTip) {
      floatTip.classList.remove('on');
    }
  }

  function showFloatTip(chip) {
    const source = chip.querySelector('.chip-tip');
    const tip = ensureFloatTip();
    if (!source || !tip) {
      return;
    }
    const text = (source.textContent || '').trim();
    if (!text) {
      return;
    }
    const chipRect = chip.getBoundingClientRect();
    
    tip.textContent = text;
    tip.classList.add('on');
    
    const tipRect = tip.getBoundingClientRect();
    let top = chipRect.top - tipRect.height - 6;
    if (top < 10) {
      top = chipRect.bottom + 6;
    }
    
    tip.style.left = `${chipRect.left + chipRect.width / 2}px`;
    tip.style.top = `${top}px`;
  }

  if (epTabs) {
    epTabs.addEventListener('pointerover', (event) => {
      const chip = event.target.closest('.chip-with-count');
      if (!chip || !epTabs.contains(chip) || !chip.querySelector('.chip-tip')) {
        return;
      }
      showFloatTip(chip);
    });
    epTabs.addEventListener('pointerout', (event) => {
      const chip = event.target.closest('.chip-with-count');
      if (!chip) {
        return;
      }
      const related = event.relatedTarget;
      if (related && chip.contains(related)) {
        return;
      }
      hideFloatTip();
    });
    epTabs.addEventListener('scroll', hideFloatTip, { passive: true });
  }

  function getTabs() {
    return meetBody.querySelectorAll('.ep-tab[data-filter]');
  }

  function getSpeakerTabs() {
    return meetBody.querySelectorAll('.spk-tab[data-speaker-filter]');
  }

  function getItems() {
    return meetBody.querySelectorAll('.entity-item[data-category]');
  }

  function getMentions() {
    return meetBody.querySelectorAll('.men[data-category]');
  }

  function getSpeakerTriggers() {
    return meetBody.querySelectorAll('.speaker-quotes-trigger[data-meeting-speaker-id]');
  }

  function getTurns() {
    return meetBody.querySelectorAll('.turn-group');
  }

  function parseCounts(raw) {
    if (!raw) {
      return {};
    }
    try {
      return JSON.parse(raw);
    } catch (_err) {
      return {};
    }
  }

  function itemMatchesSpeaker(item, speakerId) {
    if (!speakerId) {
      return true;
    }
    const ids = (item.dataset.meetingSpeakerIds || '').split(/\s+/).filter(Boolean);
    return ids.includes(speakerId);
  }

  function itemCountForSpeaker(item, speakerId) {
    if (!speakerId) {
      return Number(item.dataset.fullCount || item.dataset.reviewCount || 0);
    }
    const counts = parseCounts(item.dataset.speakerCounts);
    return Number(counts[speakerId] || 0);
  }

  function itemReviewCountForSpeaker(item, speakerId) {
    if (!speakerId) {
      return Number(item.dataset.reviewCount || 0);
    }
    const counts = parseCounts(item.dataset.speakerReviewCounts);
    return Number(counts[speakerId] || 0);
  }

  function refreshEntityCounts() {
    let total = 0;
    let review = 0;
    const byCategory = {};

    getItems().forEach(item => {
      if (!itemMatchesSpeaker(item, entitySpeakerFilterId)) {
        return;
      }
      const count = itemCountForSpeaker(item, entitySpeakerFilterId);
      const reviewCount = itemReviewCountForSpeaker(item, entitySpeakerFilterId);
      total += count;
      review += reviewCount;
      const category = item.dataset.category;
      byCategory[category] = (byCategory[category] || 0) + count;

      const countEl = item.querySelector('.ent-count');
      if (countEl) {
        countEl.textContent = `${count}×`;
      }
    });

    getTabs().forEach(tab => {
      const filter = tab.dataset.filter;
      const label = tab.dataset.tabLabel || tab.textContent.split(' (')[0];
      let count = Number(tab.dataset.fullCount || 0);
      if (entitySpeakerFilterId) {
        if (filter === 'all') {
          count = total;
        } else if (filter === 'review') {
          count = review;
        } else {
          count = byCategory[filter] || 0;
        }
      }
      const countEl = tab.querySelector('[data-ep-tab-count]');
      if (countEl) {
        countEl.textContent = String(count);
      } else {
        tab.textContent = `${label} (${count})`;
      }
      const hideEmpty = Boolean(entitySpeakerFilterId) && filter !== 'all' && count === 0;
      tab.classList.toggle('is-hidden', hideEmpty);
    });
  }

  function scrollTabIntoView(tab) {
    const tabs = tab?.parentElement;
    if (!tab || !tabs) {
      return;
    }
    const tabRect = tab.getBoundingClientRect();
    const tabsRect = tabs.getBoundingClientRect();
    if (tabRect.left < tabsRect.left) {
      tabs.scrollLeft -= tabsRect.left - tabRect.left;
    } else if (tabRect.right > tabsRect.right) {
      tabs.scrollLeft += tabRect.right - tabsRect.right;
    }
  }

  function setActiveTab(filter) {
    let activeTab = null;
    getTabs().forEach(tab => {
      const isActive = tab.dataset.filter === filter;
      tab.classList.toggle('active', isActive);
      if (isActive) {
        activeTab = tab;
      }
    });
    if (activeTab && !activeTab.classList.contains('is-hidden')) {
      scrollTabIntoView(activeTab);
    }
  }

  function setActiveSpeakerTab(speakerId) {
    let activeTab = null;
    getSpeakerTabs().forEach(tab => {
      const tabId = tab.dataset.speakerFilter || '';
      const isActive = speakerId ? tabId === speakerId : tabId === '';
      tab.classList.toggle('active', isActive);
      tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
      if (isActive) {
        activeTab = tab;
      }
    });
    if (activeTab) {
      scrollTabIntoView(activeTab);
    }
  }

  function getTurnSearchText(turn) {
    const cached = turnSearchTextCache.get(turn);
    if (cached !== undefined) {
      return cached;
    }
    const textEl = turn.querySelector('.turn-text');
    const text = String(textEl?.textContent || '').toLowerCase();
    turnSearchTextCache.set(turn, text);
    return text;
  }

  function turnMatchesSearch(turn) {
    if (!transcriptSearchQuery) {
      return true;
    }
    return getTurnSearchText(turn).includes(transcriptSearchQuery);
  }

  function collectMatchRanges(root, query) {
    const ranges = [];
    if (!root || !query) {
      return ranges;
    }
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node = walker.nextNode();
    while (node) {
      const value = node.nodeValue || '';
      const lower = value.toLowerCase();
      let from = 0;
      let idx = lower.indexOf(query, from);
      while (idx !== -1) {
        const range = document.createRange();
        range.setStart(node, idx);
        range.setEnd(node, idx + query.length);
        ranges.push(range);
        from = idx + query.length;
        idx = lower.indexOf(query, from);
      }
      node = walker.nextNode();
    }
    return ranges;
  }

  function rememberTurnTextHtml(textEl) {
    if (!turnTextHtmlCache.has(textEl)) {
      turnTextHtmlCache.set(textEl, textEl.innerHTML);
    }
    return turnTextHtmlCache.get(textEl);
  }

  function restoreTurnTextHtml(textEl) {
    const original = turnTextHtmlCache.get(textEl);
    if (original !== undefined && textEl.innerHTML !== original) {
      textEl.innerHTML = original;
    }
  }

  function clearMarkHighlights() {
    getTurns().forEach(turn => {
      const textEl = turn.querySelector('.turn-text');
      if (textEl) {
        restoreTurnTextHtml(textEl);
      }
    });
  }

  function applyMarkHighlights() {
    getTurns().forEach(turn => {
      const textEl = turn.querySelector('.turn-text');
      if (!textEl) {
        return;
      }
      rememberTurnTextHtml(textEl);
      restoreTurnTextHtml(textEl);
      if (turn.classList.contains('is-hidden') || !transcriptSearchQuery) {
        return;
      }
      const ranges = collectMatchRanges(textEl, transcriptSearchQuery);
      // Wrap from the end so earlier offsets stay valid.
      for (let i = ranges.length - 1; i >= 0; i -= 1) {
        const mark = document.createElement('mark');
        mark.className = 'transcript-hit';
        try {
          ranges[i].surroundContents(mark);
        } catch (_err) {
          // Skip rare cross-element ranges; CSS Highlight path avoids this.
        }
      }
    });
  }

  function clearTranscriptHighlights() {
    if (supportsCssHighlight) {
      CSS.highlights.delete('transcript-search');
      return;
    }
    clearMarkHighlights();
  }

  function applyTranscriptHighlights() {
    clearTranscriptHighlights();
    if (!transcriptSearchQuery) {
      return;
    }
    if (supportsCssHighlight) {
      const ranges = [];
      getTurns().forEach(turn => {
        if (turn.classList.contains('is-hidden')) {
          return;
        }
        const textEl = turn.querySelector('.turn-text');
        if (!textEl) {
          return;
        }
        ranges.push(...collectMatchRanges(textEl, transcriptSearchQuery));
      });
      if (ranges.length) {
        const highlight = new Highlight();
        ranges.forEach(range => {
          highlight.add(range);
        });
        CSS.highlights.set('transcript-search', highlight);
      }
      return;
    }
    applyMarkHighlights();
  }

  function filterTurns() {
    let visibleCount = 0;
    getTurns().forEach(turn => {
      const turnSpeakerId = turn.dataset.meetingSpeakerId || '';
      const speakerOk = !transcriptSpeakerFilterId || turnSpeakerId === transcriptSpeakerFilterId;
      const visible = speakerOk && turnMatchesSearch(turn);
      turn.classList.toggle('is-hidden', !visible);
      if (visible) {
        visibleCount += 1;
      }
    });
    syncTranscriptSearchMeta(visibleCount);
    applyTranscriptHighlights();
  }

  function syncTranscriptSearchMeta(visibleCount) {
    if (!transcriptSearchMeta) {
      return;
    }
    if (!transcriptSearchQuery) {
      transcriptSearchMeta.hidden = true;
      transcriptSearchMeta.textContent = '';
      return;
    }
    const label = visibleCount === 1
      ? attText('matchOne', '1 match')
      : attFormat(attText('matchOther', '{n} matches'), { n: visibleCount });
    transcriptSearchMeta.textContent = label;
    transcriptSearchMeta.hidden = false;
  }

  function syncTranscriptSearchUi() {
    if (!transcriptSearchInput) {
      return;
    }
    const hasQuery = Boolean(transcriptSearchInput.value.trim());
    transcriptSearchInput.classList.toggle('has-clear', hasQuery);
    if (transcriptSearchClear) {
      transcriptSearchClear.hidden = !hasQuery;
    }
  }

  function setTranscriptSearchQuery(raw) {
    transcriptSearchQuery = String(raw || '').trim().toLowerCase();
    syncTranscriptSearchUi();
    filterTurns();
  }

  function syncSpeakerFilterUi() {
    filterTurns();
    setActiveSpeakerTab(transcriptSpeakerFilterId);
  }

  function filterMentions(filter) {
    getMentions().forEach(mention => {
      let visible = filter === 'all';
      if (filter === 'review') {
        visible = mention.dataset.needsReview === 'true';
      } else if (filter !== 'all') {
        visible = mention.dataset.category === filter;
      }
      if (entitySpeakerFilterId) {
        visible = visible && mention.dataset.meetingSpeakerId === entitySpeakerFilterId;
      }
      mention.classList.toggle('men-dimmed', !visible);
    });
  }

  function textMatchesQuery(text) {
    if (!entitySearchQuery) {
      return true;
    }
    return String(text || '').toLowerCase().includes(entitySearchQuery);
  }

  function itemMatchesSearch(item) {
    if (!entitySearchQuery) {
      return true;
    }
    const name = item.querySelector('.ent-name')?.textContent || '';
    const meta = item.querySelector('.ent-meta')?.textContent || '';
    const key = item.dataset.entityKey || '';
    return textMatchesQuery(name) || textMatchesQuery(meta) || textMatchesQuery(key);
  }

  function syncEntitySearchUi() {
    if (!entitySearchInput) {
      return;
    }
    const hasQuery = Boolean(entitySearchInput.value.trim());
    entitySearchInput.classList.toggle('has-clear', hasQuery);
    if (entitySearchClear) {
      entitySearchClear.hidden = !hasQuery;
    }
  }

  function setEntitySearchQuery(raw) {
    entitySearchQuery = String(raw || '').trim().toLowerCase();
    syncEntitySearchUi();
    applyFilter(activeFilter, false);
  }

  function applyFilter(filter, shouldCloseQuotes) {
    if (shouldCloseQuotes) {
      resetQuotesUi();
      entitySpeakerFilterId = null;
      refreshEntityCounts();
    }
    activeFilter = filter || 'all';
    getItems().forEach(item => {
      let visible = activeFilter === 'all';
      if (activeFilter === 'review') {
        visible = itemReviewCountForSpeaker(item, entitySpeakerFilterId) > 0;
      } else if (activeFilter !== 'all') {
        visible = item.dataset.category === activeFilter;
      }
      visible = visible && itemMatchesSpeaker(item, entitySpeakerFilterId);
      if (entitySpeakerFilterId) {
        visible = visible && itemCountForSpeaker(item, entitySpeakerFilterId) > 0;
      }
      visible = visible && itemMatchesSearch(item);
      item.classList.toggle('is-hidden', !visible);
    });

    setActiveTab(activeFilter);
    filterMentions(activeFilter);
  }

  function setEntitySpeakerFilter(speakerId) {
    entitySpeakerFilterId = speakerId || null;
    if (entitySpeakerFilterId && activeFilter !== 'all' && activeFilter !== 'review') {
      const activeTab = meetBody.querySelector(`.ep-tab[data-filter="${CSS.escape(activeFilter)}"]`);
      if (activeTab?.classList.contains('is-hidden')) {
        activeFilter = 'all';
      }
    }
    refreshEntityCounts();
    applyFilter(activeFilter, false);
  }

  function setTranscriptSpeakerFilter(speakerId) {
    transcriptSpeakerFilterId = speakerId || null;
    syncSpeakerFilterUi();
  }

  function setSpeakerFilter(speakerId) {
    setEntitySpeakerFilter(speakerId);
    setTranscriptSpeakerFilter(speakerId);
  }

  function scrollToTurn(turnId, behavior = 'smooth') {
    if (!turnId || !transcriptBody) {
      return;
    }
    const turn = document.getElementById(turnId);
    if (!turn || turn.classList.contains('is-hidden')) {
      return;
    }

    meetBody.querySelectorAll('.turn-group.turn-focus').forEach(candidate => {
      candidate.classList.remove('turn-focus');
    });
    turn.classList.add('turn-focus');

    const bodyRect = transcriptBody.getBoundingClientRect();
    const turnRect = turn.getBoundingClientRect();
    const turnTop = transcriptBody.scrollTop + (turnRect.top - bodyRect.top);
    const target = Math.max(0, turnTop - (transcriptBody.clientHeight / 2) + (turn.clientHeight / 2));
    transcriptBody.scrollTo({ top: target, behavior: behavior });
  }

  function scrollEntityIntoView(item) {
    const epBody = meetBody.querySelector('.ep-body');
    if (!epBody || !item) {
      return;
    }
    const bodyRect = epBody.getBoundingClientRect();
    const itemRect = item.getBoundingClientRect();
    const delta = itemRect.top - bodyRect.top - (epBody.clientHeight / 2) + (itemRect.height / 2);
    epBody.scrollTo({ top: Math.max(0, epBody.scrollTop + delta), behavior: 'smooth' });
  }

  function selectEntityInPanel(entityKey, category) {
    if (!entityKey) {
      return;
    }

    applyFilter(category || 'all', true);

    let matchedItem = null;
    getItems().forEach(candidate => {
      const match = candidate.dataset.entityKey === entityKey;
      candidate.classList.toggle('active-ent', match);
      if (match) {
        matchedItem = candidate;
      }
    });
    getMentions().forEach(mention => {
      mention.classList.toggle('selected', mention.dataset.entityKey === entityKey);
    });

    if (matchedItem) {
      scrollEntityIntoView(matchedItem);
    }
  }

  function getQuotesPanel() {
    return quotesTarget.querySelector('[data-quotes-panel]');
  }

  function clampQuotesPosition(left, top) {
    if (!transcriptCol) {
      return { left, top };
    }
    const pad = 8;
    const bodyRect = meetBody.getBoundingClientRect();
    const colRect = transcriptCol.getBoundingClientRect();
    const width = quotesTarget.offsetWidth || 420;
    const height = quotesTarget.offsetHeight || 72;

    const minLeft = colRect.left - bodyRect.left + pad;
    const maxLeft = colRect.right - bodyRect.left - width - pad;
    const minTop = colRect.top - bodyRect.top + pad;
    const maxTop = colRect.bottom - bodyRect.top - height - pad;

    return {
      left: Math.min(Math.max(left, minLeft), Math.max(minLeft, maxLeft)),
      top: Math.min(Math.max(top, minTop), Math.max(minTop, maxTop)),
    };
  }

  function setQuotesPosition(left, top) {
    const next = clampQuotesPosition(left, top);
    quotesTarget.style.left = `${next.left}px`;
    quotesTarget.style.top = `${next.top}px`;
    quotesTarget.dataset.dragged = 'true';
  }

  function reclampQuotesPosition() {
    if (quotesTarget.dataset.dragged !== 'true') {
      return;
    }
    const left = parseFloat(quotesTarget.style.left || '0');
    const top = parseFloat(quotesTarget.style.top || '0');
    setQuotesPosition(left, top);
  }

  function initQuotesDrag() {
    let drag = null;

    quotesTarget.addEventListener('pointerdown', event => {
      const handle = event.target.closest('.eqp-top');
      if (!handle || !quotesTarget.contains(handle)) {
        return;
      }
      if (event.target.closest('button, a, input, textarea, select, .eqp-nav')) {
        return;
      }
      if (event.button !== 0) {
        return;
      }

      const bodyRect = meetBody.getBoundingClientRect();
      const panelRect = quotesTarget.getBoundingClientRect();
      drag = {
        pointerId: event.pointerId,
        offsetX: event.clientX - panelRect.left,
        offsetY: event.clientY - panelRect.top,
        bodyLeft: bodyRect.left,
        bodyTop: bodyRect.top,
      };
      quotesTarget.classList.add('is-dragging');
      handle.setPointerCapture(event.pointerId);
      event.preventDefault();
    });

    quotesTarget.addEventListener('pointermove', event => {
      if (!drag || event.pointerId !== drag.pointerId) {
        return;
      }
      const left = event.clientX - drag.bodyLeft - drag.offsetX;
      const top = event.clientY - drag.bodyTop - drag.offsetY;
      setQuotesPosition(left, top);
    });

    function endDrag(event) {
      if (!drag || event.pointerId !== drag.pointerId) {
        return;
      }
      drag = null;
      quotesTarget.classList.remove('is-dragging');
      reclampQuotesPosition();
    }

    quotesTarget.addEventListener('pointerup', endDrag);
    quotesTarget.addEventListener('pointercancel', endDrag);
  }

  initQuotesDrag();
  window.addEventListener('resize', reclampQuotesPosition);

  function getQuoteButtons(panel) {
    return Array.from((panel || getQuotesPanel())?.querySelectorAll('.eqp-quote[data-quote-index]') || []);
  }

  function syncCollapsedQuotePreview(panel, activeQuote, collapsed) {
    const preview = panel.querySelector('[data-quotes-current]');
    const entityEl = panel.querySelector('[data-quotes-current-entity]');
    const metaEl = panel.querySelector('[data-quotes-current-meta]');
    if (!preview || !entityEl || !metaEl) {
      return;
    }
    if (!collapsed || !activeQuote) {
      preview.hidden = true;
      entityEl.textContent = '';
      metaEl.textContent = '';
      return;
    }
    const hit = activeQuote.querySelector('.eqp-hit');
    const text = activeQuote.querySelector('.eqp-text');
    entityEl.textContent = (hit?.textContent || text?.textContent || '').trim();
    const speaker = (activeQuote.querySelector('.spk-name')?.textContent || '').trim();
    const timestamp = (activeQuote.querySelector('.spk-ts')?.textContent || '').trim();
    metaEl.textContent = [speaker, timestamp].filter(Boolean).join(' · ');
    preview.hidden = !entityEl.textContent;
  }

  function syncQuoteNav(panel, index) {
    if (!panel) {
      return;
    }
    const quotes = getQuoteButtons(panel);
    const count = quotes.length;
    const safeIndex = count ? Math.min(Math.max(index, 0), count - 1) : 0;
    panel.dataset.activeQuoteIndex = String(safeIndex);

    quotes.forEach((quote, i) => {
      quote.classList.toggle('is-active', i === safeIndex);
    });

    const nav = panel.querySelector('[data-quotes-nav]');
    const prevBtn = panel.querySelector('[data-quote-prev]');
    const nextBtn = panel.querySelector('[data-quote-next]');
    const pos = panel.querySelector('[data-quote-pos]');
    const collapsed = panel.classList.contains('is-collapsed');
    const showNav = collapsed && count > 1;

    if (nav) {
      nav.hidden = !showNav;
    }
    if (pos) {
      pos.textContent = count ? `${safeIndex + 1} / ${count}` : '0 / 0';
    }
    if (prevBtn) {
      prevBtn.disabled = !showNav || safeIndex <= 0;
    }
    if (nextBtn) {
      nextBtn.disabled = !showNav || safeIndex >= count - 1;
    }

    const active = quotes[safeIndex];
    syncCollapsedQuotePreview(panel, active, collapsed);
    if (active) {
      scrollToTurn(active.dataset.turnId);
    }
  }

  function setQuotesCollapsed(panel, collapsed) {
    if (!panel) {
      return;
    }
    panel.classList.toggle('is-collapsed', collapsed);
    const toggle = panel.querySelector('[data-toggle-quotes-collapse]');
    if (toggle) {
      toggle.setAttribute('aria-label', collapsed ? attText('expandQuotes', 'Expand quotes') : attText('collapseQuotes', 'Collapse quotes'));
      toggle.title = collapsed ? attText('expand', 'Expand') : attText('collapse', 'Collapse');
    }
    const index = Number(panel.dataset.activeQuoteIndex || 0);
    syncQuoteNav(panel, index);
    requestAnimationFrame(reclampQuotesPosition);
  }

  function resetQuotesUi() {
    quotesTarget.innerHTML = '';
    quotesTarget.style.left = '';
    quotesTarget.style.top = '';
    delete quotesTarget.dataset.dragged;
    quotesTarget.classList.remove('is-dragging');
    getItems().forEach(item => item.classList.remove('active-ent'));
    getSpeakerTriggers().forEach(item => item.classList.remove('is-active'));
    getMentions().forEach(mention => mention.classList.remove('selected'));
    meetBody.querySelectorAll('.turn-group.turn-focus').forEach(turn => {
      turn.classList.remove('turn-focus');
    });
  }

  function clearQuotes() {
    resetQuotesUi();
    setEntitySpeakerFilter(null);
  }

  // After HTMX injects quotes, keep first item as active without forcing scroll yet.
  quotesTarget.addEventListener('htmx:afterSwap', () => {
    const panel = getQuotesPanel();
    if (!panel) {
      return;
    }
    panel.dataset.activeQuoteIndex = '0';
    const quotes = getQuoteButtons(panel);
    quotes.forEach((quote, i) => quote.classList.toggle('is-active', i === 0));
    const nav = panel.querySelector('[data-quotes-nav]');
    if (nav) {
      nav.hidden = true;
    }
  });

  if (epTabs) {
    epTabs.addEventListener('wheel', event => {
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) {
        return;
      }
      if (epTabs.scrollWidth <= epTabs.clientWidth) {
        return;
      }
      event.preventDefault();
      epTabs.scrollLeft += event.deltaY;
    }, { passive: false });
  }

  const spkTabs = meetBody.querySelector('.spk-tabs');
  if (spkTabs) {
    spkTabs.addEventListener('wheel', event => {
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) {
        return;
      }
      if (spkTabs.scrollWidth <= spkTabs.clientWidth) {
        return;
      }
      event.preventDefault();
      spkTabs.scrollLeft += event.deltaY;
    }, { passive: false });
  }

  // Capture before HTMX so a second click can close quotes instead of reloading them.
  meetBody.addEventListener('click', event => {
    if (event.target.closest('[data-entity-edit], [data-entity-bulk-category], a, button')) {
      return;
    }
    const item = event.target.closest('.entity-item[data-entity-key]');
    if (item && meetBody.contains(item) && item.classList.contains('active-ent')) {
      event.preventDefault();
      event.stopPropagation();
      clearQuotes();
      return;
    }
    const speakerTrigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (speakerTrigger && meetBody.contains(speakerTrigger) && speakerTrigger.classList.contains('is-active')) {
      event.preventDefault();
      event.stopPropagation();
      clearQuotes();
    }
  }, true);

  meetBody.addEventListener('htmx:beforeRequest', event => {
    const elt = event.detail?.elt;
    if (!elt) {
      return;
    }
    if (elt.classList.contains('entity-item') && elt.classList.contains('active-ent')) {
      event.preventDefault();
      clearQuotes();
      return;
    }
    if (elt.classList.contains('speaker-quotes-trigger') && elt.classList.contains('is-active')) {
      event.preventDefault();
      clearQuotes();
    }
  });

  meetBody.addEventListener('keydown', event => {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    const currentPreview = event.target.closest('[data-quotes-current]');
    if (currentPreview && quotesTarget.contains(currentPreview)) {
      event.preventDefault();
      currentPreview.click();
      return;
    }
    const trigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (!trigger || !meetBody.contains(trigger)) {
      return;
    }
    event.preventDefault();
    trigger.click();
  });

  meetBody.addEventListener('click', event => {
    const speakerTab = event.target.closest('.spk-tab[data-speaker-filter]');
    if (speakerTab && meetBody.contains(speakerTab)) {
      let nextSpeakerId = speakerTab.dataset.speakerFilter || null;
      // Re-clicking the active speaker clears the filter back to All.
      if (nextSpeakerId && nextSpeakerId === transcriptSpeakerFilterId) {
        nextSpeakerId = null;
      }
      quotesTarget.innerHTML = '';
      quotesTarget.style.left = '';
      quotesTarget.style.top = '';
      delete quotesTarget.dataset.dragged;
      quotesTarget.classList.remove('is-dragging');
      getItems().forEach(candidate => candidate.classList.remove('active-ent'));
      getMentions().forEach(candidate => candidate.classList.remove('selected'));
      getSpeakerTriggers().forEach(candidate => candidate.classList.remove('is-active'));
      meetBody.querySelectorAll('.turn-group.turn-focus').forEach(turn => {
        turn.classList.remove('turn-focus');
      });
      setSpeakerFilter(nextSpeakerId);
      return;
    }

    const tab = event.target.closest('.ep-tab[data-filter]');
    if (tab && meetBody.contains(tab)) {
      event.preventDefault();
      let nextFilter = tab.dataset.filter || 'all';
      // Re-clicking the active category/review tab clears back to All
      // (same pattern as speaker tabs).
      if (nextFilter !== 'all' && nextFilter === activeFilter) {
        nextFilter = 'all';
      }
      // Keep speaker quotes/filter when narrowing by category inside a speaker selection.
      applyFilter(nextFilter, !entitySpeakerFilterId);
      return;
    }

    const closeBtn = event.target.closest('[data-close-quotes]');
    if (closeBtn) {
      event.preventDefault();
      event.stopPropagation();
      applyFilter('all', true);
      return;
    }

    const toggleCollapse = event.target.closest('[data-toggle-quotes-collapse]');
    if (toggleCollapse) {
      event.preventDefault();
      event.stopPropagation();
      const panel = getQuotesPanel();
      setQuotesCollapsed(panel, !panel?.classList.contains('is-collapsed'));
      return;
    }

    const prevBtn = event.target.closest('[data-quote-prev]');
    if (prevBtn && !prevBtn.disabled) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const index = Number(panel?.dataset.activeQuoteIndex || 0);
      syncQuoteNav(panel, index - 1);
      return;
    }

    const nextBtn = event.target.closest('[data-quote-next]');
    if (nextBtn && !nextBtn.disabled) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const index = Number(panel?.dataset.activeQuoteIndex || 0);
      syncQuoteNav(panel, index + 1);
      return;
    }

    const currentPreview = event.target.closest('[data-quotes-current]');
    if (currentPreview && quotesTarget.contains(currentPreview)) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const quotes = getQuoteButtons(panel);
      const index = Number(panel?.dataset.activeQuoteIndex || 0);
      const activeQuote = quotes[index] || quotes.find(item => item.classList.contains('is-active'));
      if (activeQuote?.dataset.turnId) {
        scrollToTurn(activeQuote.dataset.turnId);
      }
      return;
    }

    const quote = event.target.closest('.eqp-quote');
    if (quote) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const index = Number(quote.dataset.quoteIndex || 0);
      if (panel) {
        panel.dataset.activeQuoteIndex = String(index);
        getQuoteButtons(panel).forEach((item, i) => {
          item.classList.toggle('is-active', i === index);
        });
      }
      scrollToTurn(quote.dataset.turnId);
      return;
    }

    const mention = event.target.closest('.men[data-entity-key]');
    if (mention && transcriptCol && transcriptCol.contains(mention)) {
      event.preventDefault();
      selectEntityInPanel(mention.dataset.entityKey, mention.dataset.category);
      return;
    }

    const item = event.target.closest('.entity-item[data-entity-key]');
    if (item && meetBody.contains(item)) {
      if (event.target.closest('[data-entity-edit], [data-entity-bulk-category], a, button')) {
        return;
      }
      const entityKey = item.dataset.entityKey;
      setSpeakerFilter(null);
      getItems().forEach(candidate => candidate.classList.remove('active-ent'));
      getSpeakerTriggers().forEach(candidate => candidate.classList.remove('is-active'));
      item.classList.add('active-ent');
      getMentions().forEach(candidate => {
        candidate.classList.toggle('selected', candidate.dataset.entityKey === entityKey);
      });
      return;
    }

    const speakerTrigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (speakerTrigger && meetBody.contains(speakerTrigger)) {
      const speakerId = speakerTrigger.dataset.meetingSpeakerId;
      getItems().forEach(candidate => candidate.classList.remove('active-ent'));
      getMentions().forEach(candidate => candidate.classList.remove('selected'));
      getSpeakerTriggers().forEach(candidate => {
        candidate.classList.toggle('is-active', candidate.dataset.meetingSpeakerId === speakerId);
      });
      setEntitySpeakerFilter(speakerId);
    }
  });

  function focusQuoteFromUrl() {
    const params = new URLSearchParams(window.location.search);
    const mentionId = params.get('mention');
    const hash = window.location.hash.replace(/^#/, '');
    const turnId = hash.startsWith('turn-') ? hash : '';
    const main = meetBody.closest('.main');

    // Skip auto-scroll on manual page refresh to respect "view from top" request
    const isReload = window.performance &&
                     window.performance.getEntriesByType("navigation")[0]?.type === 'reload';

    const entityId = params.get('entity');
    const speakerId = params.get('speaker');

    if (mentionId) {
      const mention = meetBody.querySelector(`.men[data-mention-id="${CSS.escape(mentionId)}"]`);
      if (mention) {
        selectEntityInPanel(mention.dataset.entityKey, mention.dataset.category);
        getMentions().forEach(candidate => {
          candidate.classList.toggle('selected', candidate.dataset.mentionId === mentionId);
        });
      }
    } else {
      if (entityId) {
        const item = meetBody.querySelector(`.entity-item[data-entity-id="${CSS.escape(entityId)}"]`);
        if (item) {
          selectEntityInPanel(item.dataset.entityKey, item.dataset.category);
        }
      }
      if (speakerId) {
        setEntitySpeakerFilter(speakerId);
      }
    }

    if (turnId && !isReload) {
      // Wait a frame so layout/filters settle before scrolling.
      requestAnimationFrame(() => scrollToTurn(turnId, 'auto'));
      return;
    }

    function resetTranscriptScroll() {
      if (transcriptBody) {
        transcriptBody.scrollTop = 0;
      }
      if (main) {
        main.scrollTop = 0;
      }
    }

    resetTranscriptScroll();
    requestAnimationFrame(resetTranscriptScroll);
  }

  focusQuoteFromUrl();

  if (entitySearchInput) {
    entitySearchInput.addEventListener('input', () => {
      setEntitySearchQuery(entitySearchInput.value);
    });
    entitySearchInput.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && entitySearchInput.value) {
        event.preventDefault();
        entitySearchInput.value = '';
        setEntitySearchQuery('');
      }
    });
  }
  if (entitySearchClear) {
    entitySearchClear.addEventListener('click', (event) => {
      event.preventDefault();
      if (!entitySearchInput) {
        return;
      }
      entitySearchInput.value = '';
      setEntitySearchQuery('');
      entitySearchInput.focus();
    });
  }
  syncEntitySearchUi();

  if (transcriptSearchInput) {
    transcriptSearchInput.addEventListener('input', () => {
      setTranscriptSearchQuery(transcriptSearchInput.value);
    });
    transcriptSearchInput.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && transcriptSearchInput.value) {
        event.preventDefault();
        transcriptSearchInput.value = '';
        setTranscriptSearchQuery('');
      }
    });
  }
  if (transcriptSearchClear) {
    transcriptSearchClear.addEventListener('click', (event) => {
      event.preventDefault();
      if (!transcriptSearchInput) {
        return;
      }
      transcriptSearchInput.value = '';
      setTranscriptSearchQuery('');
      transcriptSearchInput.focus();
    });
  }
  syncTranscriptSearchUi();
}

function initHistoryDrawer() {
  const drawer = document.querySelector('[data-history-drawer]');
  if (!drawer) {
    return;
  }
  const toggle = drawer.querySelector('[data-toggle-history-drawer]');
  const panel = drawer.querySelector('.history-drawer-body');
  if (!toggle || !panel) {
    return;
  }

  function setCollapsed(collapsed) {
    drawer.classList.toggle('is-collapsed', collapsed);
    panel.hidden = collapsed;
    toggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    toggle.title = collapsed ? attText('expandHistory', 'Expand history') : attText('collapseHistory', 'Collapse history');
  }

  setCollapsed(drawer.classList.contains('is-collapsed'));
  toggle.addEventListener('click', () => {
    setCollapsed(!drawer.classList.contains('is-collapsed'));
  });
}

function initSearchInputClears() {
  const syncSearchClear = (input) => {
    const wrap = input.closest('.search-wrap');
    const btn = wrap?.querySelector('[data-search-clear]');
    const hasValue = Boolean(String(input.value || '').trim());
    input.classList.toggle('has-clear', hasValue);
    if (btn) btn.hidden = !hasValue;
  };

  document.querySelectorAll('.search-wrap input.search-in').forEach((input) => {
    const wrap = input.closest('.search-wrap');
    if (!wrap?.querySelector('[data-search-clear]')) return;
    input.addEventListener('input', () => syncSearchClear(input));
    syncSearchClear(input);
  });

  document.querySelectorAll('[data-search-clear]').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const wrap = btn.closest('.search-wrap');
      const input = wrap?.querySelector('input.search-in');
      if (!input || !input.form) return;
      input.value = '';
      syncSearchClear(input);
      if (input.form.method.toLowerCase() !== 'get') return;
      if (typeof input.form.requestSubmit === 'function') {
        input.form.requestSubmit();
      } else {
        input.form.submit();
      }
    });
  });
}

function initAnalyticsFiltersClear() {
  const form = document.getElementById('pa-filters');
  const clearBtn = form?.querySelector('[data-pa-clear-filters]');
  if (!form || !clearBtn) return;

  const fieldValue = (name) => {
    const field = form.elements.namedItem(name);
    if (!field) return '';
    if (typeof field.value === 'string') return field.value.trim();
    return '';
  };

  const syncClear = () => {
    const impliedProject = form.getAttribute('data-implied-project') || '';
    const hasStatus = form.querySelectorAll('input[name="status"]:checked').length > 0;
    const tab = fieldValue('tab');
    const hasSummary = fieldValue('has_summary') || 'any';
    const sort = fieldValue('sort') || 'last_meeting';
    const active = Boolean(
      fieldValue('q')
      || (tab && tab !== 'all')
      || fieldValue('member')
      || fieldValue('meeting')
      || fieldValue('date_from')
      || fieldValue('date_to')
      || fieldValue('relation')
      || (hasSummary && hasSummary !== 'any')
      || (sort && sort !== 'last_meeting')
      || hasStatus
      || fieldValue('project') !== impliedProject
    );
    clearBtn.hidden = !active;
  };

  form.addEventListener('input', syncClear);
  form.addEventListener('change', syncClear);
  document.body.addEventListener('htmx:afterSwap', (event) => {
    if (event.target?.id === 'pa-dynamic') syncClear();
  });
  syncClear();
}

function navigateGetForm(form) {
  if (!form) return;
  const action = form.getAttribute('action') || window.location.href;
  const url = new URL(action, window.location.origin);
  const params = new URLSearchParams();
  for (const [key, value] of new FormData(form).entries()) {
    if (String(value).trim() === '') continue;
    params.append(key, value);
  }
  url.search = params.toString();
  window.location.assign(url.href);
}

function resetProjectScopedFilterFields(form) {
  ['meeting', 'member', 'entity'].forEach((name) => {
    const field = form.querySelector(`[name="${name}"]`);
    if (field) field.value = '';
  });
}

function isFullPageProjectFilter(select) {
  return Boolean(
    select
    && select.name === 'project'
    && select.matches('[data-full-page-filter]')
    && select.form
  );
}

function initFilterSelectClears() {
  const syncFilterSelectClear = (select) => {
    const wrap = select.closest('.filter-select');
    const btn = wrap?.querySelector('[data-filter-select-clear]');
    const defaultValue = select.dataset.filterSelectDefault ?? '';
    const isActive = select.value !== defaultValue;
    select.classList.toggle('has-clear', isActive);
    if (btn) btn.hidden = !isActive;
  };

  // Capture-phase so this runs before HTMX. Native form.submit() on a form with
  // hx-get does not reload the page; header/enqueue/options need a full GET.
  document.addEventListener('change', (event) => {
    const select = event.target;
    if (!(select instanceof HTMLSelectElement) || !isFullPageProjectFilter(select)) {
      return;
    }
    resetProjectScopedFilterFields(select.form);
    syncFilterSelectClear(select);
    navigateGetForm(select.form);
  }, true);

  document.querySelectorAll('select[data-filter-select]').forEach((select) => {
    select.addEventListener('change', () => {
      syncFilterSelectClear(select);
    });
    syncFilterSelectClear(select);
  });

  document.querySelectorAll('[data-filter-select-clear]').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const wrap = btn.closest('.filter-select');
      const select = wrap?.querySelector('select[data-filter-select]');
      if (!select || !select.form) return;

      select.value = select.dataset.filterSelectDefault ?? '';
      // Project scopes meeting/member/entity lists — drop them when project is cleared.
      if (select.name === 'project') {
        resetProjectScopedFilterFields(select.form);
      }
      syncFilterSelectClear(select);
      // GET filter bars apply via submit; POST export controls only reset locally.
      if (select.form.method.toLowerCase() !== 'get') return;
      if (isFullPageProjectFilter(select)) {
        navigateGetForm(select.form);
        return;
      }
      select.form.requestSubmit();
    });
  });
}

function initMaxConfidenceStep() {
  const input = document.querySelector('[data-max-confidence-step]');
  if (!input) return;

  const upBtn = document.querySelector('[data-max-confidence-up]');
  const downBtn = document.querySelector('[data-max-confidence-down]');
  const clearBtn = document.querySelector('[data-max-confidence-clear]');
  const STEP = 0.05;
  const EPS = 1e-9;
  const DEFAULT_VALUE = 1;

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function parseValue() {
    const value = parseFloat(input.value);
    return Number.isFinite(value) ? value : DEFAULT_VALUE;
  }

  function formatValue(value) {
    const clamped = clamp(value);
    const rounded = Math.round(clamped * 100) / 100;
    if (Math.abs(rounded - Math.round(rounded)) < EPS) {
      return String(Math.round(rounded));
    }
    return rounded.toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
  }

  function syncClearButton() {
    if (!clearBtn) return;
    clearBtn.hidden = Math.abs(parseValue() - DEFAULT_VALUE) < EPS;
  }

  function applyFilter() {
    input.form?.requestSubmit();
  }

  function setValue(value, { apply = false } = {}) {
    const next = formatValue(value);
    const changed = input.value !== next;
    input.value = next;
    syncClearButton();
    input.dispatchEvent(new Event('input', { bubbles: true }));
    if (apply && changed) {
      applyFilter();
    }
  }

  function stepValue(direction, { apply = false } = {}) {
    const value = parseValue();
    const units = value / STEP;
    let next;
    if (direction < 0) {
      const floored = Math.floor(units + EPS);
      next = (Math.abs(units - floored) < EPS ? floored - 1 : floored) * STEP;
    } else {
      const ceiled = Math.ceil(units - EPS);
      next = (Math.abs(units - ceiled) < EPS ? ceiled + 1 : ceiled) * STEP;
    }
    setValue(next, { apply });
  }

  // Browsers restore prior GET form values on reload; prefer the server-rendered value.
  const initial = input.dataset.initialValue;
  if (initial != null && initial !== '') {
    input.value = initial;
  }

  input.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      stepValue(-1, { apply: true });
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      stepValue(1, { apply: true });
    }
  });

  upBtn?.addEventListener('click', () => {
    stepValue(1, { apply: true });
    input.focus();
  });
  downBtn?.addEventListener('click', () => {
    stepValue(-1, { apply: true });
    input.focus();
  });
  clearBtn?.addEventListener('click', () => {
    setValue(DEFAULT_VALUE, { apply: true });
    input.focus();
  });


  input.addEventListener('input', syncClearButton);
  input.addEventListener('change', () => {
    setValue(parseValue());
    applyFilter();
  });
  syncClearButton();
}

const NOTIF_STORAGE_KEY = 'att.notifications.v1';
const NOTIF_MAX_ITEMS = 50;

function initNormalizeReportModal() {
  const modal = document.querySelector('[data-normalize-report-modal]');
  if (!modal || modal.dataset.normalizeReportReady === '1') {
    return window.__normalizeReportModal || null;
  }
  modal.dataset.normalizeReportReady = '1';

  const summaryEl = modal.querySelector('[data-normalize-report-summary]');
  const bodyEl = modal.querySelector('[data-normalize-report-body]');
  let lastFocus = null;

  function actionLabel(action) {
    if (action === 'rename') return attText('renamed', 'Renamed');
    if (action === 'merge') return attText('merged', 'Merged');
    return attText('unchanged', 'Unchanged');
  }

  function groupItems(items) {
    const groups = {
      rename: [],
      merge: [],
      unchanged: [],
    };
    (Array.isArray(items) ? items : []).forEach((item) => {
      const action = String(item && item.action ? item.action : 'unchanged');
      if (action === 'rename') groups.rename.push(item);
      else if (action === 'merge') groups.merge.push(item);
      else groups.unchanged.push(item);
    });
    return groups;
  }

  function renderGroup(title, items, actionClass) {
    if (!items.length) return '';
    const rows = items
      .map((item) => {
        const oldName = String(item.old_name || '');
        const newName = String(item.new_name || '');
        const category = String(item.category || '');
        const action = String(item.action || 'unchanged');
        const names =
          action === 'unchanged' || oldName === newName
            ? oldName || newName
            : `${oldName} → ${newName}`;
        return (
          `<li class="normalize-report-row">` +
          `<span class="normalize-report-action ${actionClass}">${actionLabel(action)}</span>` +
          `<span class="normalize-report-names">${escapeHtml(names)}` +
          (category
            ? `<span class="normalize-report-cat">${escapeHtml(category)}</span>`
            : '') +
          `</span></li>`
        );
      })
      .join('');
    return (
      `<section class="normalize-report-group">` +
      `<div class="normalize-report-group-title">${title} (${items.length})</div>` +
      `<ul class="normalize-report-list">${rows}</ul>` +
      `</section>`
    );
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function closeModal() {
    modal.hidden = true;
    document.body.style.overflow = '';
    if (lastFocus && typeof lastFocus.focus === 'function') {
      lastFocus.focus();
    }
  }

  function openModal(report) {
    if (!report || typeof report !== 'object') return;
    lastFocus = document.activeElement;
    const renamed = Number(report.renamed || 0);
    const merged = Number(report.merged || 0);
    const unchanged = Number(report.unchanged || 0);
    const entityCount = Number(report.entity_count || 0);
    if (summaryEl) {
      summaryEl.textContent =
        attFormat(attText('normalizeSummary', '{renamed} renamed · {merged} merged · {unchanged} unchanged'), {
          renamed,
          merged,
          unchanged,
        }) +
        (entityCount ? ` ${attFormat(attText('checkedCount', '({n} checked)'), { n: entityCount })}` : '');
    }
    const groups = groupItems(report.items);
    const html =
      renderGroup(attText('renamed', 'Renamed'), groups.rename, 'is-rename') +
      renderGroup(attText('merged', 'Merged'), groups.merge, 'is-merge') +
      renderGroup(attText('unchanged', 'Unchanged'), groups.unchanged, '');
    if (bodyEl) {
      bodyEl.innerHTML =
        html || `<div class="normalize-report-empty">${attText('noEntitiesInReport', 'No entities in this report.')}</div>`;
    }
    modal.hidden = false;
    document.body.style.overflow = 'hidden';
    const closeBtn = modal.querySelector('.normalize-report-close');
    if (closeBtn && typeof closeBtn.focus === 'function') closeBtn.focus();
  }

  modal.querySelectorAll('[data-normalize-report-close]').forEach((node) => {
    node.addEventListener('click', (event) => {
      event.preventDefault();
      closeModal();
    });
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !modal.hidden) {
      closeModal();
    }
  });

  document.querySelectorAll('[data-open-normalize-report]').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      const seed = document.getElementById('entity-normalize-report');
      if (!seed) return;
      try {
        openModal(JSON.parse(seed.textContent || '{}'));
      } catch (err) {
        // ignore malformed report payload
      }
    });
  });

  window.__normalizeReportModal = { openModal, closeModal };
  return window.__normalizeReportModal;
}

const CREATE_PROJECT_SENTINEL = '__create__';

function initCreateProjectModal() {
  const modal = document.querySelector('[data-create-project-modal]');
  if (!modal || modal.dataset.createProjectReady === '1') {
    return;
  }
  modal.dataset.createProjectReady = '1';

  let lastFocus = null;
  const nameInput = modal.querySelector('input[name="name"]');

  function openModal() {
    lastFocus = document.activeElement;
    modal.hidden = false;
    document.body.style.overflow = 'hidden';
    const focusTarget =
      modal.querySelector('.mep-input:invalid') ||
      modal.querySelector('.mep-input') ||
      nameInput;
    if (focusTarget && typeof focusTarget.focus === 'function') {
      focusTarget.focus();
      if (typeof focusTarget.select === 'function') {
        focusTarget.select();
      }
    }
  }

  function closeModal() {
    modal.hidden = true;
    document.body.style.overflow = '';
    if (lastFocus && typeof lastFocus.focus === 'function') {
      lastFocus.focus();
    }
  }

  modal.querySelectorAll('[data-create-project-close]').forEach((node) => {
    node.addEventListener('click', (event) => {
      event.preventDefault();
      closeModal();
    });
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !modal.hidden) {
      closeModal();
    }
  });

  document.querySelectorAll('[data-create-project-open]').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      openModal();
    });
  });

  document.querySelectorAll('select[name="project"].mep-input').forEach((select) => {
    if (select.dataset.createProjectOption === '1') {
      return;
    }
    select.dataset.createProjectOption = '1';

    const option = document.createElement('option');
    option.value = CREATE_PROJECT_SENTINEL;
    option.textContent = attText('createProject', 'Create project…');
    select.appendChild(option);

    select.addEventListener('focus', () => {
      select.dataset.prevProjectValue = select.value;
    });

    select.addEventListener('change', () => {
      if (select.value !== CREATE_PROJECT_SENTINEL) {
        select.dataset.prevProjectValue = select.value;
        return;
      }
      const previous = select.dataset.prevProjectValue || '';
      select.value = previous;
      openModal();
    });
  });

  if (!modal.hidden) {
    openModal();
  }
}

function initBulkCategoryModal() {
  const modal = document.querySelector('[data-bulk-category-modal]');
  if (!modal || modal.dataset.bulkCategoryReady === '1') {
    return;
  }
  modal.dataset.bulkCategoryReady = '1';

  const form = modal.querySelector('[data-bulk-category-form]');
  const summaryEl = modal.querySelector('[data-bulk-category-summary]');
  const keyInput = modal.querySelector('[data-bulk-category-entity-key]');
  const countInput = modal.querySelector('[data-bulk-category-expected-count]');
  const selectEl = modal.querySelector('[data-bulk-category-select]');
  const submitBtn = modal.querySelector('[data-bulk-category-submit]');
  let lastFocus = null;

  function closeModal() {
    modal.hidden = true;
    document.body.style.overflow = '';
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.classList.remove('is-busy');
    }
    if (lastFocus && typeof lastFocus.focus === 'function') {
      lastFocus.focus();
    }
  }

  function openModal(trigger) {
    if (!form || !keyInput || !countInput || !selectEl) {
      return;
    }
    lastFocus = document.activeElement;
    const entityKey = trigger.dataset.entityKey || '';
    const entityName = trigger.dataset.entityName || '';
    const entityCategory = trigger.dataset.entityCategory || '';
    const entityCount = trigger.dataset.entityCount || '0';
    keyInput.value = entityKey;
    countInput.value = entityCount;
    if (summaryEl) {
      summaryEl.textContent = entityName
        ? `${entityName} · ${entityCount}×`
        : `${entityCount}×`;
    }
    if (
      entityCategory
      && [...selectEl.options].some((opt) => opt.value === entityCategory)
    ) {
      selectEl.value = entityCategory;
    }
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.classList.remove('is-busy');
    }
    modal.hidden = false;
    document.body.style.overflow = 'hidden';
    selectEl.focus();
  }

  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-entity-bulk-category]');
    if (!trigger) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    openModal(trigger);
  }, true);

  modal.querySelectorAll('[data-bulk-category-close]').forEach((node) => {
    node.addEventListener('click', (event) => {
      event.preventDefault();
      closeModal();
    });
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !modal.hidden) {
      event.preventDefault();
      closeModal();
    }
  });

  if (form) {
    form.addEventListener('submit', () => {
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.classList.add('is-busy');
      }
    });
  }
}

function initEntitySummaryReportModal() {
  const modal = document.querySelector('[data-entity-summary-report-modal]');
  if (!modal || modal.dataset.entitySummaryReportReady === '1') {
    return window.__entitySummaryReportModal || null;
  }
  modal.dataset.entitySummaryReportReady = '1';

  const summaryEl = modal.querySelector('[data-entity-summary-report-summary]');
  const bodyEl = modal.querySelector('[data-entity-summary-report-body]');
  const tabsEl = modal.querySelector('[data-entity-summary-report-tabs]');
  const categoryTabsEl = modal.querySelector('[data-entity-summary-report-category-tabs]');
  const deleteBtn = modal.querySelector('[data-entity-summary-report-delete]');
  let lastFocus = null;
  let activeRelationFilter = 'all';
  let activeCategoryFilter = 'all';
  let activeEntityFilter = 'all';
  let activeEntityIdFilter = 'all';
  let emptyMessageEl = null;
  let reportItems = [];
  let deleteUrl = '';
  let currentReport = null;
  let deleting = false;

  const CATEGORY_ORDER = [
    'business_process',
    'system',
    'document',
    'requirement',
    'constraint',
    'metric',
    'role',
    'decision',
    'product_group',
  ];
  function categoryInfo(category) {
    const catalog = attI18nCatalog();
    const key = String(category || '');
    const meta = catalog.categories && catalog.categories[key];
    if (meta) {
      return { label: meta.code, display: meta.display, color: meta.color };
    }
    if (!key) {
      return {
        label: catalog.unknownCategoryCode || 'ENT',
        display: attText('unknownCategory', 'Unknown category'),
        color: 'primary',
      };
    }
    return {
      label: key.slice(0, 4).toUpperCase(),
      display: key.replace(/_/g, ' '),
      color: 'primary',
    };
  }

  function relationLabel(key) {
    const rels = attI18nCatalog().relations || {};
    const meta = rels[key];
    return (meta && meta.label) ? meta.label : key;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }


  function getCsrfToken() {
    try {
      const raw = document.body.getAttribute('hx-headers');
      if (raw) {
        const headers = JSON.parse(raw);
        if (headers && headers['X-CSRFToken']) return String(headers['X-CSRFToken']);
      }
    } catch (err) {
      // fall through
    }
    const match = document.cookie.match(/(?:^|; )csrftoken=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : '';
  }

  function canSelectRows() {
    return Boolean(deleteUrl);
  }

  function selectedSummaryIds() {
    if (!bodyEl) return [];
    return Array.from(
      bodyEl.querySelectorAll(
        '.entity-summary-report-row:not(.is-hidden) input[data-summary-id]:checked',
      ),
    )
      .map((input) => input.getAttribute('data-summary-id') || '')
      .filter(Boolean);
  }

  function updateDeleteButton() {
    if (!deleteBtn) return;
    const selectable = canSelectRows();
    deleteBtn.hidden = !selectable;
    if (!selectable) {
      deleteBtn.disabled = true;
      deleteBtn.textContent = attText('delete', 'Delete');
      return;
    }
    const count = selectedSummaryIds().length;
    deleteBtn.disabled = deleting || count === 0;
    deleteBtn.textContent = count > 0
      ? attFormat(attText('deleteWithCount', 'Delete ({n})'), { n: count })
      : attText('delete', 'Delete');
  }

  function formatDurationLabel(value) {
    if (value === null || value === undefined || value === '') return '';
    const total = Math.abs(Number(value));
    if (isNaN(total)) return '';
    if (total < 60) {
      return `${total.toFixed(1)}s`;
    }
    let minutes = Math.floor(total / 60);
    let seconds = Math.round(total % 60);
    if (seconds === 60) {
      minutes += 1;
      seconds = 0;
    }
    const secStr = seconds < 10 ? `0${seconds}` : `${seconds}`;
    return `${minutes}m ${secStr}s`;
  }

  function updateSummaryText(report) {
    if (!summaryEl) return;
    const items = Array.isArray(report?.items) ? report.items : reportItems;
    const created = Number(report?.created != null ? report.created : items.length);
    const tripleCount = Number(report?.triple_count || 0);
    const modelId = String(report?.model_id || '');
    const durationLabel = String(
      report?.duration_label ||
      (report?.duration_sec != null ? formatDurationLabel(report.duration_sec) : '')
    );
    summaryEl.textContent =
      attFormat(attText('summariesCreated', '{n} summaries'), { n: created }) +
      (tripleCount ? ` ${attFormat(attText('triplesCount', '({n} triples)'), { n: tripleCount })}` : '') +
      (modelId ? ` · ${modelId}` : '') +
      (durationLabel ? ` · ${durationLabel}` : '');
  }

  function syncReportSeed(report) {
    const seed = document.getElementById('entity-summary-report');
    if (!seed || !report) return;
    seed.textContent = JSON.stringify(report);
  }

  function setActiveRelationTab(filter) {
    activeRelationFilter = filter || 'all';
    if (!tabsEl) return;
    tabsEl.querySelectorAll('[data-relation-filter]').forEach((tab) => {
      const isActive = tab.getAttribute('data-relation-filter') === activeRelationFilter;
      tab.classList.toggle('active', isActive);
      tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });
  }

  function setActiveCategoryTab(filter) {
    activeCategoryFilter = filter || 'all';
    if (!categoryTabsEl) return;
    categoryTabsEl.querySelectorAll('[data-category-filter]').forEach((tab) => {
      const isActive = tab.getAttribute('data-category-filter') === activeCategoryFilter;
      tab.classList.toggle('active', isActive);
      tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });
  }

  function updateRelationCounts() {
    if (!tabsEl) return;
    const counts = Object.create(null);
    let total = 0;
    reportItems.forEach((item) => {
      const entityId = String(item.entity_id || '').trim();
      const entityName = String(item.entity_name || '').trim();
      if (activeEntityIdFilter !== 'all') {
        if (entityId !== activeEntityIdFilter) return;
      } else if (
        activeEntityFilter !== 'all' &&
        entityName !== activeEntityFilter
      ) {
        return;
      }
      const category = String(item.category || '').trim();
      if (activeCategoryFilter !== 'all' && category !== activeCategoryFilter) {
        return;
      }
      const relation = String(item.relation_type || '').trim();
      if (!relation) return;
      counts[relation] = (counts[relation] || 0) + 1;
      total += 1;
    });
    tabsEl.querySelectorAll('[data-relation-filter]').forEach((tab) => {
      const key = tab.getAttribute('data-relation-filter') || 'all';
      const countEl = tab.querySelector('[data-relation-count]');
      if (!countEl) return;
      countEl.textContent = String(key === 'all' ? total : counts[key] || 0);
    });
  }

  function applyFilters() {
    if (!bodyEl) return;
    const rows = bodyEl.querySelectorAll('.entity-summary-report-row');
    let visible = 0;
    rows.forEach((row) => {
      const relation = row.getAttribute('data-relation-type') || '';
      const category = row.getAttribute('data-category') || '';
      const entityId = row.getAttribute('data-entity-id') || '';
      const entityName = row.getAttribute('data-entity-name') || '';
      const showRelation =
        activeRelationFilter === 'all' || relation === activeRelationFilter;
      const showCategory =
        activeCategoryFilter === 'all' || category === activeCategoryFilter;
      let showEntity = true;
      if (activeEntityIdFilter !== 'all') {
        showEntity = entityId === activeEntityIdFilter;
      } else if (activeEntityFilter !== 'all') {
        showEntity = entityName === activeEntityFilter;
      }
      const show = showRelation && showCategory && showEntity;
      row.classList.toggle('is-hidden', !show);
      if (show) visible += 1;
    });
    if (emptyMessageEl) {
      emptyMessageEl.hidden = rows.length === 0 || visible > 0;
    }
    updateRelationCounts();
    updateDeleteButton();
  }

  function renderCategoryTabs(items) {
    if (!categoryTabsEl) return;
    const present = new Set();
    items.forEach((item) => {
      const category = String(item.category || '').trim();
      if (category) present.add(category);
    });
    const ordered = CATEGORY_ORDER.filter((key) => present.has(key));
    present.forEach((key) => {
      if (!CATEGORY_ORDER.includes(key)) ordered.push(key);
    });

    const allBtn = categoryTabsEl.querySelector('[data-category-filter="all"]');
    categoryTabsEl.querySelectorAll('[data-category-filter]:not([data-category-filter="all"])')
      .forEach((node) => node.remove());

    ordered.forEach((key) => {
      const info = categoryInfo(key);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className =
        `entity-summary-report-tab chip-with-count is-cat-${info.color}`;
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-selected', 'false');
      btn.setAttribute('data-category-filter', key);
      btn.setAttribute('aria-label', info.display);
      btn.innerHTML =
        `<span class="chip-tip" role="tooltip">${escapeHtml(info.display)}</span>` +
        `<span class="chip">${escapeHtml(info.label)}</span>`;
      categoryTabsEl.appendChild(btn);
    });

    if (allBtn && allBtn.parentElement === categoryTabsEl) {
      categoryTabsEl.insertBefore(allBtn, categoryTabsEl.firstChild);
    }
    setActiveCategoryTab(activeCategoryFilter);
  }

  function renderRows(items) {
    if (!bodyEl) return;
    const selectable = canSelectRows();
    bodyEl.classList.toggle('is-selectable', selectable);
    const html = items
      .map((item) => {
        const summaryId = String(item.summary_id || '');
        const entityId = String(item.entity_id || '');
        const entityName = String(item.entity_name || '');
        const speaker = String(item.speaker_label || '');
        const category = String(item.category || '');
        const relation = String(item.relation_type || '');
        const text = String(item.summary_text || '');
        const info = categoryInfo(category);
        const colorVar = `var(--${info.color})`;
        const checkHtml =
          selectable && summaryId
            ? `<label class="entity-summary-report-row-check">` +
              `<input type="checkbox" data-summary-id="${escapeHtml(summaryId)}"` +
              ` aria-label="${escapeHtml(attFormat(attText('selectSummaryFor', 'Select summary for {name}'), { name: entityName }))}">` +
              `</label>`
            : '';
        return (
          `<div class="entity-summary-report-row` +
          `${selectable && summaryId ? ' is-selectable' : ''}"` +
          ` data-relation-type="${escapeHtml(relation)}"` +
          ` data-category="${escapeHtml(category)}"` +
          (entityId ? ` data-entity-id="${escapeHtml(entityId)}"` : '') +
          ` data-entity-name="${escapeHtml(entityName)}"` +
          (summaryId ? ` data-summary-id="${escapeHtml(summaryId)}"` : '') +
          `>` +
          checkHtml +
          `<div class="entity-summary-report-row-main">` +
          `<div class="entity-summary-report-meta">` +
          `<span class="leg-dot" style="background:${colorVar}" aria-hidden="true"></span>` +
          `<span class="entity-summary-report-entity is-cat-${escapeHtml(info.color)}">` +
          `${escapeHtml(entityName)}</span>` +
          (speaker ? `<span>· ${escapeHtml(speaker)}</span>` : '') +
          (relation
            ? `<span class="entity-summary-report-relation">${escapeHtml(relationLabel(relation))}</span>`
            : '') +
          `</div>` +
          `<div class="entity-summary-report-text">${escapeHtml(text)}</div>` +
          `</div>` +
          `</div>`
        );
      })
      .join('');
    bodyEl.innerHTML =
      (html || '') +
      `<div class="normalize-report-empty" data-entity-summary-report-empty hidden>${attText('noSummariesForFilter', 'No summaries for this filter.')}</div>`;
    if (!html) {
      bodyEl.innerHTML =
        `<div class="normalize-report-empty">${attText('noSummariesInReport', 'No summaries in this report.')}</div>`;
      emptyMessageEl = null;
      updateDeleteButton();
      return;
    }
    emptyMessageEl = bodyEl.querySelector('[data-entity-summary-report-empty]');
    applyFilters();
  }

  function applyReport(report, { resetFilters = false } = {}) {
    currentReport = report && typeof report === 'object' ? report : null;
    deleteUrl = String(currentReport?.delete_url || '').trim();
    const items = Array.isArray(currentReport?.items) ? currentReport.items : [];
    reportItems = items;
    updateSummaryText(currentReport || {});
    if (resetFilters) {
      setActiveRelationTab('all');
      setActiveCategoryTab('all');
      activeEntityFilter = 'all';
      activeEntityIdFilter = 'all';
    }
    renderCategoryTabs(items);
    renderRows(items);
    updateRelationCounts();
    updateDeleteButton();
  }

  function closeModal() {
    modal.hidden = true;
    document.body.style.overflow = '';
    if (lastFocus && typeof lastFocus.focus === 'function') {
      lastFocus.focus();
    }
  }

  function openModal(report, opts = {}) {
    if (!report || typeof report !== 'object') return;
    lastFocus = document.activeElement;
    applyReport(report, { resetFilters: true });
    const entityId = String(opts.entityId || '').trim();
    const entityName = String(opts.entityName || '').trim();
    const category = String(opts.category || '').trim();
    const relation = String(opts.relation || '').trim();
    activeEntityIdFilter = entityId || 'all';
    activeEntityFilter = entityName || 'all';
    if (category) setActiveCategoryTab(category);
    if (relation) setActiveRelationTab(relation);
    applyFilters();
    modal.hidden = false;
    document.body.style.overflow = 'hidden';
    const closeBtn = modal.querySelector('.normalize-report-close');
    if (closeBtn && typeof closeBtn.focus === 'function') closeBtn.focus();
  }

  async function deleteSelected() {
    if (!canSelectRows() || deleting) return;
    const ids = selectedSummaryIds();
    if (!ids.length) return;
    const label = ids.length === 1
      ? attText('summaryOne', '1 summary')
      : attFormat(attText('summaryOther', '{n} summaries'), { n: ids.length });
    if (!window.confirm(attFormat(attText('deleteConfirm', 'Delete {label}? This cannot be undone.'), { label }))) return;

    deleting = true;
    updateDeleteButton();
    try {
      const response = await fetch(deleteUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCsrfToken(),
          Accept: 'application/json',
        },
        body: JSON.stringify({ summary_ids: ids }),
        credentials: 'same-origin',
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok || !payload || !payload.ok || !payload.report) {
        const message =
          (payload && payload.error) ||
          attFormat(attText('deleteFailedStatus', 'Delete failed ({status}).'), { status: response.status });
        window.alert(message);
        return;
      }
      syncReportSeed(payload.report);
      applyReport(payload.report, { resetFilters: false });
    } catch (err) {
      window.alert(attText('deleteFailedRetry', 'Delete failed. Please try again.'));
    } finally {
      deleting = false;
      updateDeleteButton();
    }
  }

  if (tabsEl) {
    tabsEl.addEventListener('click', (event) => {
      const tab = event.target.closest('[data-relation-filter]');
      if (!tab || !tabsEl.contains(tab)) return;
      event.preventDefault();
      const next = tab.getAttribute('data-relation-filter') || 'all';
      // Second click on the active chip clears the filter back to All.
      setActiveRelationTab(
        next !== 'all' && next === activeRelationFilter ? 'all' : next,
      );
      applyFilters();
    });
  }

  if (categoryTabsEl) {
    categoryTabsEl.addEventListener('click', (event) => {
      const tab = event.target.closest('[data-category-filter]');
      if (!tab || !categoryTabsEl.contains(tab)) return;
      event.preventDefault();
      const next = tab.getAttribute('data-category-filter') || 'all';
      setActiveCategoryTab(
        next !== 'all' && next === activeCategoryFilter ? 'all' : next,
      );
      applyFilters();
    });
  }

  if (bodyEl) {
    bodyEl.addEventListener('change', (event) => {
      const input = event.target.closest('input[data-summary-id]');
      if (!input || !bodyEl.contains(input)) return;
      updateDeleteButton();
    });
  }

  if (deleteBtn) {
    deleteBtn.addEventListener('click', (event) => {
      event.preventDefault();
      deleteSelected();
    });
  }

  modal.querySelectorAll('[data-entity-summary-report-close]').forEach((node) => {
    node.addEventListener('click', (event) => {
      event.preventDefault();
      closeModal();
    });
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !modal.hidden) {
      closeModal();
    }
  });

  document.querySelectorAll('[data-open-entity-summary-report]').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      const seed = document.getElementById('entity-summary-report');
      if (!seed) return;
      try {
        openModal(JSON.parse(seed.textContent || '{}'));
      } catch (err) {
        // ignore malformed report payload
      }
    });
  });

  function openPanelEntitySummaries(block) {
    if (!block) return;
    const seed = document.getElementById('entity-summary-report');
    if (!seed) return;
    try {
      openModal(JSON.parse(seed.textContent || '{}'), {
        entityId: block.getAttribute('data-entity-id') || '',
        entityName: block.getAttribute('data-entity-name') || '',
        category: block.getAttribute('data-category') || '',
      });
    } catch (err) {
      // ignore malformed report payload
    }
  }

  document.addEventListener('click', (event) => {
    const summary = event.target.closest(
      '[data-open-entity-summary-for] .ent-summary',
    );
    if (!summary) return;
    const block = summary.closest('[data-open-entity-summary-for]');
    if (!block) return;
    event.preventDefault();
    openPanelEntitySummaries(block);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const summary = event.target.closest?.(
      '[data-open-entity-summary-for] .ent-summary',
    );
    if (!summary || event.target !== summary) return;
    const block = summary.closest('[data-open-entity-summary-for]');
    if (!block) return;
    event.preventDefault();
    openPanelEntitySummaries(block);
  });

  window.__entitySummaryReportModal = { openModal, closeModal };
  return window.__entitySummaryReportModal;
}

function openReportDetailModal(detail) {
  if (!detail || typeof detail !== 'object') return;
  if (detail.kind === 'entity_summary') {
    const summaryModal =
      window.__entitySummaryReportModal || initEntitySummaryReportModal();
    if (summaryModal) summaryModal.openModal(detail);
    return;
  }
  const normalizeModal = window.__normalizeReportModal || initNormalizeReportModal();
  if (normalizeModal) normalizeModal.openModal(detail);
}

function initDisclosureMenus() {
  const menus = [...document.querySelectorAll('[data-menu]')];
  if (!menus.length) {
    return;
  }

  function setOpen(menu, open) {
    const toggle = menu.querySelector('[data-menu-toggle]');
    const panel = menu.querySelector('[data-menu-panel]');
    if (!toggle || !panel) {
      return;
    }
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    menu.classList.toggle('is-open', open);
  }

  function closeAll(except) {
    menus.forEach((menu) => {
      if (menu !== except) {
        setOpen(menu, false);
      }
    });
  }

  menus.forEach((menu) => {
    const toggle = menu.querySelector('[data-menu-toggle]');
    const panel = menu.querySelector('[data-menu-panel]');
    if (!toggle || !panel) {
      return;
    }
    toggle.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const willOpen = panel.hidden;
      closeAll();
      setOpen(menu, willOpen);
    });
  });

  document.addEventListener('click', (event) => {
    if (event.target.closest('[data-menu]')) {
      return;
    }
    closeAll();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      closeAll();
    }
  });
}

function initNotificationsInbox() {
  const wrap = document.querySelector('[data-notif-wrap]');
  if (!wrap) {
    return;
  }

  const toggle = wrap.querySelector('[data-notif-toggle]');
  const panel = wrap.querySelector('[data-notif-panel]');
  const listEl = wrap.querySelector('[data-notif-list]');
  const emptyEl = wrap.querySelector('[data-notif-empty]');
  const badge = wrap.querySelector('[data-notif-badge]');
  const clearBtn = wrap.querySelector('[data-notif-clear]');
  const live = document.querySelector('[data-notif-live]');
  initNormalizeReportModal();
  initEntitySummaryReportModal();
  if (!toggle || !panel || !listEl || !emptyEl || !badge || !clearBtn) {
    return;
  }

  function loadInbox() {
    try {
      const raw = sessionStorage.getItem(NOTIF_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (err) {
      return [];
    }
  }

  function saveInbox(items) {
    try {
      sessionStorage.setItem(NOTIF_STORAGE_KEY, JSON.stringify(items.slice(0, NOTIF_MAX_ITEMS)));
    } catch (err) {
      // Ignore quota / private-mode failures.
    }
  }

  function unreadCount(items) {
    return items.filter((item) => !item.read).length;
  }

  function relativeTime(ts) {
    const delta = Math.max(0, Date.now() - Number(ts || 0));
    const sec = Math.floor(delta / 1000);
    if (sec < 45) return attText('justNow', 'just now');
    const min = Math.floor(sec / 60);
    if (min < 60) return attFormat(attText('minutesAgo', '{n}m ago'), { n: min });
    const hr = Math.floor(min / 60);
    if (hr < 24) return attFormat(attText('hoursAgo', '{n}h ago'), { n: hr });
    const day = Math.floor(hr / 24);
    return attFormat(attText('daysAgo', '{n}d ago'), { n: day });
  }

  function normalizeLevel(level) {
    const value = String(level || 'info').toLowerCase();
    if (value === 'success' || value === 'error' || value === 'warning' || value === 'info') {
      return value;
    }
    if (value === 'debug') return 'info';
    return 'info';
  }

  function ingestSeed() {
    const seedEl = document.getElementById('django-flash-messages');
    if (!seedEl) {
      return { items: loadInbox(), added: [] };
    }
    let seeded = [];
    try {
      seeded = JSON.parse(seedEl.textContent || '[]');
    } catch (err) {
      seeded = [];
    }
    if (!Array.isArray(seeded) || !seeded.length) {
      seedEl.remove();
      return { items: loadInbox(), added: [] };
    }

    const items = loadInbox();
    const added = [];
    const now = Date.now();
    seeded.forEach((entry, index) => {
      const text = String(entry && entry.text != null ? entry.text : '').trim();
      if (!text) return;
      const item = {
        id: `flash-${now}-${index}`,
        text,
        level: normalizeLevel(entry.level || entry.tags),
        ts: now,
        read: false,
      };
      if (entry && entry.detail && typeof entry.detail === 'object') {
        item.detail = entry.detail;
      }
      items.unshift(item);
      added.push(item);
    });
    saveInbox(items);
    seedEl.remove();
    return { items, added };
  }

  function renderBadge(items) {
    const count = unreadCount(items);
    if (count <= 0) {
      badge.hidden = true;
      badge.textContent = '0';
      return;
    }
    badge.hidden = false;
    badge.textContent = count > 99 ? '99+' : String(count);
  }

  function renderPanel(items) {
    listEl.querySelectorAll('.notif-item').forEach((node) => node.remove());
    const hasItems = items.length > 0;
    emptyEl.hidden = hasItems;
    clearBtn.hidden = !hasItems;
    items.forEach((item) => {
      const row = document.createElement('div');
      row.className = `notif-item level-${normalizeLevel(item.level)}${item.read ? '' : ' is-unread'}`;
      row.innerHTML =
        '<span class="notif-dot" aria-hidden="true"></span>' +
        '<div class="notif-item-body">' +
        `<div class="notif-item-text"></div>` +
        `<div class="notif-item-meta"></div>` +
        '</div>';
      row.querySelector('.notif-item-text').textContent = item.text;
      const level = normalizeLevel(item.level);
      const levelKey = {
        success: 'levelSuccess',
        error: 'levelError',
        warning: 'levelWarning',
        info: 'levelInfo',
      }[level] || 'levelInfo';
      row.querySelector('.notif-item-meta').textContent =
        `${attText(levelKey, level)} · ${relativeTime(item.ts)}`;
      if (item.detail) {
        const actions = document.createElement('div');
        actions.className = 'notif-item-actions';
        const detailBtn = document.createElement('button');
        detailBtn.type = 'button';
        detailBtn.className = 'notif-detail-btn';
        detailBtn.textContent = attText('details', 'Details');
        detailBtn.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          openReportDetailModal(item.detail);
        });
        actions.appendChild(detailBtn);
        row.querySelector('.notif-item-body').appendChild(actions);
      }
      listEl.appendChild(row);
    });
  }

  function markAllRead(items) {
    let changed = false;
    items.forEach((item) => {
      if (!item.read) {
        item.read = true;
        changed = true;
      }
    });
    if (changed) saveInbox(items);
    return items;
  }

  function setOpen(open) {
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) {
      state.items = markAllRead(state.items);
      renderBadge(state.items);
      renderPanel(state.items);
    }
  }

  const ingested = ingestSeed();
  const state = { items: ingested.items };

  renderBadge(state.items);
  renderPanel(state.items);

  if (ingested.added.length && live) {
    live.textContent = ingested.added.map((item) => item.text).join(' ');
  }

  toggle.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    setOpen(panel.hidden);
  });

  clearBtn.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    state.items = [];
    saveInbox(state.items);
    renderBadge(state.items);
    renderPanel(state.items);
  });

  document.addEventListener('click', (event) => {
    if (panel.hidden) return;
    if (event.target.closest('[data-notif-wrap]')) return;
    setOpen(false);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !panel.hidden) {
      setOpen(false);
    }
  });
}

function initContradictionFiltersClear() {
  const form = document.getElementById('cx-filters');
  const clearBtn = form?.querySelector('[data-cx-clear-filters]');
  if (!form || !clearBtn) return;

  const fieldValue = (name) => {
    const field = form.elements.namedItem(name);
    if (!field) return '';
    if (typeof field.value === 'string') return field.value.trim();
    return '';
  };

  const syncClear = () => {
    const impliedProject = form.getAttribute('data-implied-project') || '';
    const hasChecks = form.querySelectorAll('input[type=checkbox]:checked').length > 0;
    const active = Boolean(
      fieldValue('entity')
      || fieldValue('member')
      || fieldValue('meeting')
      || fieldValue('date_from')
      || fieldValue('date_to')
      || fieldValue('relation')
      || (fieldValue('stale') && fieldValue('stale') !== 'active')
      || (fieldValue('metric') && fieldValue('metric') !== 'retrieval_score')
      || fieldValue('score_min')
      || fieldValue('score_max')
      || (fieldValue('sort') && fieldValue('sort') !== 'score')
      || hasChecks
      || fieldValue('project') !== impliedProject
    );
    clearBtn.hidden = !active;
  };

  form.addEventListener('input', syncClear);
  form.addEventListener('change', syncClear);
  document.body.addEventListener('htmx:afterSwap', (event) => {
    if (event.target?.id === 'cx-dynamic') syncClear();
  });
  syncClear();
}

function initContradictionDetailFocus() {
  const focusDetail = (root) => {
    const title = (root || document).querySelector?.('[data-cx-detail-title]')
      || document.querySelector('#cx-detail [data-cx-detail-title]');
    if (title && typeof title.focus === 'function') {
      title.focus();
    }
  };
  document.body.addEventListener('htmx:afterSwap', (event) => {
    if (event.target?.id === 'cx-detail') focusDetail(event.target);
  });
}

function initContradictionDetailClose() {
  document.body.addEventListener('click', (event) => {
    const close = event.target.closest('[data-cx-detail-close]');
    if (!close) return;
    const panel = document.getElementById('cx-detail');
    if (!panel) return;
    event.preventDefault();
    panel.innerHTML = close.dataset.emptyHtml || panel.querySelector('.cx-detail-empty')?.outerHTML || '';
    if (!panel.innerHTML) {
      panel.innerHTML = '<p class="pa-empty cx-detail-empty"></p>';
    }
    const url = new URL(close.href, window.location.origin);
    window.history.replaceState({}, '', url);
  });
}

function initContradictionHeatmapKeys() {
  document.body.addEventListener('keydown', (event) => {
    if (!['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    const current = event.target.closest('[data-cx-cell]');
    if (!current) return;
    const table = current.closest('table');
    if (!table) return;
    const cells = [...table.querySelectorAll('[data-cx-cell]')];
    const index = cells.indexOf(current);
    if (index < 0) return;
    const row = current.closest('tr');
    const rowCells = [...row.querySelectorAll('[data-cx-cell]')];
    const col = rowCells.indexOf(current);
    const rows = [...table.querySelectorAll('tbody tr')];
    const rowIndex = rows.indexOf(row);
    let next = null;
    if (event.key === 'ArrowRight') next = cells[index + 1];
    if (event.key === 'ArrowLeft') next = cells[index - 1];
    if (event.key === 'ArrowDown' && rows[rowIndex + 1]) {
      next = rows[rowIndex + 1].querySelectorAll('[data-cx-cell]')[col] || cells[index + 1];
    }
    if (event.key === 'ArrowUp' && rows[rowIndex - 1]) {
      next = rows[rowIndex - 1].querySelectorAll('[data-cx-cell]')[col] || cells[index - 1];
    }
    if (!next) return;
    event.preventDefault();
    next.focus();
  });
}

window.addEventListener('DOMContentLoaded', initEntityPanel);
window.addEventListener('DOMContentLoaded', initSpeakerQuotesPanel);
window.addEventListener('DOMContentLoaded', initAmbiguousPagers);
window.addEventListener('DOMContentLoaded', initSpeakerSamplePlayers);
window.addEventListener('DOMContentLoaded', initHistoryDrawer);
window.addEventListener('DOMContentLoaded', initFilterSelectClears);
window.addEventListener('DOMContentLoaded', initSearchInputClears);
window.addEventListener('DOMContentLoaded', initAnalyticsFiltersClear);
window.addEventListener('DOMContentLoaded', initContradictionFiltersClear);
window.addEventListener('DOMContentLoaded', initContradictionDetailFocus);
window.addEventListener('DOMContentLoaded', initContradictionDetailClose);
window.addEventListener('DOMContentLoaded', initContradictionHeatmapKeys);
window.addEventListener('DOMContentLoaded', initMaxConfidenceStep);
window.addEventListener('DOMContentLoaded', initNerRunsPanel);
window.addEventListener('DOMContentLoaded', initMeetingContextPanel);
window.addEventListener('DOMContentLoaded', initCtrlMsgDismiss);
window.addEventListener('DOMContentLoaded', initNormalizeReportModal);
window.addEventListener('DOMContentLoaded', initEntitySummaryReportModal);
window.addEventListener('DOMContentLoaded', initDisclosureMenus);
window.addEventListener('DOMContentLoaded', initNotificationsInbox);
window.addEventListener('DOMContentLoaded', initCreateProjectModal);
window.addEventListener('DOMContentLoaded', initBulkCategoryModal);
window.addEventListener('DOMContentLoaded', initDateRangeFilters);
window.addEventListener('DOMContentLoaded', initProjectAnalyticsGroups);

function initDateRangeFilters() {
  const state = new WeakMap();

  function catalog() {
    return attI18nCatalog();
  }

  function monthNames() {
    const months = catalog().months;
    if (Array.isArray(months) && months.length === 12) {
      return months;
    }
    return [
      'January', 'February', 'March', 'April', 'May', 'June',
      'July', 'August', 'September', 'October', 'November', 'December',
    ];
  }

  function escapeAttr(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/"/g, '&quot;')
      .replace(/</g, '&lt;');
  }

  function formatMeetingCount(n) {
    const bundle = catalog().meetingCount || {};
    const lang = String(catalog().language || 'en').split('-')[0];
    let template;
    if (lang === 'ru') {
      const mod10 = n % 10;
      const mod100 = n % 100;
      if (mod10 === 1 && mod100 !== 11) template = bundle.one;
      else if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) template = bundle.few || bundle.other;
      else template = bundle.many || bundle.other;
    } else {
      template = n === 1 ? bundle.one : bundle.other;
    }
    template = template || (n === 1 ? '{n} meeting' : '{n} meetings');
    return String(template).replace('{n}', n);
  }

  function parseMonth(value) {
    const parts = String(value || '').split('-');
    const year = parseInt(parts[0], 10);
    const month = parseInt(parts[1], 10);
    if (!year || !month) {
      const now = new Date();
      return { year: now.getFullYear(), month: now.getMonth() + 1 };
    }
    return { year, month };
  }

  function shiftMonth(year, month, delta) {
    const d = new Date(year, month - 1 + delta, 1);
    return { year: d.getFullYear(), month: d.getMonth() + 1 };
  }

  function orderedRange(a, b) {
    if (!a) return { from: '', to: '' };
    if (!b) return { from: a, to: a };
    return a <= b ? { from: a, to: b } : { from: b, to: a };
  }

  function formatRangeLabel(fromIso, toIso, anyLabel) {
    if (!fromIso && !toIso) {
      return anyLabel;
    }
    const start = fromIso || toIso;
    const end = toIso || fromIso;
    const lang = document.documentElement.lang || undefined;
    const startDate = parseIsoDate(start);
    const endDate = parseIsoDate(end);
    if (!startDate || !endDate) {
      return anyLabel;
    }
    if (start === end) {
      return startDate.toLocaleDateString(lang, { month: 'short', day: 'numeric', year: 'numeric' });
    }
    return `${startDate.toLocaleDateString(lang, { month: 'short', day: 'numeric' })} – ${endDate.toLocaleDateString(lang, { month: 'short', day: 'numeric', year: 'numeric' })}`;
  }

  function parseIsoDate(iso) {
    const parts = String(iso || '').split('-').map(Number);
    if (parts.length !== 3 || !parts[0] || !parts[1] || !parts[2]) {
      return null;
    }
    return new Date(parts[0], parts[1] - 1, parts[2]);
  }

  function dayCountsFor(root) {
    const id = root.getAttribute('data-day-counts-id');
    const el = id ? document.getElementById(id) : null;
    if (!el) {
      return {};
    }
    try {
      return JSON.parse(el.textContent) || {};
    } catch (err) {
      return {};
    }
  }

  function getState(root) {
    let current = state.get(root);
    if (!current) {
      current = { pendingStart: null, hoverEnd: null };
      state.set(root, current);
    }
    return current;
  }

  function closeFilter(root) {
    if (!root) {
      return;
    }
    const menu = root.querySelector('[data-date-filter-menu]');
    const toggle = root.querySelector('[data-date-filter-toggle]');
    if (menu) menu.hidden = true;
    if (toggle) toggle.setAttribute('aria-expanded', 'false');
    const current = getState(root);
    current.pendingStart = null;
    current.hoverEnd = null;
  }

  function closeAll(except) {
    document.querySelectorAll('[data-date-filter][data-date-filter-apply="form"]').forEach((root) => {
      if (root !== except) closeFilter(root);
    });
  }

  function updateHint(root) {
    const hint = root.querySelector('[data-cal-hint]');
    if (!hint) {
      return;
    }
    hint.textContent = getState(root).pendingStart
      ? attText('selectEndDate', 'Select end date')
      : attText('selectStartThenEnd', 'Select start, then end');
  }

  function renderCalendar(root) {
    const label = root.querySelector('[data-cal-label]');
    const grid = root.querySelector('[data-cal-grid]');
    if (!label || !grid) {
      return;
    }
    const current = parseMonth(root.getAttribute('data-view-month'));
    const appliedFrom = root.getAttribute('data-date-from') || '';
    const appliedTo = root.getAttribute('data-date-to') || '';
    const pending = getState(root);
    const preview = pending.pendingStart
      ? orderedRange(pending.pendingStart, pending.hoverEnd || pending.pendingStart)
      : orderedRange(appliedFrom, appliedTo || appliedFrom);
    const names = monthNames();
    label.textContent = `${names[current.month - 1]} ${current.year}`;
    updateHint(root);

    const first = new Date(current.year, current.month - 1, 1);
    const startOffset = (first.getDay() + 6) % 7;
    const daysInMonth = new Date(current.year, current.month, 0).getDate();
    const today = new Date();
    const todayIso = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, '0')}-${String(today.getDate()).padStart(2, '0')}`;
    const counts = dayCountsFor(root);
    const totalCells = Math.ceil((startOffset + daysInMonth) / 7) * 7;
    let html = '';
    for (let i = 0; i < totalCells; i += 1) {
      const dayNum = i - startOffset + 1;
      if (dayNum < 1 || dayNum > daysInMonth) {
        html += '<span class="date-cal-day empty"></span>';
        continue;
      }
      const iso = `${current.year}-${String(current.month).padStart(2, '0')}-${String(dayNum).padStart(2, '0')}`;
      const count = counts[iso] || 0;
      const classes = ['date-cal-day'];
      if (count > 0) classes.push('has-meetings');
      else classes.push('empty-day');
      if (preview.from && preview.to && iso >= preview.from && iso <= preview.to) {
        classes.push('in-range');
        if (iso === preview.from) classes.push('range-start');
        if (iso === preview.to) classes.push('range-end');
        if (preview.from === preview.to) classes.push('selected');
      }
      if (iso === todayIso) classes.push('today');
      const title = count > 0 ? formatMeetingCount(count) : attText('noMeetings', 'No meetings');
      html += `<button type="button" class="${classes.join(' ')}" data-cal-day="${iso}" title="${escapeAttr(title)}">`
        + `${count > 0 ? `<sup class="date-cal-count">${count}</sup>` : ''}`
        + `<span class="date-cal-num">${dayNum}</span></button>`;
    }
    grid.innerHTML = html;
  }

  function setHiddenDate(form, name, value) {
    let input = form.querySelector(`input[type="hidden"][name="${name}"]`);
    if (!value) {
      if (input) input.remove();
      return;
    }
    if (!input) {
      input = document.createElement('input');
      input.type = 'hidden';
      input.name = name;
      form.prepend(input);
    }
    input.value = value;
  }

  function syncChrome(root, fromIso, toIso) {
    const active = Boolean(fromIso || toIso);
    root.classList.toggle('on', active);
    root.setAttribute('data-date-from', fromIso || '');
    root.setAttribute('data-date-to', toIso || '');
    const toggle = root.querySelector('[data-date-filter-toggle]');
    if (toggle) toggle.classList.toggle('on', active);
    const label = root.querySelector('[data-date-filter-label]');
    if (label) {
      label.textContent = formatRangeLabel(
        fromIso,
        toIso,
        root.getAttribute('data-any-label') || 'Any date',
      );
    }
    root.querySelectorAll('[data-date-filter-clear]').forEach((el) => {
      el.hidden = !active;
    });
  }

  function applyRange(root, fromIso, toIso) {
    const form = root.closest('form');
    if (!form) {
      return;
    }
    setHiddenDate(form, 'date_from', fromIso);
    setHiddenDate(form, 'date_to', toIso);
    syncChrome(root, fromIso, toIso);
    closeFilter(root);
    if (typeof form.requestSubmit === 'function') {
      form.requestSubmit();
    } else {
      form.submit();
    }
  }

  document.querySelectorAll('[data-date-filter][data-date-filter-apply="form"]').forEach((root) => {
    root.setAttribute('data-view-month', root.getAttribute('data-initial-month') || '');
    renderCalendar(root);
  });

  document.addEventListener('click', (event) => {
    const clearBtn = event.target.closest('[data-date-filter-clear]');
    if (clearBtn) {
      const root = clearBtn.closest('[data-date-filter][data-date-filter-apply="form"]');
      if (root) {
        event.preventDefault();
        event.stopPropagation();
        applyRange(root, '', '');
        return;
      }
    }

    const toggle = event.target.closest('[data-date-filter-toggle]');
    if (toggle) {
      const root = toggle.closest('[data-date-filter][data-date-filter-apply="form"]');
      if (!root) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const menu = root.querySelector('[data-date-filter-menu]');
      if (!menu) {
        return;
      }
      const willOpen = menu.hidden;
      closeAll();
      if (willOpen) {
        const current = getState(root);
        current.pendingStart = null;
        current.hoverEnd = null;
        menu.hidden = false;
        toggle.setAttribute('aria-expanded', 'true');
        renderCalendar(root);
      }
      return;
    }

    const navPrev = event.target.closest('[data-cal-prev]');
    if (navPrev) {
      const root = navPrev.closest('[data-date-filter][data-date-filter-apply="form"]');
      if (!root) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const prev = parseMonth(root.getAttribute('data-view-month'));
      const shifted = shiftMonth(prev.year, prev.month, -1);
      root.setAttribute('data-view-month', `${shifted.year}-${String(shifted.month).padStart(2, '0')}`);
      renderCalendar(root);
      return;
    }

    const navNext = event.target.closest('[data-cal-next]');
    if (navNext) {
      const root = navNext.closest('[data-date-filter][data-date-filter-apply="form"]');
      if (!root) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const next = parseMonth(root.getAttribute('data-view-month'));
      const shifted = shiftMonth(next.year, next.month, 1);
      root.setAttribute('data-view-month', `${shifted.year}-${String(shifted.month).padStart(2, '0')}`);
      renderCalendar(root);
      return;
    }

    const dayBtn = event.target.closest('[data-cal-day]');
    if (dayBtn) {
      const root = dayBtn.closest('[data-date-filter][data-date-filter-apply="form"]');
      if (!root) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const iso = dayBtn.getAttribute('data-cal-day');
      if (!iso) {
        return;
      }
      const current = getState(root);
      if (!current.pendingStart) {
        current.pendingStart = iso;
        current.hoverEnd = iso;
        renderCalendar(root);
        return;
      }
      const range = orderedRange(current.pendingStart, iso);
      applyRange(root, range.from, range.to);
      return;
    }

    if (!event.target.closest('[data-date-filter]')) {
      closeAll();
    }
  });

  document.addEventListener('mouseover', (event) => {
    const dayBtn = event.target.closest('[data-cal-day]');
    if (!dayBtn) {
      return;
    }
    const root = dayBtn.closest('[data-date-filter][data-date-filter-apply="form"]');
    if (!root) {
      return;
    }
    const current = getState(root);
    if (!current.pendingStart) {
      return;
    }
    const iso = dayBtn.getAttribute('data-cal-day');
    if (!iso || iso === current.hoverEnd) {
      return;
    }
    current.hoverEnd = iso;
    renderCalendar(root);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      closeAll();
    }
  });
}

function initProjectAnalyticsGroups() {
  function scopeOf(el) {
    return el?.closest('#pa-dynamic') || document;
  }

  function groupsIn(root) {
    return [...(root?.querySelectorAll('#pa-results details.pa-group') || [])];
  }

  function syncToggle(btn, groups) {
    if (!btn) {
      return;
    }
    const expand = groups.length > 0 && groups.every(group => !group.open);
    const label = expand
      ? (btn.getAttribute('data-label-expand') || 'Expand all')
      : (btn.getAttribute('data-label-collapse') || 'Collapse all');
    btn.textContent = label;
    btn.setAttribute('aria-pressed', expand ? 'false' : 'true');
  }

  document.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-pa-groups-toggle]');
    if (!btn) {
      return;
    }
    const groups = groupsIn(scopeOf(btn));
    if (!groups.length) {
      return;
    }
    const expand = groups.every(group => !group.open);
    groups.forEach(group => {
      group.open = expand;
    });
    syncToggle(btn, groups);
  });

  document.addEventListener('toggle', (event) => {
    const group = event.target;
    if (!(group instanceof HTMLDetailsElement) || !group.classList.contains('pa-group')) {
      return;
    }
    const root = scopeOf(group);
    syncToggle(root.querySelector('[data-pa-groups-toggle]'), groupsIn(root));
  }, true);
}

function initCtrlMsgDismiss() {
  document.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-dismiss-ctrl-msg]');
    if (!btn) {
      return;
    }
    const msg = btn.closest(
      '[data-ner-ctrl-msg], [data-asr-ctrl-msg], [data-meeting-context-ctrl-msg]'
    );
    if (!msg) {
      return;
    }
    event.preventDefault();
    const wrap = msg.parentElement;
    const end = wrap?.closest('.ner-ctrl-end');
    msg.remove();
    if (wrap && wrap.classList.contains('ner-ctrl-msgs') && !wrap.children.length) {
      wrap.remove();
    }
    if (end && !end.children.length) {
      end.remove();
    }
  });
}

function clearHeaderStatPanel(targetId, triggerSelector) {
  const target = document.getElementById(targetId);
  if (target) {
    target.innerHTML = '';
  }
  document.querySelectorAll(triggerSelector).forEach((el) => {
    el.classList.remove('is-active');
  });
}

function initNerRunsPanel() {
  const runsTarget = document.getElementById('ner-runs-panel');
  const quotesTarget = document.getElementById('entity-quotes-panel');
  const meetBody = document.querySelector('.meet-body');
  if (!runsTarget) {
    return;
  }

  function getTrigger() {
    return document.querySelector('[data-ner-runs-trigger]');
  }

  function getPanel() {
    return runsTarget.querySelector('[data-ner-runs-panel]');
  }

  function clearRuns() {
    runsTarget.innerHTML = '';
    const trigger = getTrigger();
    if (trigger) {
      trigger.classList.remove('is-active');
    }
  }

  function clearQuotes() {
    if (!quotesTarget) {
      return;
    }
    quotesTarget.innerHTML = '';
    quotesTarget.style.left = '';
    quotesTarget.style.top = '';
    delete quotesTarget.dataset.dragged;
    quotesTarget.classList.remove('is-dragging');
    meetBody?.querySelectorAll('.entity-item.is-active, .speaker-quotes-trigger.is-active').forEach((el) => {
      el.classList.remove('is-active');
    });
  }

  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-ner-runs-trigger]');
    if (!trigger || !trigger.classList.contains('is-active') || !getPanel()) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    clearRuns();
  }, true);

  document.addEventListener('htmx:beforeRequest', (event) => {
    const elt = event.target;
    if (!elt || !elt.hasAttribute || !elt.hasAttribute('data-ner-runs-trigger')) {
      return;
    }
    if (elt.classList.contains('is-active') && getPanel()) {
      event.preventDefault();
      clearRuns();
    }
  });

  document.addEventListener('htmx:afterSwap', (event) => {
    if (event.detail?.target !== runsTarget && event.target !== runsTarget) {
      return;
    }
    if (!getPanel()) {
      return;
    }
    clearQuotes();
    clearHeaderStatPanel('meeting-context-panel', '[data-meeting-context-trigger]');
    const trigger = getTrigger();
    if (trigger) {
      trigger.classList.add('is-active');
    }
  });

  runsTarget.addEventListener('click', (event) => {
    if (event.target.closest('[data-close-ner-runs]')) {
      event.preventDefault();
      clearRuns();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && getPanel()) {
      clearRuns();
    }
  });
}

function initMeetingContextPanel() {
  const panelTarget = document.getElementById('meeting-context-panel');
  if (!panelTarget) {
    return;
  }

  function getTrigger() {
    return document.querySelector('[data-meeting-context-trigger]');
  }

  function getPanel() {
    return panelTarget.querySelector('[data-meeting-context-panel]');
  }

  function clearPanel() {
    clearHeaderStatPanel('meeting-context-panel', '[data-meeting-context-trigger]');
  }

  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-meeting-context-trigger]');
    if (!trigger || !trigger.classList.contains('is-active') || !getPanel()) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    clearPanel();
  }, true);

  document.addEventListener('htmx:beforeRequest', (event) => {
    const elt = event.target;
    if (!elt || !elt.hasAttribute || !elt.hasAttribute('data-meeting-context-trigger')) {
      return;
    }
    if (elt.classList.contains('is-active') && getPanel()) {
      event.preventDefault();
      clearPanel();
    }
  });

  document.addEventListener('htmx:afterSwap', (event) => {
    if (event.detail?.target !== panelTarget && event.target !== panelTarget) {
      return;
    }
    if (!getPanel()) {
      return;
    }
    clearHeaderStatPanel('ner-runs-panel', '[data-ner-runs-trigger]');
    const trigger = getTrigger();
    if (trigger) {
      trigger.classList.add('is-active');
    }
  });

  panelTarget.addEventListener('click', (event) => {
    if (event.target.closest('[data-close-meeting-context]')) {
      event.preventDefault();
      clearPanel();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && getPanel()) {
      clearPanel();
    }
  });
}

function initAmbiguousPagers() {
  document.querySelectorAll('[data-ambiguous-pager]').forEach(root => {
    const items = Array.from(root.querySelectorAll('[data-ambiguous-item]'));
    const posLabel = root.querySelector('[data-ambiguous-pos]');
    const prevBtn = root.querySelector('[data-ambiguous-prev]');
    const nextBtn = root.querySelector('[data-ambiguous-next]');
    if (items.length < 2 || !posLabel || !prevBtn || !nextBtn) {
      return;
    }

    let index = 0;

    function render() {
      items.forEach((item, i) => {
        item.classList.toggle('is-hidden', i !== index);
      });
      posLabel.textContent = `${index + 1}/${items.length}`;
    }

    function step(delta) {
      index = (index + delta + items.length) % items.length;
      render();
    }

    prevBtn.addEventListener('click', event => {
      event.preventDefault();
      event.stopPropagation();
      step(-1);
    });
    nextBtn.addEventListener('click', event => {
      event.preventDefault();
      event.stopPropagation();
      step(1);
    });
  });
}

function initSpeakerSamplePlayers() {
  let activeBtn = null;
  let activeAudio = null;

  function setPlayingState(btn, playing) {
    if (!btn) {
      return;
    }
    btn.classList.toggle('is-playing', playing);
    btn.setAttribute('aria-pressed', playing ? 'true' : 'false');
    const playIcon = btn.querySelector('.speaker-sample-icon-play');
    const pauseIcon = btn.querySelector('.speaker-sample-icon-pause');
    if (playIcon) {
      playIcon.hidden = playing;
    }
    if (pauseIcon) {
      pauseIcon.hidden = !playing;
    }
  }

  function stopActive() {
    if (activeAudio) {
      activeAudio.pause();
      activeAudio = null;
    }
    if (activeBtn) {
      setPlayingState(activeBtn, false);
      activeBtn = null;
    }
  }

  document.addEventListener('click', event => {
    const btn = event.target.closest('[data-speaker-sample-play]');
    if (!btn) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();

    const src = btn.dataset.src;
    if (!src) {
      return;
    }

    if (activeBtn === btn && activeAudio) {
      if (activeAudio.paused) {
        activeAudio.play().catch(() => stopActive());
        setPlayingState(btn, true);
      } else {
        activeAudio.pause();
        setPlayingState(btn, false);
      }
      return;
    }

    stopActive();
    const audio = new Audio(src);
    activeBtn = btn;
    activeAudio = audio;
    setPlayingState(btn, true);
    audio.addEventListener('ended', () => {
      if (activeAudio === audio) {
        stopActive();
      }
    });
    audio.addEventListener('error', () => {
      if (activeAudio === audio) {
        stopActive();
      }
    });
    audio.play().catch(() => stopActive());
  });
}

function initSpeakerQuotesPanel() {
  const host = document.querySelector('[data-quotes-host].speakers-layout');
  const quotesTarget = host?.querySelector('#entity-quotes-panel');
  if (!host || !quotesTarget) {
    return;
  }

  function getTriggers() {
    return host.querySelectorAll('.speaker-quotes-trigger[data-meeting-speaker-id]');
  }

  function getQuotesPanel() {
    return quotesTarget.querySelector('[data-quotes-panel]');
  }

  function clearQuotes() {
    quotesTarget.innerHTML = '';
    quotesTarget.style.left = '';
    quotesTarget.style.top = '';
    delete quotesTarget.dataset.dragged;
    quotesTarget.classList.remove('is-dragging');
    getTriggers().forEach(item => item.classList.remove('is-active'));
  }

  function getScrollParent() {
    return host.closest('.main') || document.scrollingElement || document.documentElement;
  }

  function getVisibleBounds(pad = 8) {
    const hostRect = host.getBoundingClientRect();
    const scrollParent = getScrollParent();
    const viewRect = typeof scrollParent.getBoundingClientRect === 'function'
      ? scrollParent.getBoundingClientRect()
      : { top: 0, left: 0, bottom: window.innerHeight, right: window.innerWidth };
    return {
      left: Math.max(0, Math.max(hostRect.left, viewRect.left) - hostRect.left) + pad,
      top: Math.max(0, Math.max(hostRect.top, viewRect.top) - hostRect.top) + pad,
      right: Math.min(hostRect.width, Math.min(hostRect.right, viewRect.right) - hostRect.left) - pad,
      bottom: Math.min(hostRect.height, Math.min(hostRect.bottom, viewRect.bottom) - hostRect.top) - pad,
    };
  }

  function fitQuotesHeight() {
    const overlay = quotesTarget.querySelector('.entity-quotes-overlay');
    if (!overlay) {
      return;
    }
    const bounds = getVisibleBounds(8);
    const available = Math.max(160, bounds.bottom - bounds.top);
    overlay.style.maxHeight = `${available}px`;
  }

  function clampQuotesPosition(left, top) {
    const bounds = getVisibleBounds(8);
    const width = quotesTarget.offsetWidth || 420;
    const height = quotesTarget.offsetHeight || 72;
    const minLeft = bounds.left;
    const maxLeft = Math.max(minLeft, bounds.right - width);
    const minTop = bounds.top;
    const maxTop = Math.max(minTop, bounds.bottom - height);
    return {
      left: Math.min(Math.max(left, minLeft), maxLeft),
      top: Math.min(Math.max(top, minTop), maxTop),
    };
  }

  function setQuotesPosition(left, top) {
    const next = clampQuotesPosition(left, top);
    quotesTarget.style.left = `${next.left}px`;
    quotesTarget.style.top = `${next.top}px`;
    quotesTarget.dataset.dragged = 'true';
  }

  function placeQuotesInView() {
    if (!getQuotesPanel()) {
      return;
    }
    fitQuotesHeight();
    const hostRect = host.getBoundingClientRect();
    const bounds = getVisibleBounds(8);
    const trigger = host.querySelector('.speaker-quotes-trigger.is-active');
    const left = Math.max(bounds.left, 32);
    let top = bounds.top;

    if (trigger) {
      const triggerRect = trigger.getBoundingClientRect();
      const height = quotesTarget.offsetHeight || 72;
      const preferredTop = triggerRect.top - hostRect.top;
      const spaceBelow = bounds.bottom - preferredTop;
      if (height <= spaceBelow) {
        top = preferredTop;
      } else {
        top = Math.max(bounds.top, triggerRect.bottom - hostRect.top - height);
      }
    }

    setQuotesPosition(left, top);
  }

  function reclampQuotesPosition() {
    if (!getQuotesPanel()) {
      return;
    }
    fitQuotesHeight();
    if (quotesTarget.dataset.dragged !== 'true') {
      placeQuotesInView();
      return;
    }
    const left = parseFloat(quotesTarget.style.left || '0');
    const top = parseFloat(quotesTarget.style.top || '0');
    setQuotesPosition(left, top);
  }

  function getQuoteButtons(panel) {
    return Array.from((panel || getQuotesPanel())?.querySelectorAll('.eqp-quote[data-quote-index]') || []);
  }

  function syncCollapsedQuotePreview(panel, activeQuote, collapsed) {
    const preview = panel.querySelector('[data-quotes-current]');
    const entityEl = panel.querySelector('[data-quotes-current-entity]');
    const metaEl = panel.querySelector('[data-quotes-current-meta]');
    if (!preview || !entityEl || !metaEl) {
      return;
    }
    if (!collapsed || !activeQuote) {
      preview.hidden = true;
      entityEl.textContent = '';
      metaEl.textContent = '';
      return;
    }
    const hit = activeQuote.querySelector('.eqp-hit');
    const text = activeQuote.querySelector('.eqp-text');
    entityEl.textContent = (hit?.textContent || text?.textContent || '').trim();
    const speaker = (activeQuote.querySelector('.spk-name')?.textContent || '').trim();
    const timestamp = (activeQuote.querySelector('.spk-ts')?.textContent || '').trim();
    metaEl.textContent = [speaker, timestamp].filter(Boolean).join(' · ');
    preview.hidden = !entityEl.textContent;
  }

  function syncQuoteNav(panel, index) {
    if (!panel) {
      return;
    }
    const quotes = getQuoteButtons(panel);
    const count = quotes.length;
    const safeIndex = count ? Math.min(Math.max(index, 0), count - 1) : 0;
    panel.dataset.activeQuoteIndex = String(safeIndex);
    quotes.forEach((quote, i) => quote.classList.toggle('is-active', i === safeIndex));

    const nav = panel.querySelector('[data-quotes-nav]');
    const prevBtn = panel.querySelector('[data-quote-prev]');
    const nextBtn = panel.querySelector('[data-quote-next]');
    const pos = panel.querySelector('[data-quote-pos]');
    const collapsed = panel.classList.contains('is-collapsed');
    const showNav = collapsed && count > 1;

    if (nav) {
      nav.hidden = !showNav;
    }
    if (pos) {
      pos.textContent = count ? `${safeIndex + 1} / ${count}` : '0 / 0';
    }
    if (prevBtn) {
      prevBtn.disabled = !showNav || safeIndex <= 0;
    }
    if (nextBtn) {
      nextBtn.disabled = !showNav || safeIndex >= count - 1;
    }

    syncCollapsedQuotePreview(panel, quotes[safeIndex], collapsed);
  }

  function setQuotesCollapsed(panel, collapsed) {
    if (!panel) {
      return;
    }
    panel.classList.toggle('is-collapsed', collapsed);
    const toggle = panel.querySelector('[data-toggle-quotes-collapse]');
    if (toggle) {
      toggle.setAttribute('aria-label', collapsed ? attText('expandQuotes', 'Expand quotes') : attText('collapseQuotes', 'Collapse quotes'));
      toggle.title = collapsed ? attText('expand', 'Expand') : attText('collapse', 'Collapse');
    }
    syncQuoteNav(panel, Number(panel.dataset.activeQuoteIndex || 0));
    requestAnimationFrame(reclampQuotesPosition);
  }

  let drag = null;
  quotesTarget.addEventListener('pointerdown', event => {
    const handle = event.target.closest('.eqp-top');
    if (!handle || !quotesTarget.contains(handle)) {
      return;
    }
    if (event.target.closest('button, a, input, textarea, select, .eqp-nav')) {
      return;
    }
    if (event.button !== 0) {
      return;
    }
    const hostRect = host.getBoundingClientRect();
    const panelRect = quotesTarget.getBoundingClientRect();
    drag = {
      pointerId: event.pointerId,
      offsetX: event.clientX - panelRect.left,
      offsetY: event.clientY - panelRect.top,
      hostLeft: hostRect.left,
      hostTop: hostRect.top,
    };
    quotesTarget.classList.add('is-dragging');
    handle.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  quotesTarget.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.pointerId) {
      return;
    }
    setQuotesPosition(
      event.clientX - drag.hostLeft - drag.offsetX,
      event.clientY - drag.hostTop - drag.offsetY,
    );
  });
  function endDrag(event) {
    if (!drag || event.pointerId !== drag.pointerId) {
      return;
    }
    drag = null;
    quotesTarget.classList.remove('is-dragging');
    reclampQuotesPosition();
  }
  quotesTarget.addEventListener('pointerup', endDrag);
  quotesTarget.addEventListener('pointercancel', endDrag);
  window.addEventListener('resize', reclampQuotesPosition);
  getScrollParent().addEventListener('scroll', reclampQuotesPosition, { passive: true });

  quotesTarget.addEventListener('htmx:afterSwap', () => {
    const panel = getQuotesPanel();
    if (!panel) {
      return;
    }
    panel.dataset.activeQuoteIndex = '0';
    getQuoteButtons(panel).forEach((quote, i) => quote.classList.toggle('is-active', i === 0));
    const nav = panel.querySelector('[data-quotes-nav]');
    if (nav) {
      nav.hidden = true;
    }
    placeQuotesInView();
    requestAnimationFrame(placeQuotesInView);
  });

  host.addEventListener('click', event => {
    const trigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (trigger && host.contains(trigger) && trigger.classList.contains('is-active')) {
      event.preventDefault();
      event.stopPropagation();
      clearQuotes();
      return;
    }
  }, true);

  host.addEventListener('htmx:beforeRequest', event => {
    const elt = event.detail?.elt;
    if (!elt || !elt.classList.contains('speaker-quotes-trigger') || !elt.classList.contains('is-active')) {
      return;
    }
    event.preventDefault();
    clearQuotes();
  });

  host.addEventListener('click', event => {
    const closeBtn = event.target.closest('[data-close-quotes]');
    if (closeBtn) {
      event.preventDefault();
      clearQuotes();
      return;
    }

    const toggleCollapse = event.target.closest('[data-toggle-quotes-collapse]');
    if (toggleCollapse) {
      event.preventDefault();
      const panel = getQuotesPanel();
      setQuotesCollapsed(panel, !panel?.classList.contains('is-collapsed'));
      return;
    }

    const prevBtn = event.target.closest('[data-quote-prev]');
    if (prevBtn && !prevBtn.disabled) {
      event.preventDefault();
      const panel = getQuotesPanel();
      syncQuoteNav(panel, Number(panel?.dataset.activeQuoteIndex || 0) - 1);
      return;
    }

    const nextBtn = event.target.closest('[data-quote-next]');
    if (nextBtn && !nextBtn.disabled) {
      event.preventDefault();
      const panel = getQuotesPanel();
      syncQuoteNav(panel, Number(panel?.dataset.activeQuoteIndex || 0) + 1);
      return;
    }

    function openQuoteInMeeting(quote) {
      if (!quote) {
        return false;
      }
      const meetingUrl = host.dataset.meetingUrl;
      const turnId = quote.dataset.turnId;
      if (!meetingUrl || !turnId) {
        return false;
      }
      const url = new URL(meetingUrl, window.location.origin);
      if (quote.dataset.mentionId) {
        url.searchParams.set('mention', quote.dataset.mentionId);
      }
      url.hash = turnId;
      window.location.assign(url.toString());
      return true;
    }

    const currentPreview = event.target.closest('[data-quotes-current]');
    if (currentPreview && quotesTarget.contains(currentPreview)) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const quotes = getQuoteButtons(panel);
      const index = Number(panel?.dataset.activeQuoteIndex || 0);
      const activeQuote = quotes[index] || quotes.find(item => item.classList.contains('is-active'));
      openQuoteInMeeting(activeQuote);
      return;
    }

    const quote = event.target.closest('.eqp-quote');
    if (quote) {
      event.preventDefault();
      const panel = getQuotesPanel();
      const index = Number(quote.dataset.quoteIndex || 0);
      if (panel) {
        panel.dataset.activeQuoteIndex = String(index);
        getQuoteButtons(panel).forEach((item, i) => item.classList.toggle('is-active', i === index));
      }
      openQuoteInMeeting(quote);
      return;
    }

    const trigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (trigger && host.contains(trigger)) {
      getTriggers().forEach(item => item.classList.remove('is-active'));
      trigger.classList.add('is-active');
    }
  });

  host.addEventListener('keydown', event => {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    const currentPreview = event.target.closest('[data-quotes-current]');
    if (currentPreview && quotesTarget.contains(currentPreview)) {
      event.preventDefault();
      currentPreview.click();
      return;
    }
    const trigger = event.target.closest('.speaker-quotes-trigger[data-meeting-speaker-id]');
    if (!trigger || !host.contains(trigger)) {
      return;
    }
    event.preventDefault();
    trigger.click();
  });
}
