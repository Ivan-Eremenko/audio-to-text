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

    const totalEl = meetBody.querySelector('[data-entities-total]');
    if (totalEl) {
      totalEl.innerHTML = `<span class="d"></span>${total} total`;
    }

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
    const label = visibleCount === 1 ? '1 match' : `${visibleCount} matches`;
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
      toggle.setAttribute('aria-label', collapsed ? 'Expand quotes' : 'Collapse quotes');
      toggle.title = collapsed ? 'Expand' : 'Collapse';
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
    if (event.target.closest('[data-entity-edit], a, button')) {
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
      if (event.target.closest('[data-entity-edit], a, button')) {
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

    if (mentionId) {
      const mention = meetBody.querySelector(`.men[data-mention-id="${CSS.escape(mentionId)}"]`);
      if (mention) {
        selectEntityInPanel(mention.dataset.entityKey, mention.dataset.category);
        getMentions().forEach(candidate => {
          candidate.classList.toggle('selected', candidate.dataset.mentionId === mentionId);
        });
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
    toggle.title = collapsed ? 'Expand history' : 'Collapse history';
  }

  setCollapsed(drawer.classList.contains('is-collapsed'));
  toggle.addEventListener('click', () => {
    setCollapsed(!drawer.classList.contains('is-collapsed'));
  });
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

  document.querySelectorAll('select[data-filter-select]').forEach((select) => {
    select.addEventListener('change', () => syncFilterSelectClear(select));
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
      // Project scopes the meeting list — drop meeting when project is cleared.
      if (select.name === 'project') {
        const meeting = select.form.querySelector('select[name="meeting"]');
        if (meeting) meeting.value = '';
      }
      syncFilterSelectClear(select);
      // GET filter bars apply via submit; POST export controls only reset locally.
      if (select.form.method.toLowerCase() !== 'get') return;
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
    if (action === 'rename') return 'Renamed';
    if (action === 'merge') return 'Merged';
    return 'Unchanged';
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
        `${renamed} renamed · ${merged} merged · ${unchanged} unchanged` +
        (entityCount ? ` (${entityCount} checked)` : '');
    }
    const groups = groupItems(report.items);
    const html =
      renderGroup('Renamed', groups.rename, 'is-rename') +
      renderGroup('Merged', groups.merge, 'is-merge') +
      renderGroup('Unchanged', groups.unchanged, '');
    if (bodyEl) {
      bodyEl.innerHTML =
        html || '<div class="normalize-report-empty">No entities in this report.</div>';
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
    option.textContent = 'Create project…';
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
  const CATEGORY_META = {
    business_process: { label: 'PROC', display: 'Business Process', color: 'orange' },
    system: { label: 'SYS', display: 'System', color: 'purple' },
    role: { label: 'ROLE', display: 'Role', color: 'primary' },
    document: { label: 'DOC', display: 'Document', color: 'blue' },
    requirement: { label: 'REQ', display: 'Requirement', color: 'gold' },
    constraint: { label: 'CON', display: 'Constraint', color: 'warn' },
    metric: { label: 'MET', display: 'Metric', color: 'success' },
    decision: { label: 'DEC', display: 'Decision', color: 'primary' },
    product_group: { label: 'PROD', display: 'Product Group', color: 'blue' },
  };

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function categoryInfo(category) {
    const key = String(category || '');
    if (CATEGORY_META[key]) return CATEGORY_META[key];
    if (!key) return { label: 'ENT', display: 'Unknown category', color: 'primary' };
    return {
      label: key.slice(0, 4).toUpperCase(),
      display: key.replace(/_/g, ' '),
      color: 'primary',
    };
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
      deleteBtn.textContent = 'Delete';
      return;
    }
    const count = selectedSummaryIds().length;
    deleteBtn.disabled = deleting || count === 0;
    deleteBtn.textContent = count > 0 ? `Delete (${count})` : 'Delete';
  }

  function updateSummaryText(report) {
    if (!summaryEl) return;
    const items = Array.isArray(report?.items) ? report.items : reportItems;
    const created = Number(report?.created != null ? report.created : items.length);
    const tripleCount = Number(report?.triple_count || 0);
    const modelId = String(report?.model_id || '');
    summaryEl.textContent =
      `${created} summaries` +
      (tripleCount ? ` (${tripleCount} triples)` : '') +
      (modelId ? ` · ${modelId}` : '');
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
              ` aria-label="Select summary for ${escapeHtml(entityName)}">` +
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
            ? `<span class="entity-summary-report-relation">${escapeHtml(relation)}</span>`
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
      `<div class="normalize-report-empty" data-entity-summary-report-empty hidden>No summaries for this filter.</div>`;
    if (!html) {
      bodyEl.innerHTML =
        '<div class="normalize-report-empty">No summaries in this report.</div>';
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
    const label = ids.length === 1 ? '1 summary' : `${ids.length} summaries`;
    if (!window.confirm(`Delete ${label}? This cannot be undone.`)) return;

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
          `Delete failed (${response.status}).`;
        window.alert(message);
        return;
      }
      syncReportSeed(payload.report);
      applyReport(payload.report, { resetFilters: false });
    } catch (err) {
      window.alert('Delete failed. Please try again.');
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
    if (sec < 45) return 'just now';
    const min = Math.floor(sec / 60);
    if (min < 60) return `${min}m ago`;
    const hr = Math.floor(min / 60);
    if (hr < 24) return `${hr}h ago`;
    const day = Math.floor(hr / 24);
    return `${day}d ago`;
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
      row.querySelector('.notif-item-meta').textContent =
        `${normalizeLevel(item.level)} · ${relativeTime(item.ts)}`;
      if (item.detail) {
        const actions = document.createElement('div');
        actions.className = 'notif-item-actions';
        const detailBtn = document.createElement('button');
        detailBtn.type = 'button';
        detailBtn.className = 'notif-detail-btn';
        detailBtn.textContent = 'Details';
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

window.addEventListener('DOMContentLoaded', initEntityPanel);
window.addEventListener('DOMContentLoaded', initSpeakerQuotesPanel);
window.addEventListener('DOMContentLoaded', initAmbiguousPagers);
window.addEventListener('DOMContentLoaded', initSpeakerSamplePlayers);
window.addEventListener('DOMContentLoaded', initHistoryDrawer);
window.addEventListener('DOMContentLoaded', initFilterSelectClears);
window.addEventListener('DOMContentLoaded', initMaxConfidenceStep);
window.addEventListener('DOMContentLoaded', initNerRunsPanel);
window.addEventListener('DOMContentLoaded', initCtrlMsgDismiss);
window.addEventListener('DOMContentLoaded', initNormalizeReportModal);
window.addEventListener('DOMContentLoaded', initEntitySummaryReportModal);
window.addEventListener('DOMContentLoaded', initNotificationsInbox);
window.addEventListener('DOMContentLoaded', initCreateProjectModal);

function initCtrlMsgDismiss() {
  document.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-dismiss-ctrl-msg]');
    if (!btn) {
      return;
    }
    const msg = btn.closest('[data-ner-ctrl-msg], [data-asr-ctrl-msg]');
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
      toggle.setAttribute('aria-label', collapsed ? 'Expand quotes' : 'Collapse quotes');
      toggle.title = collapsed ? 'Expand' : 'Collapse';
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
