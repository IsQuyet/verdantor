(() => {
    const root = new URL('.', document.currentScript.src);
    const wrapper = document.getElementById('mdbook-search-wrapper');
    const form = document.getElementById('mdbook-searchbar-outer');
    const input = document.getElementById('mdbook-searchbar');
    const button = document.getElementById('mdbook-search-toggle');
    const resultsOuter = document.getElementById('mdbook-searchresults-outer');
    const header = document.getElementById('mdbook-searchresults-header');
    const results = document.getElementById('mdbook-searchresults');
    const main = document.querySelector('main');
    input.setAttribute('aria-describedby', header.id);

    let api;
    let highlightRevision = 0;
    let timer;
    let revision = 0;
    let composing = false;
    let selected = -1;
    let opened = false;

    window.search = {
        hasFocus: () => document.activeElement === input,
    };

    function updateLocation(query, exiting = false) {
        const url = new URL(location.href);
        const hadSearch = url.searchParams.has('search');
        url.searchParams.delete('highlight');
        if (exiting) {
            url.searchParams.delete('search');
        } else {
            url.searchParams.set('search', query);
            url.hash = '';
        }
        if (url.href === location.href) return;
        const push = exiting ? Boolean(input.value.trim()) : !hadSearch;
        history[push ? 'pushState' : 'replaceState']({}, '', url);
    }

    function clearResults() {
        selected = -1;
        input.removeAttribute('aria-activedescendant');
        results.replaceChildren();
    }

    function showSearch(visible) {
        opened = visible;
        wrapper.classList.toggle('hidden', !visible);
        button.setAttribute('aria-expanded', String(visible));
        if (visible) {
            window.scrollTo(0, 0);
            input.focus();
        }
    }

    function closeSearch(updateHistory = true) {
        clearTimeout(timer);
        revision++;
        form.classList.remove('searching');
        input.classList.remove('active');
        resultsOuter.classList.add('hidden');
        clearResults();
        showSearch(false);
        clearHighlights();
        if (updateHistory) updateLocation('', true);
    }

    function appendExcerpt(parent, excerpt) {
        const template = document.createElement('template');
        template.innerHTML = excerpt;
        // 摘要只保留文本和命中标记，使用 mdBook 既有的 em 样式。
        for (const node of template.content.childNodes) {
            if (node.nodeType === Node.ELEMENT_NODE && node.nodeName === 'MARK') {
                const mark = document.createElement('em');
                mark.textContent = node.textContent;
                parent.append(mark);
            } else {
                parent.append(document.createTextNode(node.textContent));
            }
        }
    }

    function renderResults(pages) {
        const seen = new Set();
        clearResults();
        for (const page of pages) {
            const sections = page.sub_results?.length ? page.sub_results : [page];
            for (const section of sections) {
                const url = new URL(section.url || page.url, root);
                if (!url.href.startsWith(root.href)) {
                    throw new Error(`搜索结果不属于当前书籍：${url.href}`);
                }
                if (seen.has(url.href)) continue;
                seen.add(url.href);

                const item = document.createElement('li');
                item.id = `mdbook-search-result-${results.children.length}`;
                const link = document.createElement('a');
                const title = page.meta.title;
                link.textContent = section.title && section.title !== title
                    ? `${title} » ${section.title}` : title;
                link.href = url.href;
                const teaser = document.createElement('span');
                teaser.className = 'teaser';
                teaser.id = `${item.id}-teaser`;
                appendExcerpt(teaser, section.excerpt || page.excerpt);
                link.setAttribute('aria-details', teaser.id);
                item.append(link, teaser);
                results.append(item);
                if (results.children.length === 30) return;
            }
        }
    }

    async function runSearch(query, request) {
        try {
            api ??= import(new URL('pagefind/pagefind.js', root).href).then(async pagefind => {
                await pagefind.options({ highlightParam: 'highlight' });
                return pagefind;
            });
            const pagefind = await api;
            const found = await pagefind.search(query);
            if (request !== revision) return;
            const pages = await Promise.all(found.results.slice(0, 30).map(result => result.data()));
            if (request !== revision) return;
            renderResults(pages);
            header.textContent = found.results.length
                ? `找到 ${found.results.length} 篇相关文章，显示 ${results.children.length} 处匹配。`
                : `没有找到“${query}”相关的内容。`;
        } catch (error) {
            if (request !== revision) return;
            clearResults();
            header.textContent = '搜索不可用，请确认已生成 Pagefind 索引后刷新页面。';
            console.error('Pagefind 搜索失败', error);
        } finally {
            if (request === revision) form.classList.remove('searching');
        }
    }

    function scheduleSearch(updateHistory = true, delay = 150) {
        clearTimeout(timer);
        const request = ++revision;
        const query = input.value.trim();
        clearHighlights();
        clearResults();
        input.classList.toggle('active', Boolean(query));
        resultsOuter.classList.toggle('hidden', !query);
        form.classList.toggle('searching', Boolean(query));
        if (updateHistory) updateLocation(query);
        if (!query) return;
        header.textContent = '正在搜索…';
        timer = setTimeout(() => runSearch(query, request), delay);
    }

    function selectResult(index) {
        const items = [...results.children];
        selected = Math.max(-1, Math.min(index, items.length - 1));
        items.forEach((item, i) => item.classList.toggle('focus', i === selected));
        if (selected < 0) {
            input.removeAttribute('aria-activedescendant');
            input.focus();
            input.select();
        } else {
            input.blur();
            input.setAttribute('aria-activedescendant', items[selected].id);
            items[selected].scrollIntoView({ block: 'nearest' });
        }
    }

    function followResult() {
        const index = document.activeElement === input ? 0 : Math.max(selected, 0);
        results.children[index]?.querySelector('a').click();
    }

    button.addEventListener('click', () => {
        if (opened) {
            showSearch(false);
        } else {
            showSearch(true);
            input.select();
            if (input.value.trim()) scheduleSearch();
        }
    });
    input.addEventListener('input', event => {
        if (!composing && !event.isComposing) scheduleSearch();
    });
    input.addEventListener('compositionstart', () => {
        composing = true;
        revision++;
        clearTimeout(timer);
        clearResults();
        clearHighlights();
        resultsOuter.classList.add('hidden');
        form.classList.remove('searching');
    });
    input.addEventListener('compositionend', () => {
        composing = false;
        scheduleSearch();
    });
    form.addEventListener('submit', event => {
        event.preventDefault();
        if (!composing) followResult();
    });
    document.addEventListener('focusin', () => {
        if (document.activeElement === document.body) return;
        selected = -1;
        input.removeAttribute('aria-activedescendant');
        results.querySelectorAll('li.focus').forEach(item => item.classList.remove('focus'));
    });
    document.addEventListener('keydown', event => {
        if (event.isComposing || composing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const target = event.composedPath()[0];
        const editable = target instanceof Element &&
            ((target.matches('input, textarea, select') && !target.classList.contains('checkbox-img')) || target.isContentEditable);
        const fromInput = document.activeElement === input;
        const virtualSelection = selected >= 0 && document.activeElement === document.body;
        if (event.key === 'Escape' && (!editable || target === input)) {
            const url = new URL(location.href);
            if (opened || url.searchParams.has('search') || url.searchParams.has('highlight') || main.querySelector('mark.mdbook-search-highlight')) {
                event.preventDefault();
                const wasOpen = opened;
                closeSearch();
                if (wasOpen) button.focus();
            }
            return;
        }
        if (!editable && (event.key === '/' || event.key === 's')) {
            event.preventDefault();
            showSearch(true);
            input.select();
            if (input.value.trim()) scheduleSearch();
        } else if (opened && (!editable || event.target === input)) {
            if (event.key === 'ArrowDown' && (fromInput || virtualSelection)) {
                event.preventDefault();
                selectResult(fromInput ? 0 : selected + 1);
            } else if (event.key === 'ArrowUp' && virtualSelection) {
                event.preventDefault();
                selectResult(selected - 1);
            } else if (event.key === 'Enter' && (fromInput || virtualSelection)) {
                event.preventDefault();
                followResult();
            }
        }
    }, true);

    function removeHighlights(marks) {
        for (const mark of marks) {
            const parent = mark.parentNode;
            mark.replaceWith(...mark.childNodes);
            parent?.normalize();
        }
    }

    function clearHighlights() {
        highlightRevision++;
        removeHighlights(main.querySelectorAll('mark.mdbook-search-highlight'));
    }

    async function restoreHighlights() {
        clearHighlights();
        if (!new URL(location.href).searchParams.getAll('highlight').some(Boolean)) return;
        const request = highlightRevision;
        try {
            const { default: PagefindHighlight } = await import(
                new URL('pagefind/pagefind-highlight.js', root).href);
            if (request !== highlightRevision) return;
            const marks = [];
            new PagefindHighlight({
                markContext: main,
                highlightParam: 'highlight',
                addStyles: false,
                markOptions: {
                    className: 'mdbook-search-highlight',
                    exclude: ['text', '.mermaid', '.mermaid *', '[data-pagefind-ignore]', '[data-pagefind-ignore] *'],
                    each: mark => marks.push(mark),
                    done: () => {
                        if (request !== highlightRevision) removeHighlights(marks);
                    },
                },
            });
        } catch (error) {
            console.error('Pagefind 正文高亮加载失败', error);
        }
    }

    main.addEventListener('click', event => {
        if (!(event.target instanceof Element) || !event.target.closest('mark.mdbook-search-highlight')) return;
        highlightRevision++;
        const marks = [...main.querySelectorAll('mark.mdbook-search-highlight')];
        marks.forEach(mark => mark.classList.add('fade-out'));
        window.setTimeout(() => removeHighlights(marks), 300);
        const url = new URL(location.href);
        url.searchParams.delete('highlight');
        history.replaceState({}, '', url);
    });

    function restoreSearch() {
        const query = new URL(location.href).searchParams.get('search');
        if (query) {
            input.value = query;
            showSearch(true);
            scheduleSearch(false, 0);
        } else {
            closeSearch(false);
        }
    }
    window.addEventListener('popstate', () => {
        restoreSearch();
        restoreHighlights();
    });
    restoreSearch();
    restoreHighlights();
})();
