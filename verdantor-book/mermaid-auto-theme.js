// 原版初始化脚本处理固定主题，这里补足 Auto 随系统明暗变化的同步。
(() => {
    if (!document.querySelector('.mermaid')) {
        return;
    }

    const html = document.documentElement;
    const autoTheme = document.getElementById('mdbook-theme-default_theme');
    const darkThemes = ['ayu', 'navy', 'coal'];
    const isDark = () => darkThemes.some(theme => html.classList.contains(theme));
    const initialDark = isDark();
    let reloadPending = false;

    new MutationObserver(() => {
        if (autoTheme.classList.contains('theme-selected') &&
            isDark() !== initialDark && !reloadPending) {
            reloadPending = true;
            window.location.reload();
        }
    }).observe(html, { attributes: true, attributeFilter: ['class'] });
})();
