/**
 * C-THRU STAGE 8.1 - Custom Cursor, Command Palette, Sticky Glass Header, and Motion Control
 * Version: 1.0.0
 * 
 * Injected once into window.parent or top document.
 * Guards against duplicate listeners on Streamlit reruns.
 */

(function () {
    // Avoid double initialization across Streamlit script reruns
    const doc = window.parent && window.parent.document ? window.parent.document : document;
    const win = window.parent && window.parent.window ? window.parent.window : window;

    if (win.__CTHRU_ENHANCEMENTS_LOADED__) {
        // Sync active nav state and effects toggle button label on Streamlit rerun
        if (typeof win.__CTHRU_UPDATE_NAV__ === 'function') {
            win.__CTHRU_UPDATE_NAV__();
        }
        if (typeof win.__CTHRU_APPLY_EFFECTS__ === 'function') {
            win.__CTHRU_APPLY_EFFECTS__();
        }
        return;
    }
    win.__CTHRU_ENHANCEMENTS_LOADED__ = true;

    // --- 1. EFFECTS PREFERENCE (Full / Lite / Off) & LOCAL STORAGE ---
    const STORAGE_KEY_EFFECTS = 'cthru_effects_level'; // 'full' | 'lite' | 'off'
    let currentEffects = win.localStorage.getItem(STORAGE_KEY_EFFECTS) || 'full';

    // Respect system prefers-reduced-motion: if set, default to 'off'
    const mediaQueryMotion = win.matchMedia('(prefers-reduced-motion: reduce)');
    if (mediaQueryMotion.matches && !win.localStorage.getItem(STORAGE_KEY_EFFECTS)) {
        currentEffects = 'off';
    }

    function applyEffectsLevel() {
        doc.body.classList.remove('effects-full', 'effects-lite', 'effects-off', 'motion-reduced');
        if (currentEffects === 'off') {
            doc.body.classList.add('effects-off', 'motion-reduced');
        } else if (currentEffects === 'lite') {
            doc.body.classList.add('effects-lite');
        } else {
            doc.body.classList.add('effects-full');
        }

        const label = currentEffects === 'full' ? 'Full' : (currentEffects === 'lite' ? 'Lite' : 'Off');
        const toggleBtn = doc.getElementById('cthru-effects-toggle-btn');
        if (toggleBtn) {
            toggleBtn.textContent = 'Effects: ' + label;
        }
        const legacyBtn = doc.getElementById('cthru-motion-toggle-btn');
        if (legacyBtn) {
            legacyBtn.textContent = 'Effects: ' + label;
        }

        // Notify 3D canvas contexts if loaded
        if (typeof win.__cthruOnEffectsChanged === 'function') {
            win.__cthruOnEffectsChanged(currentEffects);
        }
    }
    applyEffectsLevel();
    win.__CTHRU_APPLY_EFFECTS__ = applyEffectsLevel;

    win.__cthruCycleEffects = function () {
        if (currentEffects === 'full') currentEffects = 'lite';
        else if (currentEffects === 'lite') currentEffects = 'off';
        else currentEffects = 'full';
        win.localStorage.setItem(STORAGE_KEY_EFFECTS, currentEffects);
        applyEffectsLevel();
    };
    win.__cthruToggleMotion = win.__cthruCycleEffects;

    // --- 2. SCROLL PROGRESS BAR ---
    let progressBar = doc.getElementById('scroll-progress-bar');
    if (!progressBar) {
        progressBar = doc.createElement('div');
        progressBar.id = 'scroll-progress-bar';
        doc.body.appendChild(progressBar);
    }

    function updateScrollProgress() {
        const scrollTop = win.pageYOffset || doc.documentElement.scrollTop || doc.body.scrollTop || 0;
        const scrollHeight = (doc.documentElement.scrollHeight || doc.body.scrollHeight) - win.innerHeight;
        const progress = scrollHeight > 0 ? (scrollTop / scrollHeight) * 100 : 0;
        if (progressBar) {
            progressBar.style.width = Math.min(100, Math.max(0, progress)) + '%';
        }
    }
    win.addEventListener('scroll', updateScrollProgress, { passive: true });

    // --- 3. CUSTOM CURSOR (DOT + RING + CARD CHIP + PULSE) ---
    // Only initialize on pointer: fine (non-touch devices)
    const isFinePointer = win.matchMedia('(pointer: fine)').matches && !win.matchMedia('(pointer: coarse)').matches;
    let dot = doc.getElementById('cthru-cursor-dot');
    let ring = doc.getElementById('cthru-cursor-ring');

    if (isFinePointer && !dot && !ring) {
        dot = doc.createElement('div');
        dot.id = 'cthru-cursor-dot';

        ring = doc.createElement('div');
        ring.id = 'cthru-cursor-ring';
        const ringLabel = doc.createElement('span');
        ringLabel.id = 'cthru-cursor-label';
        ringLabel.textContent = 'OPEN';
        ring.appendChild(ringLabel);

        doc.body.appendChild(dot);
        doc.body.appendChild(ring);

        let mouseX = -100, mouseY = -100;
        let ringX = -100, ringY = -100;

        doc.addEventListener('mousemove', function (e) {
            mouseX = e.clientX;
            mouseY = e.clientY;
            dot.style.left = mouseX + 'px';
            dot.style.top = mouseY + 'px';
        }, { passive: true });

        // Eased trailing ring animation
        function renderCursorRing() {
            if (currentEffects === 'off') {
                dot.style.display = 'none';
                ring.style.display = 'none';
            } else if (currentEffects === 'lite') {
                dot.style.display = 'block';
                ring.style.display = 'block';
                // Lock ring directly to mouse without trail calculation
                ring.style.left = mouseX + 'px';
                ring.style.top = mouseY + 'px';
            } else {
                dot.style.display = 'block';
                ring.style.display = 'block';
                const ease = 0.18;
                ringX += (mouseX - ringX) * ease;
                ringY += (mouseY - ringY) * ease;
                ring.style.left = ringX + 'px';
                ring.style.top = ringY + 'px';
            }
            win.requestAnimationFrame(renderCursorRing);
        }
        win.requestAnimationFrame(renderCursorRing);

        // Click Pulse
        doc.addEventListener('click', function (e) {
            const pulse = doc.createElement('div');
            pulse.className = 'cthru-pulse-ring';
            pulse.style.cssText = `
                position: fixed;
                left: ${e.clientX}px;
                top: ${e.clientY}px;
                width: 24px;
                height: 24px;
                border: 2px solid #22D3EE;
                border-radius: 50%;
                pointer-events: none;
                z-index: 1000001;
                transform: translate(-50%, -50%);
            `;
            doc.body.appendChild(pulse);
            setTimeout(() => {
                if (pulse.parentNode) pulse.parentNode.removeChild(pulse);
            }, 450);
        });

        // Hover handling for inputs (restore native cursor), links, buttons, and cards
        doc.addEventListener('mouseover', function (e) {
            const target = e.target;
            const textInput = target.closest('input, textarea, select, [contenteditable="true"], .stSelectbox, .stSlider');
            if (textInput) {
                dot.style.opacity = '0';
                ring.style.opacity = '0';
                ring.classList.remove('active-hover', 'active-card');
                return;
            }
            dot.style.opacity = '1';
            ring.style.opacity = '1';

            const interactive = target.closest('a, button, .stButton, [role="button"], .cthru-nav-link');
            const glassCard = target.closest('.glass-card, [data-testid="stMetric"], .stMetric');

            if (interactive) {
                ring.classList.add('active-hover');
                ring.classList.remove('active-card');
            } else if (glassCard) {
                ring.classList.add('active-card');
                ring.classList.remove('active-hover');
            } else {
                ring.classList.remove('active-hover');
                ring.classList.remove('active-card');
            }
        });
    }

    // --- 4. REVEAL-ON-SCROLL FOR CARDS ---
    function checkRevealCards() {
        const cards = doc.querySelectorAll('.glass-card, [data-testid="stMetric"]');
        const triggerBottom = win.innerHeight * 0.92;
        cards.forEach(card => {
            if (!card.classList.contains('reveal-card')) {
                card.classList.add('reveal-card');
            }
            const top = card.getBoundingClientRect().top;
            if (top < triggerBottom) {
                card.classList.add('revealed');
            }
        });
    }
    win.addEventListener('scroll', checkRevealCards, { passive: true });
    setTimeout(checkRevealCards, 300);

    // --- 5. COMMAND PALETTE (CTRL+K / '/') ---
    const PALETTE_PAGES = [
        { title: "Home", path: "", shortcut: "H" },
        { title: "Achievements", path: "achievements", shortcut: "A" },
        { title: "Metrics", path: "metrics", shortcut: "M" },
        { title: "Research", path: "research", shortcut: "R" },
        { title: "Live Demo", path: "live-demo", shortcut: "D" },
        { title: "Try the Model", path: "try-the-model", shortcut: "T" },
        { title: "Contact", path: "contact", shortcut: "C" },
        { title: "Privacy & Terms", path: "privacy", shortcut: "P" },
        { title: "Account / Sign In", path: "account", shortcut: "U" }
    ];

    let cmdBackdrop = doc.getElementById('cthru-cmd-palette-backdrop');
    if (!cmdBackdrop) {
        cmdBackdrop = doc.createElement('div');
        cmdBackdrop.id = 'cthru-cmd-palette-backdrop';
        cmdBackdrop.innerHTML = `
            <div id="cthru-cmd-palette-modal" role="dialog" aria-modal="true" aria-label="Command Palette">
                <input id="cthru-cmd-input" type="text" placeholder="Type a destination or command... (Esc to close)" autocomplete="off" />
                <ul id="cthru-cmd-list"></ul>
            </div>
        `;
        doc.body.appendChild(cmdBackdrop);

        const cmdInput = cmdBackdrop.querySelector('#cthru-cmd-input');
        const cmdList = cmdBackdrop.querySelector('#cthru-cmd-list');

        function renderCmdItems(filterText) {
            cmdList.innerHTML = '';
            const filtered = PALETTE_PAGES.filter(p => 
                p.title.toLowerCase().includes(filterText.toLowerCase()) || 
                p.path.toLowerCase().includes(filterText.toLowerCase())
            );

            filtered.forEach((p, idx) => {
                const li = doc.createElement('li');
                li.className = 'cthru-cmd-item' + (idx === 0 ? ' selected' : '');
                li.setAttribute('data-path', p.path);
                li.innerHTML = `
                    <span>🛰️ ${p.title}</span>
                    <span class="cthru-cmd-shortcut">${p.shortcut}</span>
                `;
                li.addEventListener('click', () => {
                    win.__cthruNavigate(p.path);
                    closeCmdPalette();
                });
                cmdList.appendChild(li);
            });
        }

        function openCmdPalette() {
            cmdBackdrop.classList.add('open');
            cmdInput.value = '';
            renderCmdItems('');
            setTimeout(() => cmdInput.focus(), 50);
        }

        function closeCmdPalette() {
            cmdBackdrop.classList.remove('open');
        }

        cmdBackdrop.addEventListener('click', (e) => {
            if (e.target === cmdBackdrop) closeCmdPalette();
        });

        cmdInput.addEventListener('input', (e) => {
            renderCmdItems(e.target.value);
        });

        // Keyboard navigation inside palette
        cmdInput.addEventListener('keydown', (e) => {
            const items = cmdList.querySelectorAll('.cthru-cmd-item');
            let selectedIdx = Array.from(items).findIndex(el => el.classList.contains('selected'));

            if (e.key === 'ArrowDown') {
                e.preventDefault();
                if (items.length > 0) {
                    if (selectedIdx >= 0) items[selectedIdx].classList.remove('selected');
                    selectedIdx = (selectedIdx + 1) % items.length;
                    items[selectedIdx].classList.add('selected');
                    items[selectedIdx].scrollIntoView({ block: 'nearest' });
                }
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                if (items.length > 0) {
                    if (selectedIdx >= 0) items[selectedIdx].classList.remove('selected');
                    selectedIdx = (selectedIdx - 1 + items.length) % items.length;
                    items[selectedIdx].classList.add('selected');
                    items[selectedIdx].scrollIntoView({ block: 'nearest' });
                }
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (selectedIdx >= 0 && items[selectedIdx]) {
                    items[selectedIdx].click();
                }
            } else if (e.key === 'Escape') {
                closeCmdPalette();
            }
        });

        // Global hotkey: Ctrl+K or '/'
        doc.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
                e.preventDefault();
                openCmdPalette();
            } else if (e.key === '/' && !['INPUT', 'TEXTAREA'].includes(doc.activeElement.tagName)) {
                e.preventDefault();
                openCmdPalette();
            }
        });
    }

    // --- 6. NAVIGATION HELPER ---
    win.__cthruNavigate = function (urlPath) {
        const clean = (urlPath || '').replace(/^\/+/, '');
        win.location.href = clean ? (win.location.origin + '/' + clean) : (win.location.origin + '/');
    };

    // --- 7. SLIDING UNDERLINE FOR HEADER ---
    win.__CTHRU_UPDATE_NAV__ = function () {
        const header = doc.querySelector('.cthru-header-container');
        if (!header) return;

        const links = header.querySelectorAll('.cthru-nav-link');
        const indicator = doc.getElementById('cthru-sliding-indicator');
        if (!indicator) return;

        let activeFound = false;
        links.forEach(link => {
            if (link.classList.contains('active')) {
                activeFound = true;
                const rect = link.getBoundingClientRect();
                const parentRect = link.parentElement.parentElement.getBoundingClientRect();
                indicator.style.left = (rect.left - parentRect.left) + 'px';
                indicator.style.width = rect.width + 'px';
                indicator.style.opacity = '1';
            }
        });

        if (!activeFound) {
            indicator.style.opacity = '0';
        }
    };

    setTimeout(() => {
        if (typeof win.__CTHRU_UPDATE_NAV__ === 'function') {
            win.__CTHRU_UPDATE_NAV__();
        }
    }, 200);

})();
