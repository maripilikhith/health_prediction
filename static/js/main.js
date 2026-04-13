/* ═══════════════════════════════════════════════════════════
   HealthAI Predictor — JavaScript
   ═══════════════════════════════════════════════════════════ */

// ── Scroll Animations ─────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Intersection Observer for scroll animations
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');

                // Animate factor bars when visible
                entry.target.querySelectorAll('.factor-bar-fill').forEach(bar => {
                    setTimeout(() => bar.classList.add('animated'), 200);
                });
            }
        });
    }, { threshold: 0.15, rootMargin: '0px 0px -50px 0px' });

    document.querySelectorAll('.animate-on-scroll').forEach(el => observer.observe(el));

    // Navbar scroll effect
    const navbar = document.getElementById('navbar');
    window.addEventListener('scroll', () => {
        if (window.scrollY > 50) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }
    });

    // Mobile nav toggle
    const navToggle = document.getElementById('navToggle');
    const mobileOverlay = document.getElementById('mobileNavOverlay');
    if (navToggle && mobileOverlay) {
        navToggle.addEventListener('click', () => {
            mobileOverlay.classList.toggle('active');
            document.body.style.overflow = mobileOverlay.classList.contains('active') ? 'hidden' : '';
        });
        mobileOverlay.querySelectorAll('.mobile-nav-link').forEach(link => {
            link.addEventListener('click', () => {
                mobileOverlay.classList.remove('active');
                document.body.style.overflow = '';
            });
        });
    }

    // Animate stat counters on home page
    animateCounters();

    // Graph modal close handlers
    const graphModal = document.getElementById('graphModal');
    const graphModalClose = document.getElementById('graphModalClose');
    if (graphModal) {
        if (graphModalClose) {
            graphModalClose.addEventListener('click', closeGraphModal);
        }
        graphModal.addEventListener('click', (e) => {
            if (e.target === graphModal) closeGraphModal();
        });
    }

    // Result close buttons
    ['heart', 'diabetes'].forEach(type => {
        const closeBtn = document.getElementById(`${type}ResultClose`);
        if (closeBtn) {
            closeBtn.addEventListener('click', () => {
                document.getElementById(`${type}ResultCard`).style.display = 'none';
            });
        }
    });
});

// ── Counter Animation ─────────────────────────────────────
function animateCounters() {
    const counters = document.querySelectorAll('.stat-number[data-count]');
    const counterObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting && !entry.target.dataset.animated) {
                entry.target.dataset.animated = 'true';
                const target = parseFloat(entry.target.dataset.count);
                const duration = 2000;
                const start = performance.now();
                const isFloat = target % 1 !== 0;

                function update(now) {
                    const elapsed = now - start;
                    const progress = Math.min(elapsed / duration, 1);
                    const eased = 1 - Math.pow(1 - progress, 3);
                    const current = eased * target;
                    entry.target.textContent = isFloat ? current.toFixed(1) : Math.round(current);
                    if (progress < 1) requestAnimationFrame(update);
                }
                requestAnimationFrame(update);
            }
        });
    }, { threshold: 0.5 });

    counters.forEach(c => counterObserver.observe(c));
}

// ── Graph Modal ───────────────────────────────────────────
function openGraphModal(src, title) {
    const modal = document.getElementById('graphModal');
    const img = document.getElementById('graphModalImage');
    const titleEl = document.getElementById('graphModalTitle');
    if (modal && img && titleEl) {
        img.src = src;
        img.alt = title;
        titleEl.textContent = title;
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';
    }
}

function closeGraphModal() {
    const modal = document.getElementById('graphModal');
    if (modal) {
        modal.classList.remove('active');
        document.body.style.overflow = '';
    }
}

// Close modal with Escape key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeGraphModal();
});

// ── Prediction Form Handler ───────────────────────────────
function initPredictionForm(formId, endpoint, type) {
    const form = document.getElementById(formId);
    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const submitBtn = form.querySelector('.btn-predict');
        const originalHTML = submitBtn.innerHTML;
        submitBtn.classList.add('btn-loading');
        submitBtn.innerHTML = '<span class="btn-icon">⏳</span> Analyzing...';

        // Collect form data
        const formData = new FormData(form);
        const data = {};
        formData.forEach((value, key) => {
            data[key] = value;
        });

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (result.success) {
                showResult(type, result);
            } else {
                alert('Error: ' + (result.error || 'Unknown error occurred'));
            }
        } catch (err) {
            alert('Network error. Please try again.');
            console.error(err);
        } finally {
            submitBtn.classList.remove('btn-loading');
            submitBtn.innerHTML = originalHTML;
        }
    });
}

// ── Show Prediction Result ────────────────────────────────
function showResult(type, result) {
    const resultCard = document.getElementById(`${type}ResultCard`);
    const gaugeValue = document.getElementById(`${type}GaugeValue`);
    const gaugeFill = document.getElementById(`${type}GaugeFill`);
    const levelBadge = document.getElementById(`${type}LevelBadge`);
    const factorsList = document.getElementById(`${type}FactorsList`);

    if (!resultCard) return;

    // Show the result card
    resultCard.style.display = 'block';
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'center' });

    // Animate gauge
    const pct = result.risk_percentage;
    const circumference = 2 * Math.PI * 85; // r=85
    const offset = circumference - (pct / 100) * circumference;

    // Set gauge color based on risk
    if (pct < 30) {
        gaugeFill.style.stroke = '#10b981';
        gaugeValue.style.color = '#10b981';
    } else if (pct < 60) {
        gaugeFill.style.stroke = '#f59e0b';
        gaugeValue.style.color = '#f59e0b';
    } else {
        gaugeFill.style.stroke = type === 'heart' ? '#ef4444' : '#8b5cf6';
        gaugeValue.style.color = type === 'heart' ? '#ef4444' : '#8b5cf6';
    }

    // Reset and animate
    gaugeFill.style.strokeDasharray = circumference;
    gaugeFill.style.strokeDashoffset = circumference;

    requestAnimationFrame(() => {
        setTimeout(() => {
            gaugeFill.style.strokeDashoffset = offset;
        }, 100);
    });

    // Animate counter
    let current = 0;
    const duration = 1500;
    const start = performance.now();
    function animateGauge(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        current = eased * pct;
        gaugeValue.textContent = current.toFixed(1);
        if (progress < 1) requestAnimationFrame(animateGauge);
    }
    requestAnimationFrame(animateGauge);

    // Risk level badge
    const level = result.risk_level;
    levelBadge.textContent = `${level} Risk`;
    levelBadge.className = 'level-badge';
    if (level === 'Low') levelBadge.classList.add('level-low');
    else if (level === 'Moderate') levelBadge.classList.add('level-moderate');
    else levelBadge.classList.add('level-high');

    // Factors list
    factorsList.innerHTML = '';
    result.top_factors.forEach((factor, index) => {
        const item = document.createElement('div');
        item.className = 'factor-result-item';
        item.style.animationDelay = `${index * 0.1}s`;
        item.innerHTML = `
            <span class="factor-result-rank">#${index + 1}</span>
            <span class="factor-result-name">${factor.name}</span>
            <span class="factor-result-value">${factor.importance}%</span>
        `;
        factorsList.appendChild(item);
    });
}
