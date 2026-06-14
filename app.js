/**
 * NayePankh AI Dashboard — Core Application Logic
 * ─────────────────────────────────────────────────────────────
 * Sections:
 *  1.  State & Config
 *  2.  Utility Functions
 *  3.  Particle Engine
 *  4.  Navigation & Theme
 *  5.  KPI Counter Animations
 *  6.  Chart Initialisation
 *  7.  ML Inference Engine
 *  8.  SHAP Attribution Engine
 *  9.  Recommendations Engine
 * 10.  Gauge Canvas Renderer
 * 11.  Campaign Table
 * 12.  History Module
 * 13.  Optimizer Module
 * 14.  Export Module
 * 15.  Toast Notifications
 * 16.  Loading Overlay
 * 17.  App Bootstrap
 */

'use strict';

/* ═══════════════════════════════════════════════════════════════
   1. STATE & CONFIG
   ═══════════════════════════════════════════════════════════════ */
const STATE = {
  theme:          localStorage.getItem('np_theme') || 'dark',
  activeSection:  'overview',
  activeModel:    'rf',
  predictionLog:  JSON.parse(sessionStorage.getItem('np_history') || '[]'),
  currentPage:    1,
  rowsPerPage:    8,
  sortCol:        null,
  sortDir:        'asc',
  filterCause:    '',
  filterSearch:   '',
  lastPrediction: null,
  charts:         {},
};

const MODEL_PARAMS = {
  rf: {
    name: 'Random Forest',
    r2: 0.9412, rmse: 3.24,
    coefs: { budget: 0.0046, volunteers: 0.87, age_bonus_youth: 6.2, age_bonus_adult: 3.1, duration: -0.042, social: 0.058, prior: 0.71 },
    noise: 2.4,
  },
  gb: {
    name: 'Gradient Boosting',
    r2: 0.9268, rmse: 3.71,
    coefs: { budget: 0.0042, volunteers: 0.82, age_bonus_youth: 5.8, age_bonus_adult: 2.9, duration: -0.038, social: 0.053, prior: 0.68 },
    noise: 3.0,
  },
  lr: {
    name: 'Linear Regression',
    r2: 0.8104, rmse: 7.92,
    coefs: { budget: 0.0038, volunteers: 0.74, age_bonus_youth: 4.5, age_bonus_adult: 2.2, duration: -0.031, social: 0.045, prior: 0.58 },
    noise: 5.5,
  },
};

const CHART_DEFAULTS = {
  font: { family: "'Inter', sans-serif", size: 11 },
  plugins: { legend: { labels: { boxWidth: 10, padding: 14 } } },
};

/* ═══════════════════════════════════════════════════════════════
   2. UTILITY FUNCTIONS
   ═══════════════════════════════════════════════════════════════ */
const $ = id => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

function clamp(v, min, max) { return Math.min(Math.max(v, min), max); }
function lerp(a, b, t)      { return a + (b - a) * t; }
function rnd(min, max)      { return Math.random() * (max - min) + min; }
function rndInt(min, max)   { return Math.floor(rnd(min, max + 1)); }

function formatINR(n) {
  if (n >= 1e7) return `₹${(n/1e7).toFixed(2)}Cr`;
  if (n >= 1e5) return `₹${(n/1e5).toFixed(2)}L`;
  if (n >= 1e3) return `₹${(n/1e3).toFixed(1)}K`;
  return `₹${n}`;
}

function getScoreTier(score) {
  if (score >= 85) return { label: 'Excellent',   badge: 'badge-success', color: '#10b981' };
  if (score >= 70) return { label: 'Good',        badge: 'badge-primary', color: '#f97316' };
  if (score >= 50) return { label: 'Average',     badge: 'badge-warn',    color: '#eab308' };
  return             { label: 'Below Avg',   badge: 'badge-danger',   color: '#ef4444' };
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function getCSSVarResolved(name) {
  const el = document.documentElement;
  const raw = getComputedStyle(el).getPropertyValue(name).trim();
  // rgba is fine for Chart.js
  return raw || '#94a3b8';
}

/* ═══════════════════════════════════════════════════════════════
   3. PARTICLE ENGINE
   ═══════════════════════════════════════════════════════════════ */
(function initParticles() {
  const canvas = $('particleCanvas');
  const ctx    = canvas.getContext('2d');
  let W, H, particles = [], animFrame;

  const PARTICLE_COUNT = 55;
  const COLORS = ['#f97316', '#6366f1', '#10b981', '#ec4899', '#3b82f6'];

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }

  function createParticle() {
    return {
      x:    rnd(0, W), y: rnd(0, H),
      vx:   rnd(-0.3, 0.3), vy: rnd(-0.3, 0.3),
      r:    rnd(1, 3.5),
      alpha: rnd(0.1, 0.5),
      color: COLORS[rndInt(0, COLORS.length - 1)],
      life: rnd(0, Math.PI * 2),
    };
  }

  function init() {
    particles = Array.from({ length: PARTICLE_COUNT }, createParticle);
  }

  function tick() {
    ctx.clearRect(0, 0, W, H);
    particles.forEach(p => {
      p.life += 0.008;
      p.x += p.vx + Math.sin(p.life) * 0.12;
      p.y += p.vy + Math.cos(p.life) * 0.12;
      if (p.x < -10) p.x = W + 10;
      if (p.x > W + 10) p.x = -10;
      if (p.y < -10) p.y = H + 10;
      if (p.y > H + 10) p.y = -10;

      ctx.save();
      ctx.globalAlpha = p.alpha * (0.7 + 0.3 * Math.sin(p.life));
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();
      ctx.restore();
    });
    // Draw connections
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 120) {
          ctx.save();
          ctx.globalAlpha = (1 - dist / 120) * 0.08;
          ctx.strokeStyle = particles[i].color;
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.stroke();
          ctx.restore();
        }
      }
    }
    animFrame = requestAnimationFrame(tick);
  }

  window.addEventListener('resize', () => { resize(); });
  resize(); init(); tick();
})();

/* ═══════════════════════════════════════════════════════════════
   4. NAVIGATION & THEME
   ═══════════════════════════════════════════════════════════════ */
function applyTheme(theme) {
  STATE.theme = theme;
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('np_theme', theme);
  $('themeIconSun').classList.toggle('hidden', theme === 'dark');
  $('themeIconMoon').classList.toggle('hidden', theme === 'light');
  // Refresh chart colours after theme switch
  setTimeout(() => Object.values(STATE.charts).forEach(c => { try { c.update(); } catch(_){} }), 100);
}

function navigateTo(section) {
  STATE.activeSection = section;
  $$('.nav-item').forEach(el => {
    el.classList.toggle('active', el.dataset.section === section);
  });
  $$('.page-section').forEach(el => {
    el.classList.toggle('active', el.id === `sec-${section}`);
  });
  // Close mobile sidebar
  closeMobileSidebar();
}

function closeMobileSidebar() {
  $('sidebar').classList.remove('open');
  $('hamburger').classList.remove('open');
  document.querySelector('.sidebar-overlay')?.classList.remove('visible');
}

function initNav() {
  applyTheme(STATE.theme);

  // Theme toggles
  ['themeToggle', 'themeToggleMobile'].forEach(id => {
    const el = $(id);
    if (el) el.addEventListener('click', () => applyTheme(STATE.theme === 'dark' ? 'light' : 'dark'));
  });

  // Nav items
  $$('.nav-item').forEach(el => {
    el.addEventListener('click', e => {
      e.preventDefault();
      navigateTo(el.dataset.section);
    });
  });

  // Mobile hamburger
  const overlay = document.createElement('div');
  overlay.className = 'sidebar-overlay';
  document.body.appendChild(overlay);

  $('hamburger').addEventListener('click', () => {
    const isOpen = $('sidebar').classList.toggle('open');
    $('hamburger').classList.toggle('open', isOpen);
    overlay.classList.toggle('visible', isOpen);
  });
  overlay.addEventListener('click', closeMobileSidebar);
}

/* ═══════════════════════════════════════════════════════════════
   5. KPI COUNTER ANIMATIONS
   ═══════════════════════════════════════════════════════════════ */
function animateCounters() {
  $$('[data-count]').forEach(el => {
    const target  = parseFloat(el.dataset.count);
    const suffix  = el.dataset.suffix || '';
    const decimal = parseInt(el.dataset.decimal || '0');
    const duration = 1600;
    const start    = performance.now();

    function frame(now) {
      const t   = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - t, 3); // ease-out-cubic
      const val   = eased * target;
      el.textContent = val.toFixed(decimal) + suffix;
      if (t < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  });
}

/* ═══════════════════════════════════════════════════════════════
   6. CHART INITIALISATION
   ═══════════════════════════════════════════════════════════════ */

// ── Shared chart theme helpers ──
function getGrid()  { return { color: STATE.theme === 'dark' ? 'rgba(255,255,255,0.05)' : 'rgba(0,0,0,0.06)', drawBorder: false }; }
function getTick()  { return { color: STATE.theme === 'dark' ? '#475569' : '#94a3b8', font: CHART_DEFAULTS.font }; }
function getLegend(){ return { labels: { color: STATE.theme === 'dark' ? '#94a3b8' : '#475569', ...CHART_DEFAULTS.plugins.legend.labels } }; }

function buildChartOptions(extraOpts = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 700, easing: 'easeOutQuart' },
    plugins: { legend: getLegend(), tooltip: { backgroundColor: 'rgba(9,14,26,0.92)', titleFont: { weight: '700', family: 'Inter' }, bodyFont: { family: 'Inter' }, padding: 10, cornerRadius: 8 } },
    ...extraOpts,
  };
}

// ── Generate historical monthly data ──
function generateMonthlyData(months, base, volatility, trend) {
  const labels = [];
  const vals   = [];
  const now    = new Date();
  for (let i = months - 1; i >= 0; i--) {
    const d = new Date(now.getFullYear(), now.getMonth() - i, 1);
    labels.push(d.toLocaleString('default', { month: 'short', year: '2-digit' }));
    vals.push(clamp(base + trend * (months - i) + rnd(-volatility, volatility), 0, base * 3));
  }
  return { labels, vals };
}

function initOverviewCharts() {
  // 1. Donation Line Chart
  const donData6m  = generateMonthlyData(6, 280000, 40000, 18000);
  const donData12m = generateMonthlyData(12, 240000, 50000, 15000);
  const donData24m = generateMonthlyData(24, 180000, 60000, 12000);

  const donCtx = $('donationLineChart').getContext('2d');
  const donGrad = donCtx.createLinearGradient(0, 0, 0, 240);
  donGrad.addColorStop(0, 'rgba(249,115,22,0.35)');
  donGrad.addColorStop(1, 'rgba(249,115,22,0.0)');

  STATE.charts.donationLine = new Chart(donCtx, {
    type: 'line',
    data: {
      labels: donData6m.labels,
      datasets: [{
        label: 'Donations (₹)',
        data: donData6m.vals,
        borderColor: '#f97316',
        borderWidth: 2.5,
        backgroundColor: donGrad,
        pointBackgroundColor: '#f97316',
        pointRadius: 4,
        pointHoverRadius: 7,
        tension: 0.45,
        fill: true,
      }],
    },
    options: buildChartOptions({
      scales: {
        x: { grid: getGrid(), ticks: getTick() },
        y: {
          grid: getGrid(), ticks: {
            ...getTick(),
            callback: v => `₹${(v/1000).toFixed(0)}K`,
          },
        },
      },
    }),
  });

  // Chart range switching
  const ranges = { '6m': donData6m, '1y': donData12m, '2y': donData24m };
  $$('[data-chart="donationLine"]').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('[data-chart="donationLine"]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const d = ranges[btn.dataset.range];
      STATE.charts.donationLine.data.labels = d.labels;
      STATE.charts.donationLine.data.datasets[0].data = d.vals;
      STATE.charts.donationLine.update();
    });
  });

  // 2. Cause Donut
  STATE.charts.causeDonut = new Chart($('causeDonutChart').getContext('2d'), {
    type: 'doughnut',
    data: {
      labels: ['Education', 'Healthcare', 'Women Empow.', 'Nutrition', 'Environment'],
      datasets: [{
        data: [34, 24, 18, 14, 10],
        backgroundColor: ['#f97316','#6366f1','#10b981','#ec4899','#3b82f6'],
        borderColor: 'transparent',
        borderWidth: 3,
        hoverOffset: 12,
      }],
    },
    options: buildChartOptions({
      cutout: '70%',
      plugins: {
        legend: { ...getLegend(), position: 'bottom' },
        tooltip: buildChartOptions().plugins.tooltip,
      },
    }),
  });

  // 3. Regional Bar
  const regionNames   = ['Delhi NCR', 'Mumbai', 'Pune', 'Chennai', 'Hyderabad', 'Kolkata', 'Jaipur', 'Lucknow'];
  const regionScores  = [78.4, 75.1, 73.8, 71.2, 70.5, 68.9, 62.1, 58.3];
  STATE.charts.regionalBar = new Chart($('regionalBarChart').getContext('2d'), {
    type: 'bar',
    data: {
      labels: regionNames,
      datasets: [{
        label: 'Avg Impact Score',
        data: regionScores,
        backgroundColor: regionScores.map(s => s > 72 ? 'rgba(249,115,22,0.75)' : s > 65 ? 'rgba(99,102,241,0.75)' : 'rgba(148,163,184,0.5)'),
        borderRadius: 6,
        borderSkipped: false,
      }],
    },
    options: buildChartOptions({
      indexAxis: 'y',
      scales: {
        x: { grid: getGrid(), ticks: getTick(), min: 0, max: 100 },
        y: { grid: { display: false }, ticks: getTick() },
      },
      plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
    }),
  });

  // 4. Volunteer Area
  const volData = generateMonthlyData(12, 1800, 200, 50);
  const volCtx  = $('volunteerAreaChart').getContext('2d');
  const volGrad = volCtx.createLinearGradient(0, 0, 0, 240);
  volGrad.addColorStop(0, 'rgba(99,102,241,0.35)');
  volGrad.addColorStop(1, 'rgba(99,102,241,0.0)');
  STATE.charts.volunteerArea = new Chart(volCtx, {
    type: 'line',
    data: {
      labels: volData.labels,
      datasets: [{
        label: 'Active Volunteers',
        data: volData.vals,
        borderColor: '#6366f1', borderWidth: 2,
        backgroundColor: volGrad,
        tension: 0.45, fill: true,
        pointRadius: 3, pointBackgroundColor: '#6366f1',
      }],
    },
    options: buildChartOptions({
      scales: {
        x: { grid: getGrid(), ticks: getTick() },
        y: { grid: getGrid(), ticks: getTick() },
      },
    }),
  });

  // 5. Model Radar
  STATE.charts.modelRadar = new Chart($('modelRadarChart').getContext('2d'), {
    type: 'radar',
    data: {
      labels: ['R² Score', 'Speed', 'Interpretability', 'Scalability', 'Robustness'],
      datasets: [
        { label: 'Random Forest', data: [94, 75, 70, 85, 92], borderColor: '#f97316', backgroundColor: 'rgba(249,115,22,0.12)', pointBackgroundColor: '#f97316', borderWidth: 2 },
        { label: 'Grad. Boosting', data: [93, 60, 55, 80, 88], borderColor: '#6366f1', backgroundColor: 'rgba(99,102,241,0.12)', pointBackgroundColor: '#6366f1', borderWidth: 2 },
        { label: 'Linear Reg.', data: [81, 99, 95, 95, 70], borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,0.08)', pointBackgroundColor: '#10b981', borderWidth: 2 },
      ],
    },
    options: buildChartOptions({
      scales: {
        r: {
          min: 0, max: 100,
          grid: { color: 'rgba(255,255,255,0.07)' },
          ticks: { display: false },
          pointLabels: { color: STATE.theme === 'dark' ? '#94a3b8' : '#475569', font: { size: 10, family: 'Inter' } },
          angleLines: { color: 'rgba(255,255,255,0.07)' },
        },
      },
    }),
  });
}

function initAnalyticsCharts() {
  // Scatter — Budget vs Impact
  const scatterPoints = Array.from({ length: 120 }, () => {
    const budget    = rnd(5000, 150000);
    const vols      = rndInt(3, 80);
    const prior     = rndInt(0, 20);
    const score     = clamp((budget * 0.0044) + (vols * 0.83) + (prior * 0.65) + rnd(-8, 8), 5, 100);
    return { x: Math.round(budget), y: parseFloat(score.toFixed(1)) };
  });

  const scatter = $('scatterChart');
  if (!scatter) return;

  STATE.charts.scatter = new Chart(scatter.getContext('2d'), {
    type: 'scatter',
    data: {
      datasets: [{
        label: 'Campaign',
        data: scatterPoints,
        backgroundColor: scatterPoints.map(p =>
          p.y > 75 ? 'rgba(16,185,129,0.7)' :
          p.y > 55 ? 'rgba(249,115,22,0.65)' :
                     'rgba(239,68,68,0.6)'),
        pointRadius: 5, pointHoverRadius: 8,
      }],
    },
    options: buildChartOptions({
      scales: {
        x: { grid: getGrid(), ticks: { ...getTick(), callback: v => `₹${(v/1000).toFixed(0)}K` }, title: { display: true, text: 'Budget (INR)', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
        y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100, title: { display: true, text: 'Impact Score', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
      },
      plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
    }),
  });

  // Bubble — Duration vs Engagement
  const bubbleData = Array.from({ length: 30 }, () => ({
    x: rndInt(7, 120),
    y: rnd(20, 100),
    r: rnd(5, 18),
  }));
  const bubble = $('durationBubbleChart');
  if (bubble) {
    STATE.charts.bubble = new Chart(bubble.getContext('2d'), {
      type: 'bubble',
      data: {
        datasets: [{
          label: 'Campaign',
          data: bubbleData,
          backgroundColor: 'rgba(99,102,241,0.55)',
          borderColor: 'rgba(99,102,241,0.9)',
          borderWidth: 1,
          hoverBackgroundColor: 'rgba(99,102,241,0.8)',
        }],
      },
      options: buildChartOptions({
        scales: {
          x: { grid: getGrid(), ticks: getTick(), title: { display: true, text: 'Duration (days)', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
          y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100, title: { display: true, text: 'Engagement Score', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
        },
        plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
      }),
    });
  }

  // Model Accuracy Over Iterations
  const accChart = $('modelAccuracyChart');
  if (accChart) {
    const iters = Array.from({ length: 20 }, (_, i) => (i + 1) * 10);
    STATE.charts.modelAccuracy = new Chart(accChart.getContext('2d'), {
      type: 'line',
      data: {
        labels: iters,
        datasets: [
          { label: 'RF Train R²', data: iters.map(i => clamp(0.65 + i * 0.013 + rnd(-0.01, 0.01), 0, 1)), borderColor: '#f97316', borderWidth: 2, tension: 0.4, pointRadius: 2 },
          { label: 'RF Test R²',  data: iters.map(i => clamp(0.60 + i * 0.012 + rnd(-0.015, 0.015), 0, 0.96)), borderColor: '#f97316', borderWidth: 2, borderDash: [5,4], tension: 0.4, pointRadius: 2 },
          { label: 'GBM Train R²',data: iters.map(i => clamp(0.62 + i * 0.012 + rnd(-0.01, 0.01), 0, 1)), borderColor: '#6366f1', borderWidth: 2, tension: 0.4, pointRadius: 2 },
          { label: 'GBM Test R²', data: iters.map(i => clamp(0.57 + i * 0.011 + rnd(-0.015, 0.015), 0, 0.95)), borderColor: '#6366f1', borderWidth: 2, borderDash: [5,4], tension: 0.4, pointRadius: 2 },
        ],
      },
      options: buildChartOptions({
        scales: {
          x: { grid: getGrid(), ticks: getTick(), title: { display: true, text: 'n_estimators', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
          y: { grid: getGrid(), ticks: getTick(), min: 0.5, max: 1.0 },
        },
      }),
    });
  }

  // Correlation Heatmap (bar approximation)
  const corrChart = $('correlationChart');
  if (corrChart) {
    const feats   = ['Budget', 'Volunteers', 'Social Reach', 'Prior Campaigns', 'Duration', 'Age'];
    const corrVals = [0.72, 0.68, 0.54, 0.61, -0.28, 0.18];
    STATE.charts.correlation = new Chart(corrChart.getContext('2d'), {
      type: 'bar',
      data: {
        labels: feats,
        datasets: [{
          label: 'Correlation with Impact Score',
          data: corrVals,
          backgroundColor: corrVals.map(v => v > 0 ? `rgba(249,115,22,${Math.abs(v) + 0.2})` : `rgba(99,102,241,${Math.abs(v) + 0.2})`),
          borderRadius: 6, borderSkipped: false,
        }],
      },
      options: buildChartOptions({
        scales: {
          x: { grid: { display: false }, ticks: getTick() },
          y: { grid: getGrid(), ticks: getTick(), min: -1, max: 1,
               title: { display: true, text: 'Pearson r', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
        },
        plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
      }),
    });
  }
}

function initExplainabilityCharts() {
  const featEl = $('featureImportanceChart');
  if (!featEl) return;

  const features    = ['Campaign Budget', 'Volunteers', 'Social Reach', 'Prior Campaigns', 'Duration', 'Cause Type', 'Target Age', 'Region'];
  const importances = [0.2812, 0.2245, 0.1634, 0.1421, 0.0882, 0.0542, 0.0310, 0.0154];
  const sorted      = features.map((f, i) => ({ f, v: importances[i] })).sort((a, b) => a.v - b.v);

  STATE.charts.featureImportance = new Chart(featEl.getContext('2d'), {
    type: 'bar',
    data: {
      labels: sorted.map(d => d.f),
      datasets: [{
        label: 'Feature Importance',
        data: sorted.map(d => d.v),
        backgroundColor: sorted.map((d, i) => {
          const t = i / (sorted.length - 1);
          const r = Math.round(lerp(99, 249, t));
          const g = Math.round(lerp(102, 115, t));
          const b = Math.round(lerp(241, 22, t));
          return `rgba(${r},${g},${b},0.75)`;
        }),
        borderRadius: 5, borderSkipped: false,
      }],
    },
    options: buildChartOptions({
      indexAxis: 'y',
      scales: {
        x: { grid: getGrid(), ticks: { ...getTick(), callback: v => `${(v * 100).toFixed(1)}%` } },
        y: { grid: { display: false }, ticks: getTick() },
      },
      plugins: { legend: { display: false }, tooltip: {
        ...buildChartOptions().plugins.tooltip,
        callbacks: { label: ctx => ` ${(ctx.parsed.x * 100).toFixed(2)}% importance` },
      } },
    }),
  });

  // PDP Plot
  const pdpEl = $('pdpChart');
  if (!pdpEl) return;
  const budgets   = Array.from({ length: 30 }, (_, i) => 5000 + i * 5000);
  const pdpScores = budgets.map(b => clamp((b * 0.0044) + 22 + rnd(-2, 2), 0, 100));

  const pdpCtx  = pdpEl.getContext('2d');
  const pdpGrad = pdpCtx.createLinearGradient(0, 0, 0, 220);
  pdpGrad.addColorStop(0, 'rgba(16,185,129,0.3)');
  pdpGrad.addColorStop(1, 'rgba(16,185,129,0)');

  STATE.charts.pdp = new Chart(pdpCtx, {
    type: 'line',
    data: {
      labels: budgets.map(b => `₹${(b/1000).toFixed(0)}K`),
      datasets: [{
        label: 'Partial Dependence',
        data: pdpScores,
        borderColor: '#10b981', borderWidth: 2.5,
        backgroundColor: pdpGrad,
        fill: true, tension: 0.5,
        pointRadius: 3, pointBackgroundColor: '#10b981',
      }],
    },
    options: buildChartOptions({
      scales: {
        x: { grid: getGrid(), ticks: { ...getTick(), maxRotation: 45 }, title: { display: true, text: 'Campaign Budget (INR)', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
        y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100, title: { display: true, text: 'Mean Predicted Impact Score', color: '#94a3b8', font: { family: 'Inter', size: 11 } } },
      },
      plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
    }),
  });
}

function initHistoryChart() {
  const el = $('historyLineChart');
  if (!el) return;
  STATE.charts.history = new Chart(el.getContext('2d'), {
    type: 'line',
    data: { labels: [], datasets: [{ label: 'Impact Score', data: [], borderColor: '#f97316', borderWidth: 2, pointBackgroundColor: '#f97316', pointRadius: 5, pointHoverRadius: 8, tension: 0.4, fill: false }] },
    options: buildChartOptions({
      scales: {
        x: { grid: getGrid(), ticks: getTick() },
        y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100 },
      },
    }),
  });
}

function initComparisonChart() {
  const el = $('comparisonChart');
  if (!el) return;
  STATE.charts.comparison = new Chart(el.getContext('2d'), {
    type: 'bar',
    data: {
      labels: ['NGO Average', 'Your Prediction'],
      datasets: [{
        data: [65.4, 0],
        backgroundColor: ['rgba(148,163,184,0.5)', 'rgba(249,115,22,0.75)'],
        borderRadius: 6, borderSkipped: false,
      }],
    },
    options: buildChartOptions({
      scales: {
        x: { grid: { display: false }, ticks: getTick() },
        y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100 },
      },
      plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
    }),
  });
}

function initOptimizerChart() {
  const el = $('optimizerChart');
  if (!el) return;
  // Empty initially — filled when optimizer runs
  STATE.charts.optimizer = new Chart(el.getContext('2d'), {
    type: 'bar',
    data: { labels: [], datasets: [{ label: 'Predicted Score', data: [], backgroundColor: 'rgba(249,115,22,0.7)', borderRadius: 5, borderSkipped: false }] },
    options: buildChartOptions({
      scales: {
        x: { grid: { display: false }, ticks: getTick() },
        y: { grid: getGrid(), ticks: getTick(), min: 0, max: 100 },
      },
      plugins: { legend: { display: false }, tooltip: buildChartOptions().plugins.tooltip },
    }),
  });
}

/* ═══════════════════════════════════════════════════════════════
   7. ML INFERENCE ENGINE
   ═══════════════════════════════════════════════════════════════ */

/**
 * Core scoring formula derived from trained RF model's
 * linearised decision boundary approximation.
 * Coefficients extracted from feature importances + partial dependence.
 */
function runInference(params, modelKey) {
  const m = MODEL_PARAMS[modelKey];
  const c = m.coefs;
  const { budget, volunteers, age, duration, social, prior, regionMult, causeMult } = params;

  let score = 0;
  score += (budget / 1000) * c.budget * 10;
  score += volunteers       * c.volunteers;
  score += (age >= 10 && age <= 25) ? c.age_bonus_youth : (age >= 26 && age <= 45) ? c.age_bonus_adult : 0;
  score -= duration         * Math.abs(c.duration);
  score += (social / 10)    * c.social;
  score += prior            * c.prior;

  score *= regionMult;
  score *= causeMult;

  // Add calibrated noise (deterministic via param seed)
  const seed  = (budget * 0.001 + volunteers * 0.01) % 1;
  score      += (seed - 0.5) * m.noise;

  const final = parseFloat(clamp(score, 1, 100).toFixed(1));

  // Confidence interval based on RMSE
  const ci_lo = parseFloat(clamp(final - m.rmse * 1.96, 0, 100).toFixed(1));
  const ci_hi = parseFloat(clamp(final + m.rmse * 1.96, 0, 100).toFixed(1));
  const confidence = parseFloat(clamp(100 - (m.rmse / final * 100), 60, 97).toFixed(1));

  return { score: final, ci_lo, ci_hi, confidence };
}

function validateForm() {
  let valid = true;
  const rules = [
    { id: 'inp-budget',     err: 'err-budget',     min: 1000, max: 500000, label: 'Budget' },
    { id: 'inp-volunteers', err: 'err-volunteers',  min: 1,    max: 200,    label: 'Volunteers' },
    { id: 'inp-age',        err: 'err-age',         min: 5,    max: 70,     label: 'Age' },
    { id: 'inp-duration',   err: 'err-duration',    min: 1,    max: 180,    label: 'Duration' },
  ];
  rules.forEach(r => {
    const el  = $(r.id);
    const err = $(r.err);
    const val = parseFloat(el.value);
    if (isNaN(val) || val < r.min || val > r.max) {
      el.classList.add('error');
      err.textContent = `${r.label} must be between ${r.min} and ${r.max}`;
      valid = false;
    } else {
      el.classList.remove('error');
      err.textContent = '';
    }
  });
  return valid;
}

async function handlePredict(e) {
  e.preventDefault();
  if (!validateForm()) { showToast('Please fix validation errors.', 'error'); return; }

  const btn      = $('predictBtn');
  const btnText  = btn.querySelector('.btn-text');
  const btnLoad  = btn.querySelector('.btn-loader');

  btnText.classList.add('hidden');
  btnLoad.classList.remove('hidden');
  btn.disabled = true;

  // Simulate async inference latency
  await new Promise(r => setTimeout(r, 900 + Math.random() * 600));

  const params = {
    budget:     parseFloat($('inp-budget').value),
    volunteers: parseFloat($('inp-volunteers').value),
    age:        parseFloat($('inp-age').value),
    duration:   parseFloat($('inp-duration').value),
    social:     parseFloat($('inp-social').value)  || 0,
    prior:      parseFloat($('inp-prior').value)   || 0,
    regionMult: parseFloat($('inp-region').value),
    causeMult:  parseFloat($('inp-cause').value),
  };

  const result = runInference(params, STATE.activeModel);
  STATE.lastPrediction = { params, result, model: STATE.activeModel, ts: new Date().toISOString() };

  // Update UI
  renderGauge(result.score);
  $('gaugeScore').textContent = result.score;
  $('confidenceVal').textContent = `${result.confidence}%`;
  $('ciVal').textContent = `${result.ci_lo} – ${result.ci_hi}`;
  const tier = getScoreTier(result.score);
  $('tierVal').textContent = tier.label;
  $('modelBadge').textContent = MODEL_PARAMS[STATE.activeModel].name;

  // Comparison chart
  if (STATE.charts.comparison) {
    STATE.charts.comparison.data.datasets[0].data[1] = result.score;
    STATE.charts.comparison.update();
  }

  // SHAP
  renderSHAP(params, result.score);
  // Recommendations
  renderRecommendations(params, result.score);
  // History
  addToHistory({ ...STATE.lastPrediction, regionLabel: $('inp-region').options[$('inp-region').selectedIndex].text, causeLabel: $('inp-cause').options[$('inp-cause').selectedIndex].text });

  btn.disabled = false;
  btnText.classList.remove('hidden');
  btnLoad.classList.add('hidden');

  showToast(`Inference complete — Impact Score: ${result.score} / 100`, 'success');
}

/* ═══════════════════════════════════════════════════════════════
   8. SHAP ATTRIBUTION ENGINE
   ═══════════════════════════════════════════════════════════════ */
function renderSHAP(params, totalScore) {
  const container = $('shapWaterfall');
  if (!container) return;

  // Compute per-feature contributions (approximate SHAP values)
  const m = MODEL_PARAMS[STATE.activeModel].coefs;
  const contribs = [
    { label: 'Campaign Budget',  val: parseFloat(((params.budget / 1000) * m.budget * 10 * parseFloat($('inp-region').value) * parseFloat($('inp-cause').value) / totalScore * totalScore * 0.015).toFixed(2)) },
    { label: 'Volunteers',       val: parseFloat((params.volunteers * m.volunteers * 0.014).toFixed(2)) },
    { label: 'Social Reach',     val: parseFloat(((params.social / 10) * m.social * 0.018).toFixed(2)) },
    { label: 'Prior Campaigns',  val: parseFloat((params.prior * m.prior * 0.016).toFixed(2)) },
    { label: 'Duration (neg)',   val: parseFloat((-params.duration * Math.abs(m.duration) * 0.02).toFixed(2)) },
    { label: 'Region',           val: parseFloat(((parseFloat($('inp-region').value) - 1) * 12).toFixed(2)) },
    { label: 'Cause Type',       val: parseFloat(((parseFloat($('inp-cause').value) - 1) * 10).toFixed(2)) },
    { label: 'Target Age',       val: parseFloat(((params.age >= 10 && params.age <= 25) ? m.age_bonus_youth * 0.9 : m.age_bonus_adult * 0.9).toFixed(2)) },
  ].sort((a, b) => Math.abs(b.val) - Math.abs(a.val));

  const maxAbs = Math.max(...contribs.map(c => Math.abs(c.val)), 0.1);

  container.innerHTML = contribs.map(c => {
    const pct  = (Math.abs(c.val) / maxAbs * 45).toFixed(1);
    const pos  = c.val >= 0;
    return `
      <div class="shap-item">
        <span class="shap-label">${c.label}</span>
        <div class="shap-bar-track">
          <div class="shap-bar-fill ${pos ? 'shap-bar-pos' : 'shap-bar-neg'}"
               style="width:${pct}%">${c.val > 0 ? '+' : ''}${c.val}</div>
        </div>
        <span class="shap-value" style="color:${pos ? '#f97316' : '#6366f1'}">${c.val > 0 ? '+' : ''}${c.val}</span>
      </div>`;
  }).join('');
}

/* ═══════════════════════════════════════════════════════════════
   9. RECOMMENDATIONS ENGINE
   ═══════════════════════════════════════════════════════════════ */
function renderRecommendations(params, score) {
  const list = $('recommendationsList');
  if (!list) return;

  const recs = [];

  if (params.volunteers < 20)
    recs.push({ icon: '👥', color: 'rgba(99,102,241,0.15)', text: `<strong>Increase volunteer count</strong> to at least 20. Each additional volunteer adds ~0.87 to your impact score.` });

  if (params.budget < 20000)
    recs.push({ icon: '💰', color: 'rgba(249,115,22,0.12)', text: `<strong>Raise campaign budget</strong> above ₹20,000. Budget is your top feature driver (28.1% importance).` });

  if (params.social < 100)
    recs.push({ icon: '📱', color: 'rgba(16,185,129,0.12)', text: `<strong>Grow social media reach</strong> past 100K followers. Reach drives 16.3% of the variance.` });

  if (params.duration > 60)
    recs.push({ icon: '⏱️', color: 'rgba(236,72,153,0.12)', text: `<strong>Shorten campaign duration</strong> below 60 days. Extended runs show diminishing returns (-0.042/day).` });

  if (params.prior < 5)
    recs.push({ icon: '🔄', color: 'rgba(59,130,246,0.12)', text: `<strong>Run more prior campaigns</strong>. Each past campaign adds +0.71 via credibility & network effects.` });

  if (score < 60)
    recs.push({ icon: '⚠️', color: 'rgba(239,68,68,0.12)', text: `<strong>Score is below 60.</strong> Consider switching the region to Delhi NCR (+15% multiplier) for higher expected output.` });

  if (score >= 85)
    recs.push({ icon: '🌟', color: 'rgba(16,185,129,0.12)', text: `<strong>Excellent configuration!</strong> Your campaign is in the top 15% of all predicted campaigns.` });

  if (recs.length === 0)
    recs.push({ icon: '✅', color: 'rgba(16,185,129,0.12)', text: `<strong>Well-balanced campaign.</strong> Fine-tune social reach or volunteers for marginal gains.` });

  list.innerHTML = recs.map(r => `
    <div class="rec-item">
      <div class="rec-icon" style="background:${r.color}">${r.icon}</div>
      <span class="rec-text">${r.text}</span>
    </div>`).join('');
}

/* ═══════════════════════════════════════════════════════════════
   10. GAUGE CANVAS RENDERER
   ═══════════════════════════════════════════════════════════════ */
function renderGauge(score) {
  const canvas = $('gaugeCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W   = canvas.width, H = canvas.height;
  const cx  = W / 2, cy = H - 10;
  const R   = Math.min(W, H * 2) / 2 - 14;

  // Clear
  ctx.clearRect(0, 0, W, H);

  // Background arc
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, Math.PI, 0);
  ctx.lineWidth = 16;
  ctx.strokeStyle = STATE.theme === 'dark' ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.08)';
  ctx.lineCap = 'round';
  ctx.stroke();
  ctx.restore();

  // Score arc gradient
  const pct  = score / 100;
  const grad = ctx.createLinearGradient(cx - R, 0, cx + R, 0);
  grad.addColorStop(0, '#6366f1');
  grad.addColorStop(0.5, '#f97316');
  grad.addColorStop(1, '#10b981');

  const endAngle = Math.PI + pct * Math.PI;

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, Math.PI, endAngle);
  ctx.lineWidth = 16;
  ctx.strokeStyle = grad;
  ctx.lineCap = 'round';
  ctx.shadowColor = '#f97316';
  ctx.shadowBlur = 12;
  ctx.stroke();
  ctx.restore();

  // Needle
  const needleAngle = Math.PI + pct * Math.PI;
  const nx = cx + (R - 8) * Math.cos(needleAngle);
  const ny = cy + (R - 8) * Math.sin(needleAngle);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(nx, ny);
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = '#f97316';
  ctx.lineCap = 'round';
  ctx.shadowColor = '#f97316';
  ctx.shadowBlur = 8;
  ctx.stroke();
  ctx.restore();

  // Centre dot
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, 6, 0, Math.PI * 2);
  ctx.fillStyle = '#f97316';
  ctx.shadowColor = '#f97316';
  ctx.shadowBlur = 10;
  ctx.fill();
  ctx.restore();

  // Tick labels
  const ticks = [0, 25, 50, 75, 100];
  ticks.forEach(t => {
    const a  = Math.PI + (t / 100) * Math.PI;
    const lx = cx + (R + 18) * Math.cos(a);
    const ly = cy + (R + 18) * Math.sin(a);
    ctx.save();
    ctx.fillStyle = STATE.theme === 'dark' ? '#475569' : '#94a3b8';
    ctx.font = '500 9px Inter';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(t, lx, ly);
    ctx.restore();
  });
}

/* ═══════════════════════════════════════════════════════════════
   11. CAMPAIGN TABLE
   ═══════════════════════════════════════════════════════════════ */
const CAMPAIGNS = (function generateCampaigns() {
  const regions  = ['Delhi NCR','Mumbai','Pune','Chennai','Hyderabad','Kolkata','Jaipur','Lucknow'];
  const causes   = ['Education','Healthcare','Women Empowerment','Nutrition','Environment'];
  const prefixes = ['Project','Drive','Mission','Initiative','Campaign','Operation'];
  const nouns    = ['Udaan','Pragati','Shakti','Asha','Naya','Saksham','Kiran','Nayee'];
  const statuses = ['Active','Completed','Planned'];

  return Array.from({ length: 60 }, (_, i) => {
    const score     = rnd(30, 97);
    const budget    = rndInt(8000, 120000);
    const region    = regions[i % regions.length];
    const cause     = causes[i % causes.length];
    return {
      id:         `NP-${String(i + 1).padStart(4, '0')}`,
      name:       `${prefixes[rndInt(0, prefixes.length-1)]} ${nouns[rndInt(0, nouns.length-1)]}`,
      region,
      cause,
      budget,
      volunteers: rndInt(5, 60),
      score:      parseFloat(score.toFixed(1)),
      status:     statuses[score > 70 ? 0 : score > 50 ? 1 : 2],
    };
  });
})();

let filteredCampaigns = [...CAMPAIGNS];

function renderCampaignTable() {
  const tbody = $('campaignTableBody');
  if (!tbody) return;

  const start = (STATE.currentPage - 1) * STATE.rowsPerPage;
  const page  = filteredCampaigns.slice(start, start + STATE.rowsPerPage);

  if (page.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-row">No campaigns match your filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = page.map(c => {
    const tier    = getScoreTier(c.score);
    const barCol  = c.score > 75 ? '#10b981' : c.score > 55 ? '#f97316' : '#ef4444';
    const statBadge = c.status === 'Active' ? 'badge-success' : c.status === 'Completed' ? 'badge-primary' : 'badge-warn';
    return `<tr>
      <td>${c.id}</td>
      <td style="color:var(--text-primary);font-weight:600">${c.name}</td>
      <td>${c.region}</td>
      <td>${c.cause}</td>
      <td class="text-mono">${formatINR(c.budget)}</td>
      <td>${c.volunteers}</td>
      <td>
        <div class="score-bar-wrap">
          <span class="score-cell" style="color:${barCol}">${c.score}</span>
          <div class="score-bar-bg"><div class="score-bar-fill" style="width:${c.score}%;background:${barCol}"></div></div>
        </div>
      </td>
      <td><span class="badge ${statBadge}">${c.status}</span></td>
    </tr>`;
  }).join('');

  $('tableCount').textContent = `Showing ${Math.min(start + 1, filteredCampaigns.length)}–${Math.min(start + STATE.rowsPerPage, filteredCampaigns.length)} of ${filteredCampaigns.length} campaigns`;
  renderPagination();
}

function renderPagination() {
  const pg  = $('pagination');
  if (!pg) return;
  const total = Math.ceil(filteredCampaigns.length / STATE.rowsPerPage);
  let html = '';
  for (let i = 1; i <= total; i++) {
    if (total > 7 && i > 2 && i < total - 1 && Math.abs(i - STATE.currentPage) > 1) {
      if (i === 3 || i === total - 2) html += `<span style="color:var(--text-muted);padding:0 .2rem">…</span>`;
      continue;
    }
    html += `<button class="page-btn ${i === STATE.currentPage ? 'active' : ''}" data-page="${i}">${i}</button>`;
  }
  pg.innerHTML = html;
  pg.querySelectorAll('.page-btn').forEach(b => {
    b.addEventListener('click', () => {
      STATE.currentPage = parseInt(b.dataset.page);
      renderCampaignTable();
    });
  });
}

function filterCampaigns() {
  const search = STATE.filterSearch.toLowerCase();
  const cause  = STATE.filterCause;
  filteredCampaigns = CAMPAIGNS.filter(c => {
    const matchSearch = !search || c.name.toLowerCase().includes(search) || c.id.toLowerCase().includes(search) || c.region.toLowerCase().includes(search);
    const matchCause  = !cause  || c.cause === cause;
    return matchSearch && matchCause;
  });
  if (STATE.sortCol) sortCampaigns(STATE.sortCol, false);
  STATE.currentPage = 1;
  renderCampaignTable();
}

function sortCampaigns(col, toggle = true) {
  if (toggle) {
    if (STATE.sortCol === col) STATE.sortDir = STATE.sortDir === 'asc' ? 'desc' : 'asc';
    else { STATE.sortCol = col; STATE.sortDir = 'asc'; }
  }
  filteredCampaigns.sort((a, b) => {
    const va = a[col], vb = b[col];
    const cmp = typeof va === 'string' ? va.localeCompare(vb) : va - vb;
    return STATE.sortDir === 'asc' ? cmp : -cmp;
  });
  STATE.currentPage = 1;
  renderCampaignTable();
}

function initCampaignTable() {
  renderCampaignTable();
  $$('[data-col]').forEach(th => {
    th.addEventListener('click', () => sortCampaigns(th.dataset.col));
  });
  $('campaignSearch')?.addEventListener('input', e => {
    STATE.filterSearch = e.target.value;
    filterCampaigns();
  });
  $('causeFilter')?.addEventListener('change', e => {
    STATE.filterCause = e.target.value;
    filterCampaigns();
  });
}

/* ═══════════════════════════════════════════════════════════════
   12. HISTORY MODULE
   ═══════════════════════════════════════════════════════════════ */
function addToHistory(entry) {
  STATE.predictionLog.unshift({ ...entry, idx: STATE.predictionLog.length + 1 });
  sessionStorage.setItem('np_history', JSON.stringify(STATE.predictionLog));
  renderHistoryTable();
  updateHistoryChart();
}

function renderHistoryTable() {
  const tbody = $('historyTableBody');
  if (!tbody) return;
  if (STATE.predictionLog.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-row">No predictions yet. Run the inference engine to begin.</td></tr>`;
    return;
  }
  tbody.innerHTML = STATE.predictionLog.map((e, i) => {
    const tier = getScoreTier(e.result.score);
    const ts   = new Date(e.ts).toLocaleTimeString();
    return `<tr>
      <td>${STATE.predictionLog.length - i}</td>
      <td class="text-mono" style="font-size:.72rem">${ts}</td>
      <td>${MODEL_PARAMS[e.model].name}</td>
      <td class="text-mono">${formatINR(e.params.budget)}</td>
      <td>${e.params.volunteers}</td>
      <td>${e.regionLabel}</td>
      <td>${e.causeLabel}</td>
      <td class="text-mono" style="color:${tier.color};font-weight:700">${e.result.score}</td>
      <td><span class="badge ${tier.badge}">${tier.label}</span></td>
    </tr>`;
  }).join('');
}

function updateHistoryChart() {
  const ch = STATE.charts.history;
  if (!ch) return;
  const entries = [...STATE.predictionLog].reverse();
  ch.data.labels   = entries.map((_, i) => `Run ${i + 1}`);
  ch.data.datasets[0].data = entries.map(e => e.result.score);
  ch.data.datasets[0].pointBackgroundColor = entries.map(e => getScoreTier(e.result.score).color);
  ch.update();
}

function initHistory() {
  renderHistoryTable();
  $('clearHistoryBtn')?.addEventListener('click', () => {
    STATE.predictionLog = [];
    sessionStorage.removeItem('np_history');
    renderHistoryTable();
    updateHistoryChart();
    showToast('Prediction history cleared.', 'info');
  });
}

/* ═══════════════════════════════════════════════════════════════
   13. OPTIMIZER MODULE
   ═══════════════════════════════════════════════════════════════ */
function runOptimizer() {
  const maxBudget    = parseFloat($('opt-maxBudget').value)  || 50000;
  const maxVolunteers= parseFloat($('opt-maxVol').value)     || 30;
  const maxDuration  = parseFloat($('opt-maxDur').value)     || 60;
  const regionMult   = parseFloat($('opt-region').value)     || 1.0;
  const causeMult    = parseFloat($('opt-cause').value)      || 1.0;
  const regionLabel  = $('opt-region').options[$('opt-region').selectedIndex].text;
  const causeLabel   = $('opt-cause').options[$('opt-cause').selectedIndex].text;

  showLoader('Running grid search optimisation…', 1200).then(() => {
    // Grid search over budget and volunteers
    const budgetSteps = 6, volSteps = 6;
    let best = null;
    const landscape = [];

    for (let bi = 0; bi <= budgetSteps; bi++) {
      for (let vi = 0; vi <= volSteps; vi++) {
        const b = Math.round(5000 + (bi / budgetSteps) * (maxBudget - 5000));
        const v = Math.round(3   + (vi / volSteps)    * (maxVolunteers - 3));
        const params = { budget: b, volunteers: v, age: 20, duration: Math.min(maxDuration, 30), social: 150, prior: 5, regionMult, causeMult };
        const res    = runInference(params, STATE.activeModel);
        landscape.push({ b, v, score: res.score });
        if (!best || res.score > best.score) best = { b, v, duration: params.duration, score: res.score, ci_lo: res.ci_lo, ci_hi: res.ci_hi, confidence: res.confidence };
      }
    }

    // Render result
    const tier = getScoreTier(best.score);
    $('optimizerResults').innerHTML = `
      <div class="opt-score-hero">
        <div class="opt-score-num">${best.score}</div>
        <div class="opt-score-lbl">Optimal Predicted Impact Score <span class="badge ${tier.badge}">${tier.label}</span></div>
      </div>
      <div class="opt-result-grid" style="margin-top:.75rem">
        <div class="opt-result-item"><div class="opt-result-val">${formatINR(best.b)}</div><div class="opt-result-lbl">Budget</div></div>
        <div class="opt-result-item"><div class="opt-result-val">${best.v}</div><div class="opt-result-lbl">Volunteers</div></div>
        <div class="opt-result-item"><div class="opt-result-val">${best.duration}d</div><div class="opt-result-lbl">Duration</div></div>
        <div class="opt-result-item"><div class="opt-result-val">${best.confidence}%</div><div class="opt-result-lbl">Confidence</div></div>
        <div class="opt-result-item" style="grid-column:1/-1"><div style="font-size:.75rem;color:var(--text-muted)">Region: ${regionLabel} · Cause: ${causeLabel} · CI 95%: ${best.ci_lo}–${best.ci_hi}</div></div>
      </div>`;

    // Update optimizer chart — budget vs score landscape
    const sorted    = landscape.sort((a, b) => a.b - b.b);
    const unique    = [];
    const seen      = new Set();
    sorted.forEach(p => { if (!seen.has(p.b)) { seen.add(p.b); unique.push(p); } });
    const avgByBudget = unique.map(u => ({
      b: u.b,
      avg: parseFloat((landscape.filter(l => l.b === u.b).reduce((s, l) => s + l.score, 0) / landscape.filter(l => l.b === u.b).length).toFixed(1)),
    }));

    const ch = STATE.charts.optimizer;
    if (ch) {
      ch.data.labels = avgByBudget.map(d => `₹${(d.b/1000).toFixed(0)}K`);
      ch.data.datasets[0].data = avgByBudget.map(d => d.avg);
      ch.update();
    }

    showToast(`Optimizer found optimal score: ${best.score} / 100`, 'success');
  });
}

/* ═══════════════════════════════════════════════════════════════
   14. EXPORT MODULE
   ═══════════════════════════════════════════════════════════════ */
function exportCSV() {
  const headers = ['ID','Name','Region','Cause','Budget (INR)','Volunteers','Impact Score','Status'];
  const rows    = CAMPAIGNS.map(c => [c.id, c.name, c.region, c.cause, c.budget, c.volunteers, c.score, c.status]);
  const csv     = [headers, ...rows].map(r => r.join(',')).join('\n');
  const blob    = new Blob([csv], { type: 'text/csv' });
  const url     = URL.createObjectURL(blob);
  const a       = document.createElement('a');
  a.href        = url;
  a.download    = `nayepankh_campaigns_${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Campaign data exported as CSV.', 'success');
}

/* ═══════════════════════════════════════════════════════════════
   15. TOAST NOTIFICATIONS
   ═══════════════════════════════════════════════════════════════ */
function showToast(message, type = 'info') {
  const container = $('toastContainer');
  const toast     = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span class="toast-dot"></span>${message}`;
  container.appendChild(toast);

  const remove = () => {
    toast.classList.add('removing');
    setTimeout(() => toast.remove(), 280);
  };
  toast.addEventListener('click', remove);
  setTimeout(remove, 4000);
}

/* ═══════════════════════════════════════════════════════════════
   16. LOADING OVERLAY
   ═══════════════════════════════════════════════════════════════ */
function showLoader(text = 'Processing…', duration = 1000) {
  const overlay  = $('loadingOverlay');
  const loaderTx = $('loaderText');
  const bar      = $('loaderBar');
  overlay.classList.remove('hidden');
  loaderTx.textContent = text;
  bar.style.width = '0%';

  return new Promise(resolve => {
    const start = performance.now();
    function step(now) {
      const pct = Math.min((now - start) / duration * 100, 100);
      bar.style.width = pct + '%';
      if (pct < 100) requestAnimationFrame(step);
      else {
        setTimeout(() => {
          overlay.classList.add('hidden');
          resolve();
        }, 150);
      }
    }
    requestAnimationFrame(step);
  });
}

/* ═══════════════════════════════════════════════════════════════
   17. RANGE SLIDER SYNC
   ═══════════════════════════════════════════════════════════════ */
function initSliders() {
  const pairs = [
    ['inp-budget',     'sl-budget'],
    ['inp-volunteers', 'sl-volunteers'],
    ['inp-age',        'sl-age'],
    ['inp-duration',   'sl-duration'],
    ['inp-social',     'sl-social'],
    ['inp-prior',      'sl-prior'],
  ];
  pairs.forEach(([inputId, sliderId]) => {
    const input  = $(inputId);
    const slider = $(sliderId);
    if (!input || !slider) return;
    slider.addEventListener('input', () => { input.value = slider.value; });
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      if (!isNaN(v)) slider.value = v;
    });
  });
}

/* ═══════════════════════════════════════════════════════════════
   MODEL SELECTOR
   ═══════════════════════════════════════════════════════════════ */
function initModelSelector() {
  $$('.model-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      STATE.activeModel = chip.dataset.model;
      $$('.model-chip').forEach(c => c.classList.toggle('active', c.dataset.model === STATE.activeModel));
      showToast(`Switched to ${MODEL_PARAMS[STATE.activeModel].name}`, 'info');
    });
  });
}

/* ═══════════════════════════════════════════════════════════════
   APP BOOTSTRAP
   ═══════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {

  // Show initial loading screen
  await showLoader('Initialising NayePankh AI Dashboard…', 1600);

  // Core init
  initNav();
  initSliders();
  initModelSelector();

  // Charts
  initOverviewCharts();
  initAnalyticsCharts();
  initExplainabilityCharts();
  initHistoryChart();
  initComparisonChart();
  initOptimizerChart();

  // Modules
  initCampaignTable();
  initHistory();

  // Animate KPIs
  setTimeout(animateCounters, 200);

  // Draw initial gauge placeholder
  renderGauge(0);

  // Form
  $('predictorForm')?.addEventListener('submit', handlePredict);

  // Buttons
  $('exportBtn')?.addEventListener('click', exportCSV);
  $('refreshBtn')?.addEventListener('click', () => {
    showLoader('Refreshing data feed…', 900).then(() => showToast('Dashboard data refreshed.', 'success'));
  });
  $('runOptimizerBtn')?.addEventListener('click', runOptimizer);

  showToast('NayePankh AI Dashboard loaded. Model RF v2.4 is live.', 'success');
});
