/* ─── SafeNet AI – Frontend JS ──────────────────────────────────────── */

const EXAMPLES = {
  bullying: "You're such a worthless loser, nobody wants you around. You should just disappear. Everyone in school hates you and laughs at you behind your back.",
  depression: "I haven't left my room in 5 days. I don't see the point of anything anymore. Everything feels gray and heavy. I'm so tired of pretending to be okay.",
  normal: "Had an amazing weekend with friends! We went hiking and the views were absolutely breathtaking. Can't wait to do it again next month!"
};

// ─── Page Navigation ────────────────────────────────────────────────────
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById('page-' + name).classList.add('active');
  document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
  const map = { home: 0, analyze: 1, about: 2 };
  const links = document.querySelectorAll('.nav-link');
  if (links[map[name]]) links[map[name]].classList.add('active');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function scrollToStats() {
  document.getElementById('features').scrollIntoView({ behavior: 'smooth' });
}

// ─── Character Counter ───────────────────────────────────────────────────
function updateCount(el) {
  document.getElementById('char-count').textContent = el.value.length + ' / 500';
}

// ─── Example Texts ───────────────────────────────────────────────────────
function fillExample(type) {
  const ta = document.getElementById('input-text');
  ta.value = EXAMPLES[type];
  updateCount(ta);
  ta.focus();
}

// ─── Main Analysis Function ──────────────────────────────────────────────
async function analyzeText() {
  const text = document.getElementById('input-text').value.trim();
  if (!text) {
    shakeInput();
    return;
  }
  setLoading(true);
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await response.json();
    if (data.error) throw new Error(data.error);
    showResults(data);
  } catch (err) {
    console.error(err);
    alert('Error connecting to server. Make sure Flask is running.');
  } finally {
    setLoading(false);
  }
}

function setLoading(on) {
  const btn = document.getElementById('analyze-btn');
  const spinner = document.getElementById('spinner');
  const btnText = btn.querySelector('.btn-text');
  if (on) {
    btn.disabled = true;
    spinner.classList.remove('hidden');
    btnText.textContent = 'Analyzing...';
  } else {
    btn.disabled = false;
    spinner.classList.add('hidden');
    btnText.textContent = 'Analyze Text';
  }
}

function shakeInput() {
  const ta = document.getElementById('input-text');
  ta.style.outline = '1px solid #E24B4A';
  ta.style.animation = 'shake 0.4s ease';
  setTimeout(() => { ta.style.outline = ''; ta.style.animation = ''; }, 600);
  ta.focus();
}

// ─── Display Results ─────────────────────────────────────────────────────
function showResults(data) {
  document.getElementById('results-placeholder').classList.add('hidden');
  document.getElementById('results-content').classList.remove('hidden');

  // Bullying section
  const bullyResult = data.bullying;
  const bullyVerdict = document.getElementById('bully-verdict');
  bullyVerdict.textContent = bullyResult.label;
  bullyVerdict.className = 'result-verdict ' + getLabelClass(bullyResult.label, 'bullying');
  renderBars('bully-bars', bullyResult.probabilities, 'bullying');

  // Depression section
  const depResult = data.depression;
  const depVerdict = document.getElementById('dep-verdict');
  depVerdict.textContent = depResult.label;
  depVerdict.className = 'result-verdict ' + getLabelClass(depResult.label, 'depression');
  renderBars('dep-bars', depResult.probabilities, 'depression');

  // Overall risk
  const risk = data.risk_level;
  renderRisk(risk, data.risk_message);

  // Badge
  const badge = document.getElementById('result-badge');
  badge.textContent = risk.toUpperCase();
  badge.className = 'result-badge badge-' + risk.toLowerCase().replace(' ', '');
  badge.classList.remove('hidden');

  // Advice
  renderAdvice(data.advice, risk);
}

function getLabelClass(label, type) {
  const l = label.toLowerCase();
  if (type === 'bullying') {
    if (l === 'not bullying' || l === 'not_bullying') return 'verdict-safe';
    if (l.includes('religion') || l.includes('gender') || l.includes('age')) return 'verdict-warning';
    return 'verdict-danger';
  }
  if (type === 'depression') {
    if (l === 'not depressed' || l === 'no depression') return 'verdict-safe';
    return 'verdict-danger';
  }
  return '';
}

const BAR_COLORS = {
  'not bullying': 'bar-teal', 'not_bullying': 'bar-teal',
  'not depressed': 'bar-teal', 'no depression': 'bar-teal',
  'religion': 'bar-amber', 'age': 'bar-amber', 'gender': 'bar-amber',
  'ethnicity': 'bar-red', 'cyberbullying': 'bar-red',
  'depression': 'bar-red', 'depressed': 'bar-red',
};

function renderBars(containerId, probs, type) {
  const container = document.getElementById(containerId);
  container.innerHTML = '';
  Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .forEach(([label, prob]) => {
      const pct = Math.round(prob * 100);
      const colorClass = BAR_COLORS[label.toLowerCase()] || 'bar-gray';
      const row = document.createElement('div');
      row.className = 'conf-bar-row';
      row.innerHTML = `
        <div class="conf-bar-label">
          <span>${formatLabel(label)}</span>
          <span>${pct}%</span>
        </div>
        <div class="conf-bar-bg">
          <div class="conf-bar-fill ${colorClass}" style="width: 0%" data-target="${pct}%"></div>
        </div>
      `;
      container.appendChild(row);
    });
  // Animate bars
  setTimeout(() => {
    container.querySelectorAll('.conf-bar-fill').forEach(bar => {
      bar.style.width = bar.dataset.target;
    });
  }, 80);
}

function formatLabel(label) {
  return label.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function renderRisk(risk, message) {
  const fill = document.getElementById('risk-fill');
  const msg = document.getElementById('risk-message');
  const pctMap = { 'low': 15, 'moderate': 50, 'high': 85 };
  const colorMap = { 'low': '#1D9E75', 'moderate': '#EF9F27', 'high': '#E24B4A' };
  const r = risk.toLowerCase();
  setTimeout(() => {
    fill.style.width = (pctMap[r] || 15) + '%';
    fill.style.background = colorMap[r] || '#1D9E75';
  }, 150);
  msg.textContent = message || '';
}

function renderAdvice(advice, risk) {
  const box = document.getElementById('advice-box');
  const classMap = { 'low': 'advice-safe', 'moderate': 'advice-warning', 'high': 'advice-danger' };
  box.className = 'advice-box ' + (classMap[risk.toLowerCase()] || 'advice-safe');
  box.textContent = advice || '';
}

// ─── Shake Animation ──────────────────────────────────────────────────────
const shakeStyle = document.createElement('style');
shakeStyle.textContent = `
@keyframes shake {
  0%, 100% { transform: translateX(0); }
  20% { transform: translateX(-6px); }
  40% { transform: translateX(6px); }
  60% { transform: translateX(-4px); }
  80% { transform: translateX(4px); }
}`;
document.head.appendChild(shakeStyle);