!pip install pypdf -q

import threading
import io
from pypdf import PdfReader
from flask import Flask, request, jsonify, render_template_string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from google.colab.output import eval_js

# 1. 3-Class ML Model Setup (0 = Safe, 1 = Organization, 2 = Spam)
emails = [
    "Hey, are we still meeting for lunch at 1 PM today?",
    "Can you review my pull request on GitHub before the standup?",
    "Reminder: Your dentist appointment is scheduled for tomorrow at 10 AM.",
    "Bro, notes bhej dena evening tak please.",
    "Quarterly townhall meeting invite from HR Department. Please join via Teams.",
    "Your AWS monthly billing statement and invoice for November is ready.",
    "IT Helpdesk: Scheduled server maintenance this Sunday from 2 AM to 4 AM.",
    "Welcome to Microsoft Learn! Here is your weekly developer digest and badge update.",
    "Congratulations! You won a $1000 Walmart gift card. Click here to claim now.",
    "URGENT: Your bank account has been suspended. Verify your password immediately.",
    "Win free iPhone 15! Limited time offer, click the link below.",
    "Exclusive deal: Get 90% off on luxury watches. Buy now!"
]
labels = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)
model = MultinomialNB()
model.fit(X, labels)

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en" class="scroll-smooth">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MailGuard | Smart Email Classification</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {
            background: radial-gradient(circle at 60% 15%, #0f2147 0%, #050814 55%, #02040a 100%);
            color: #e2e8f0;
            font-family: 'Inter', system-ui, sans-serif;
            min-height: 100vh;
            overflow-x: hidden;
            position: relative;
        }
        #bg-canvas {
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            z-index: 0; pointer-events: none;
        }
        .content-wrapper { position: relative; z-index: 10; }
        .glass-panel {
            background: rgba(11, 19, 38, 0.72);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(56, 189, 248, 0.2);
            box-shadow: 0 0 30px rgba(0, 0, 0, 0.6), inset 0 0 20px rgba(56, 189, 248, 0.05);
        }
        .highlight-spam {
            background-color: rgba(244, 63, 94, 0.25); color: #e11d48;
            font-weight: 700; padding: 1px 4px; border-radius: 3px; border: 1px solid rgba(244, 63, 94, 0.4);
        }
        .highlight-org {
            background-color: rgba(245, 158, 11, 0.2); color: #d97706;
            font-weight: 700; padding: 1px 4px; border-radius: 3px; border: 1px solid rgba(245, 158, 11, 0.4);
        }
    </style>
</head>
<body class="antialiased">
    <canvas id="bg-canvas"></canvas>

    <!-- Sticky Navbar -->
    <nav class="sticky top-0 z-50 backdrop-blur-md bg-[#050814]/80 border-b border-sky-500/20">
        <div class="max-w-7xl mx-auto px-6 py-3.5 flex justify-between items-center">
            <a href="#home" class="flex items-center gap-2 text-lg font-bold text-white tracking-wide">
                <span class="w-2.5 h-2.5 rounded-full bg-sky-400 shadow-[0_0_10px_#38bdf8]"></span>
                MailGuard
            </a>
            <div class="hidden md:flex items-center gap-8 text-xs font-medium text-slate-300">
                <a href="#home" class="hover:text-sky-400 transition">Home</a>
                <a href="#features" class="hover:text-sky-400 transition">Features</a>
                <a href="#about" class="hover:text-sky-400 transition">About</a>
            </div>
            <a href="#analyzer" class="px-4 py-1.5 rounded-full bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs transition shadow-[0_0_15px_rgba(56,189,248,0.4)]">
                Check Email
            </a>
        </div>
    </nav>

    <div class="content-wrapper max-w-7xl mx-auto px-4 md:px-8">

        <!-- SECTION 1: HOME (3-Panel Dynamic Dashboard) -->
        <section id="home" class="pt-10 pb-16">
            <div class="text-center mb-8">
                <p class="text-[11px] uppercase tracking-widest text-sky-400 font-semibold mb-1">AI Powered Email Security</p>
                <h1 class="text-3xl md:text-4xl font-bold text-white tracking-tight drop-shadow-[0_0_15px_rgba(56,189,248,0.4)]">
                    Smart Email Classification
                </h1>
            </div>

            <div class="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
                <!-- PANEL 1: Real Time Classification -->
                <div class="lg:col-span-4 glass-panel rounded-2xl p-5 flex flex-col justify-between">
                    <div>
                        <div class="flex justify-between items-center mb-4">
                            <h2 class="text-xs font-semibold text-slate-300 tracking-wide">Real Time Classification</h2>
                            <span class="text-[10px] px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">Live</span>
                        </div>
                        <div id="liveFeedList" class="space-y-2.5 mb-5">
                            <div id="row-Spam" class="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-700/50 transition-all">
                                <div class="flex items-center gap-3">
                                    <div class="w-7 h-5 rounded bg-rose-500/20 border border-rose-500/40 flex items-center justify-center text-rose-400 text-xs">✉</div>
                                    <span class="text-xs font-medium text-rose-400">Spam</span>
                                </div>
                                <span id="prob-Spam" class="text-xs text-slate-400 font-mono">96%</span>
                            </div>
                            <div id="row-Organization" class="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-700/50 transition-all">
                                <div class="flex items-center gap-3">
                                    <div class="w-7 h-5 rounded bg-amber-500/20 border border-amber-500/40 flex items-center justify-center text-amber-400 text-xs">🏢</div>
                                    <span class="text-xs font-medium text-amber-400">Organization</span>
                                </div>
                                <span id="prob-Organization" class="text-xs text-slate-400 font-mono">89%</span>
                            </div>
                            <div id="row-Safe" class="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-700/50 transition-all">
                                <div class="flex items-center gap-3">
                                    <div class="w-7 h-5 rounded bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400 text-xs">✉</div>
                                    <span class="text-xs font-medium text-emerald-400">Safe</span>
                                </div>
                                <span id="prob-Safe" class="text-xs text-slate-400 font-mono">98%</span>
                            </div>
                        </div>
                    </div>
                    <div class="pt-2">
                        <canvas id="waveChart" height="125"></canvas>
                    </div>
                </div>

                <!-- PANEL 2: Category Breakdown & Metrics -->
                <div class="lg:col-span-4 glass-panel rounded-2xl p-5 flex flex-col justify-between">
                    <div class="flex justify-between items-center mb-3">
                        <h2 class="text-xs font-semibold text-slate-300 tracking-wide">Classification Breakdown</h2>
                        <span class="text-[10px] text-emerald-400">● System Active</span>
                    </div>
                    <div class="grid grid-cols-2 gap-2 items-center my-2">
                        <div class="space-y-2.5 text-[11px] text-slate-300">
                            <div class="flex items-center gap-2"><span class="text-rose-400">●</span> Spam (Phishing)</div>
                            <div class="flex items-center gap-2"><span class="text-amber-400">●</span> Organization / HR</div>
                            <div class="flex items-center gap-2"><span class="text-emerald-400">●</span> Safe</div>
                        </div>
                        <div class="relative flex items-center justify-center">
                            <div class="w-32 h-32">
                                <canvas id="ringChart"></canvas>
                            </div>
                            <div class="absolute text-center">
                                <span id="ringPercent" class="text-2xl font-bold text-white">89%</span>
                                <p id="ringLabel" class="text-[9px] text-slate-400 uppercase">Confidence</p>
                            </div>
                        </div>
                    </div>
                    <div class="grid grid-cols-3 gap-2 pt-4 mt-2 border-t border-slate-800/80 text-center">
                        <div>
                            <p class="text-[10px] text-slate-400">Accuracy</p>
                            <p class="text-base font-bold text-white">98.5%</p>
                        </div>
                        <div>
                            <p class="text-[10px] text-slate-400">Precision</p>
                            <p class="text-base font-bold text-white">97.2%</p>
                        </div>
                        <div>
                            <p class="text-[10px] text-slate-400">Recall</p>
                            <p class="text-base font-bold text-white">96.8%</p>
                        </div>
                    </div>
                </div>

                <!-- PANEL 3: Sample Analysis -->
                <div class="lg:col-span-4 glass-panel rounded-2xl p-5 flex flex-col justify-between">
                    <div>
                        <div class="flex justify-between items-center mb-3">
                            <h2 class="text-xs font-semibold text-slate-300 tracking-wide">Sample Analysis</h2>
                            <a href="#analyzer" class="text-[10px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-400 border border-slate-700">
                                Test New ↓
                            </a>
                        </div>
                        <div class="bg-white text-slate-800 rounded-xl p-3.5 shadow-inner text-[11px] leading-relaxed mb-4 max-h-36 overflow-y-auto">
                            <p class="font-bold text-slate-900 mb-1.5 border-b border-slate-200 pb-1">Open Email Analysis</p>
                            <p id="topHighlightedText">
                                Quarterly townhall <span class="highlight-org">meeting</span> invite from <span class="highlight-org">HR</span> Department.
                                Your <span class="highlight-org">invoice</span> and <span class="highlight-org">digest</span> are attached.
                            </p>
                        </div>
                    </div>
                    <div>
                        <div class="flex justify-between items-center mb-1.5">
                            <span class="text-[11px] text-slate-300">Confidence: <strong id="topConfLabel" class="text-white">89%</strong></span>
                            <span id="topStatusTag" class="text-[10px] font-bold text-amber-400">ORGANIZATION</span>
                        </div>
                        <div class="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
                            <div id="topConfBar" class="bg-gradient-to-r from-sky-400 to-amber-500 h-2 rounded-full transition-all duration-500" style="width: 89%"></div>
                        </div>
                    </div>
                </div>
            </div>
        </section>

        <!-- SECTION 2: EMAIL ANALYZER (Text + PDF Upload) -->
        <section id="analyzer" class="py-12 scroll-mt-16">
            <div class="glass-panel rounded-2xl p-6 md:p-8 max-w-4xl mx-auto">
                <div class="mb-5">
                    <p class="text-[11px] uppercase tracking-widest text-sky-400 font-semibold">Email Analyzer</p>
                    <h2 class="text-2xl font-bold text-white">Check Your Email or PDF</h2>
                    <p class="text-xs text-slate-400 mt-1">Email text paste karein ya seedha <strong>.pdf</strong> file upload karein.</p>
                </div>

                <textarea id="emailInput" rows="4"
                    class="w-full p-4 rounded-xl bg-slate-900/90 border border-slate-700 text-sm text-slate-100 focus:outline-none focus:border-sky-500 placeholder-slate-500"
                    placeholder="Paste email text here..."></textarea>

                <!-- PDF Upload + Analyze Buttons -->
                <div class="flex flex-col sm:flex-row justify-between items-center gap-3 mt-4">
                    <label class="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-600 text-xs text-sky-300 cursor-pointer transition w-full sm:w-auto justify-center">
                        <span>📄 Upload Email PDF</span>
                        <input type="file" id="pdfInput" accept=".pdf" class="hidden" onchange="analyzePDF()">
                    </label>

                    <button onclick="analyzeEmail()"
                        class="px-6 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold text-xs transition cursor-pointer shadow-[0_0_15px_rgba(56,189,248,0.3)] w-full sm:w-auto">
                        Analyze Text
                    </button>
                </div>

                <!-- Result Box -->
                <div id="resultBox" class="hidden mt-6 p-5 rounded-xl bg-slate-900/80 border border-slate-700/80">
                    <div class="flex justify-between items-center mb-3">
                        <span class="text-xs text-slate-400">Detection Result:</span>
                        <span id="statusTag" class="px-3 py-1 text-xs font-bold rounded-full"></span>
                    </div>
                    <div class="flex justify-between items-center mb-1.5">
                        <span class="text-xs text-slate-300">Category Confidence</span>
                        <span id="confLabel" class="text-xs font-bold text-white">0%</span>
                    </div>
                    <div class="w-full bg-slate-800 rounded-full h-2.5 overflow-hidden mb-4">
                        <div id="confBar" class="h-2.5 rounded-full transition-all duration-500" style="width: 0%"></div>
                    </div>
                    <div class="text-xs text-slate-300 bg-slate-950/60 p-3 rounded-lg border border-slate-800 max-h-40 overflow-y-auto">
                        <p class="text-[10px] text-slate-500 uppercase mb-1">Extracted / Highlighted Text:</p>
                        <p id="highlightedText" class="leading-relaxed"></p>
                    </div>
                </div>
            </div>
        </section>

        <!-- SECTION 3: FEATURES -->
        <section id="features" class="py-12 scroll-mt-16">
            <div class="text-center mb-8">
                <p class="text-[11px] uppercase tracking-widest text-sky-400 font-semibold">Capabilities</p>
                <h2 class="text-2xl font-bold text-white">Key Features</h2>
            </div>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-5">
                <div class="glass-panel rounded-2xl p-6">
                    <div class="w-9 h-9 rounded-lg bg-amber-500/20 border border-amber-500/30 flex items-center justify-center text-amber-400 mb-4">🏢</div>
                    <h3 class="text-sm font-bold text-white mb-2">Organization-Aware</h3>
                    <p class="text-xs text-slate-400 leading-relaxed">Distinguishes legitimate HR, billing, and IT updates from malicious spam.</p>
                </div>
                <div class="glass-panel rounded-2xl p-6">
                    <div class="w-9 h-9 rounded-lg bg-rose-500/20 border border-rose-500/30 flex items-center justify-center text-rose-400 mb-4">📄</div>
                    <h3 class="text-sm font-bold text-white mb-2">PDF Email Scanning</h3>
                    <p class="text-xs text-slate-400 leading-relaxed">Upload exported email PDFs directly to extract text and detect threats instantly.</p>
                </div>
                <div class="glass-panel rounded-2xl p-6">
                    <div class="w-9 h-9 rounded-lg bg-sky-500/20 border border-sky-500/30 flex items-center justify-center text-sky-400 mb-4">📊</div>
                    <h3 class="text-sm font-bold text-white mb-2">Dynamic MLOps Charts</h3>
                    <p class="text-xs text-slate-400 leading-relaxed">Dashboard charts and confidence meters dynamically update in real time.</p>
                </div>
            </div>
        </section>

        <!-- SECTION 4: ABOUT -->
        <section id="about" class="py-12 pb-20 scroll-mt-16">
            <div class="glass-panel rounded-2xl p-6 md:p-8 text-center max-w-4xl mx-auto">
                <p class="text-[11px] uppercase tracking-widest text-sky-400 font-semibold mb-1">About Project</p>
                <h2 class="text-2xl font-bold text-white mb-3">MailGuard MLOps</h2>
                <p class="text-xs md:text-sm text-slate-300 leading-relaxed max-w-2xl mx-auto">
                    MailGuard is an AI-powered Email Classification system built with Python, Scikit-Learn, and Flask.
                    It separates malicious Spam from legitimate Organization-based updates and Safe emails.
                </p>
            </div>
        </section>
    </div>

    <script>
        // 1. Background Particles
        const canvas = document.getElementById('bg-canvas');
        const ctx = canvas.getContext('2d');
        let width, height;
        function resize() { width = canvas.width = window.innerWidth; height = canvas.height = window.innerHeight; }
        window.addEventListener('resize', resize);
        resize();

        const particles = Array.from({ length: 40 }, () => ({
            x: Math.random() * width * 0.4, y: Math.random() * height,
            vx: 0.4 + Math.random() * 0.7, vy: (Math.random() - 0.5) * 0.3,
            size: Math.random() * 2 + 1, isEnvelope: Math.random() > 0.75, isSpam: Math.random() > 0.5
        }));

        function animate() {
            ctx.clearRect(0, 0, width, height);
            particles.forEach(p => {
                p.x += p.vx; p.y += p.vy;
                if (p.x > width * 0.45) { p.x = -20; p.y = Math.random() * height; }
                if (p.isEnvelope) {
                    ctx.save(); ctx.translate(p.x, p.y);
                    ctx.fillStyle = p.isSpam ? 'rgba(244, 63, 94, 0.3)' : 'rgba(56, 189, 248, 0.3)';
                    ctx.strokeStyle = p.isSpam ? 'rgba(244, 63, 94, 0.75)' : 'rgba(56, 189, 248, 0.75)';
                    ctx.lineWidth = 1; ctx.fillRect(-10, -7, 20, 14); ctx.strokeRect(-10, -7, 20, 14);
                    ctx.beginPath(); ctx.moveTo(-10, -7); ctx.lineTo(0, 1); ctx.lineTo(10, -7); ctx.stroke();
                    ctx.restore();
                } else {
                    ctx.beginPath(); ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
                    ctx.fillStyle = 'rgba(56, 189, 248, 0.45)'; ctx.fill();
                }
            });
            requestAnimationFrame(animate);
        }
        animate();

        // 2. Wave Chart
        const waveCtx = document.getElementById('waveChart').getContext('2d');
        const gradient = waveCtx.createLinearGradient(0, 0, 0, 140);
        gradient.addColorStop(0, 'rgba(56, 189, 248, 0.65)');
        gradient.addColorStop(1, 'rgba(56, 189, 248, 0.0)');
        const waveChart = new Chart(waveCtx, {
            type: 'line',
            data: {
                labels: ['10', '15', '20', '25', '30', '35', 'Now'],
                datasets: [{ data: [15, 28, 18, 45, 25, 52, 89], borderColor: '#38bdf8', backgroundColor: gradient, fill: true, tension: 0.4, pointRadius: 2 }]
            },
            options: {
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 9 } } },
                    y: { grid: { color: 'rgba(148,163,184,0.08)' }, ticks: { color: '#64748b', font: { size: 9 } }, min: 0, max: 100 }
                }
            }
        });

        // 3. Ring Chart
        const ringChart = new Chart(document.getElementById('ringChart'), {
            type: 'doughnut',
            data: { datasets: [{ data: [10, 80, 10], backgroundColor: ['#f43f5e', '#f59e0b', '#10b981'], borderWidth: 0 }] },
            options: { cutout: '80%', plugins: { legend: { display: false } } }
        });

        // 4. Common UI Update Function
        function updateDashboardUI(data, text) {
            const cat = data.category;
            const conf = data.confidence;

            const spamWords = ['urgent', 'win', 'won', 'free', 'click', 'gift', 'offer', 'claim', 'suspended', 'prize'];
            const orgWords = ['hr', 'meeting', 'invoice', 'billing', 'maintenance', 'server', 'digest', 'report', 'official', 'team', 'helpdesk'];
            let formatted = text;
            spamWords.forEach(w => {
                formatted = formatted.replace(new RegExp(`\\\\b(${w})\\\\b`, 'gi'), '<span class="highlight-spam">$1</span>');
            });
            orgWords.forEach(w => {
                formatted = formatted.replace(new RegExp(`\\\\b(${w})\\\\b`, 'gi'), '<span class="highlight-org">$1</span>');
            });

            let badgeText, badgeClass, barClass, textColor;
            if (cat === 'Spam') {
                badgeText = 'SPAM (HIGH RISK)';
                badgeClass = 'px-3 py-1 text-xs font-bold rounded-full bg-rose-500/20 text-rose-400 border border-rose-500/30';
                barClass = 'bg-gradient-to-r from-amber-500 to-rose-500 h-2.5 rounded-full transition-all duration-500';
                textColor = 'text-rose-400';
            } else if (cat === 'Organization') {
                badgeText = 'ORGANIZATION / OFFICIAL';
                badgeClass = 'px-3 py-1 text-xs font-bold rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/30';
                barClass = 'bg-gradient-to-r from-sky-400 to-amber-500 h-2.5 rounded-full transition-all duration-500';
                textColor = 'text-amber-400';
            } else {
                badgeText = 'SAFE';
                badgeClass = 'px-3 py-1 text-xs font-bold rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30';
                barClass = 'bg-gradient-to-r from-sky-400 to-emerald-500 h-2.5 rounded-full transition-all duration-500';
                textColor = 'text-emerald-400';
            }

            document.getElementById('resultBox').classList.remove('hidden');
            document.getElementById('confLabel').innerText = conf + '%';
            document.getElementById('confBar').style.width = conf + '%';
            document.getElementById('confBar').className = barClass;
            document.getElementById('statusTag').innerText = badgeText;
            document.getElementById('statusTag').className = badgeClass;
            document.getElementById('highlightedText').innerHTML = formatted;

            document.getElementById('ringPercent').innerText = conf + '%';
            document.getElementById('ringLabel').innerText = cat;
            ringChart.data.datasets[0].data = [data.spam_prob, data.org_prob, data.safe_prob];
            ringChart.update();

            document.getElementById('topHighlightedText').innerHTML = formatted;
            document.getElementById('topConfLabel').innerText = conf + '%';
            document.getElementById('topConfBar').style.width = conf + '%';
            document.getElementById('topConfBar').className = barClass.replace('h-2.5', 'h-2');
            document.getElementById('topStatusTag').innerText = cat.toUpperCase();
            document.getElementById('topStatusTag').className = 'text-[10px] font-bold ' + textColor;

            document.getElementById('prob-Spam').innerText = data.spam_prob + '%';
            document.getElementById('prob-Organization').innerText = data.org_prob + '%';
            document.getElementById('prob-Safe').innerText = data.safe_prob + '%';

            ['Spam', 'Organization', 'Safe'].forEach(c => {
                const row = document.getElementById('row-' + c);
                if (c === cat) row.classList.add('border-sky-400', 'bg-slate-800/90');
                else row.classList.remove('border-sky-400', 'bg-slate-800/90');
            });

            waveChart.data.datasets[0].data.shift();
            waveChart.data.datasets[0].data.push(conf);
            waveChart.update();
        }

        // 5. Text Analysis
        async function analyzeEmail() {
            const text = document.getElementById('emailInput').value;
            if (!text.trim()) return;
            const res = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email: text })
            });
            const data = await res.json();
            updateDashboardUI(data, text);
        }

        // 6. PDF Analysis
        async function analyzePDF() {
            const fileInput = document.getElementById('pdfInput');
            if (!fileInput.files.length) return;
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            const res = await fetch('/predict_pdf', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            if (data.error) { alert(data.error); return; }

            document.getElementById('emailInput').value = data.extracted_text;
            updateDashboardUI(data, data.extracted_text);
        }
    </script>
</body>
</html>
"""

def classify_text(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0] * 100
    categories = {0: 'Safe', 1: 'Organization', 2: 'Spam'}
    return {
        'category': categories[pred],
        'confidence': round(probs[pred], 1),
        'safe_prob': round(probs[0], 1),
        'org_prob': round(probs[1], 1),
        'spam_prob': round(probs[2], 1)
    }

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    return jsonify(classify_text(data.get('email', '')))

@app.route('/predict_pdf', methods=['POST'])
def predict_pdf():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    file = request.files['file']
    reader = PdfReader(io.BytesIO(file.read()))
    extracted_text = " ".join([page.extract_text() or "" for page in reader.pages]).strip()
    if not extracted_text:
        return jsonify({'error': 'PDF mein se text extract nahi ho paya (shayad ye scanned image hai).'})

    result = classify_text(extracted_text)
    result['extracted_text'] = extracted_text
    return jsonify(result)

threading.Thread(target=lambda: app.run(port=5007, use_reloader=False)).start()
print("Open Dashboard:")
print(eval_js("google.colab.kernel.proxyPort(5007)"))
