"""Professional HTML/CSS components for the Gradio dashboard UI."""

from __future__ import annotations

from typing import Dict, Optional

# Dark technical dashboard theme — targets Gradio 6 component structure
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --dds-bg: #070b14;
    --dds-surface: rgba(15, 23, 42, 0.92);
    --dds-border: rgba(56, 189, 248, 0.22);
    --dds-cyan: #22d3ee;
    --dds-green: #4ade80;
    --dds-red: #f87171;
    --dds-amber: #fbbf24;
    --dds-muted: #64748b;
    --dds-text: #e2e8f0;
}

.gradio-container {
    background:
        radial-gradient(ellipse 80% 50% at 50% -20%, rgba(6, 182, 212, 0.18), transparent),
        radial-gradient(ellipse 60% 40% at 100% 100%, rgba(34, 197, 94, 0.06), transparent),
        linear-gradient(165deg, #070b14 0%, #0f172a 45%, #0a1020 100%) !important;
    font-family: 'Inter', sans-serif !important;
    max-width: 1320px !important;
    margin: auto !important;
    padding: 24px 20px 40px !important;
}

.gradio-container::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.03) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
}

footer, .built-with { display: none !important; }

h1, h2, h3, h4, h5, .prose h1, .prose h2 {
    font-family: 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--dds-text) !important;
}

.prose p, label, .label-wrap span {
    color: #94a3b8 !important;
}

/* Tabs */
.tab-nav {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(51, 65, 85, 0.5) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    gap: 6px !important;
    margin-bottom: 20px !important;
}

.tab-nav button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border-radius: 10px !important;
    border: 1px solid transparent !important;
    color: #94a3b8 !important;
    padding: 10px 18px !important;
    transition: all 0.2s ease !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.25), rgba(34, 211, 238, 0.12)) !important;
    border-color: rgba(34, 211, 238, 0.45) !important;
    color: #e0f2fe !important;
    box-shadow: 0 0 20px rgba(34, 211, 238, 0.15) !important;
}

.tabitem {
    border: none !important;
    background: transparent !important;
}

/* Blocks / panels */
.block, .form {
    background: var(--dds-surface) !important;
    border: 1px solid rgba(51, 65, 85, 0.55) !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.25) !important;
}

.feed-monitor .block,
.feed-monitor .form {
    border-color: var(--dds-border) !important;
    box-shadow: 0 0 32px rgba(34, 211, 238, 0.06) !important;
}

.analytics-panel .block {
    background: rgba(10, 18, 32, 0.95) !important;
    border-color: rgba(74, 222, 128, 0.2) !important;
}

/* Buttons */
button.primary, .primary {
    background: linear-gradient(135deg, #0891b2 0%, #06b6d4 50%, #22d3ee 100%) !important;
    border: 1px solid rgba(34, 211, 238, 0.5) !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 16px rgba(6, 182, 212, 0.35) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 24px rgba(6, 182, 212, 0.45) !important;
}

/* Images / webcam */
.image-container, .webcam-container, .video-container {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
}

.feed-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.12em !important;
    color: var(--dds-cyan) !important;
    margin-bottom: 8px !important;
}

/* Checkbox row */
.controls-bar {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(51, 65, 85, 0.5) !important;
    border-radius: 12px !important;
    padding: 12px 18px !important;
    margin-bottom: 16px !important;
}

/* Section headers inside tabs */
.tab-section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--dds-muted);
    margin: 0 0 14px 0;
    padding-left: 2px;
}

.tab-section-title span {
    color: var(--dds-cyan);
}

/* Custom header */
.tech-header {
    position: relative;
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.14) 0%, rgba(34, 197, 94, 0.07) 50%, rgba(15, 23, 42, 0.4) 100%);
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 18px;
    padding: 28px 32px 24px;
    margin-bottom: 22px;
    box-shadow: 0 8px 48px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    overflow: hidden;
}

.tech-header::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, var(--dds-cyan), var(--dds-green), transparent);
}

.tech-header h1 {
    color: #f0f9ff !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    margin: 0 0 6px 0 !important;
    display: flex;
    align-items: center;
    gap: 12px;
}

.tech-header .logo-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 42px;
    height: 42px;
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.3), rgba(34, 211, 238, 0.1));
    border: 1px solid rgba(34, 211, 238, 0.4);
    border-radius: 10px;
    font-size: 1.2rem;
}

.tech-header .subtitle {
    color: #94a3b8;
    font-size: 0.92rem;
    margin: 0 0 4px 0;
    max-width: 640px;
}

.system-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid rgba(51, 65, 85, 0.45);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--dds-muted);
}

.system-strip .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--dds-green);
    box-shadow: 0 0 10px var(--dds-green);
    animation: blink 2s ease-in-out infinite;
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.system-strip .live { color: var(--dds-green); font-weight: 600; }

.tech-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}

.tech-badge {
    background: rgba(8, 15, 28, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 8px;
    padding: 5px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #67e8f9;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.tech-badge.green { color: #4ade80; border-color: rgba(74, 222, 128, 0.35); }
.tech-badge.amber { color: #fbbf24; border-color: rgba(251, 191, 36, 0.35); }
.tech-badge.red { color: #fca5a5; border-color: rgba(248, 113, 113, 0.35); }

.metrics-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 18px 0 20px 0;
}

@media (max-width: 720px) {
    .metrics-row { grid-template-columns: repeat(2, 1fr); }
}

.metric-card {
    background: rgba(8, 15, 28, 0.75);
    border: 1px solid rgba(51, 65, 85, 0.55);
    border-radius: 12px;
    padding: 14px 12px;
    text-align: center;
    transition: border-color 0.2s ease;
}

.metric-card:hover {
    border-color: rgba(34, 211, 238, 0.35);
}

.metric-card .value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 700;
    color: #22d3ee;
    line-height: 1.2;
}

.metric-card .label {
    font-size: 0.65rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-top: 6px;
}

.pipeline-box {
    background: rgba(8, 15, 28, 0.6);
    border: 1px dashed rgba(100, 116, 139, 0.45);
    border-radius: 12px;
    padding: 14px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #94a3b8;
    text-align: center;
    line-height: 1.8;
}

.pipeline-box span { color: #38bdf8; font-weight: 600; }
.pipeline-box .arrow { color: #475569; margin: 0 6px; }

/* Detection panel */
.status-panel {
    background: rgba(8, 15, 28, 0.88);
    border-radius: 14px;
    padding: 20px 22px;
    border-left: 4px solid var(--accent, #22d3ee);
    margin: 4px 0;
}

.status-panel.alert {
    --accent: #ef4444;
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.35), rgba(15, 23, 42, 0.9));
    border: 1px solid rgba(239, 68, 68, 0.4);
    border-left: 4px solid #ef4444;
    animation: pulse-border 1.5s ease-in-out infinite;
}

.status-panel.safe {
    --accent: #22c55e;
    border: 1px solid rgba(34, 197, 94, 0.28);
}

@keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.25); }
    50% { box-shadow: 0 0 24px 2px rgba(239, 68, 68, 0.18); }
}

.status-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #64748b;
    margin-bottom: 4px;
}

.status-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.75rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
}

.status-message {
    color: #94a3b8;
    margin: 10px 0 0;
    font-size: 0.88rem;
    line-height: 1.45;
}

.status-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 16px;
}

.stat-item {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(51, 65, 85, 0.4);
    border-radius: 10px;
    padding: 12px 10px;
}

.stat-item .k {
    font-size: 0.62rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.stat-item .v {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    color: #e2e8f0;
    margin-top: 5px;
    font-weight: 600;
}

.prob-section { margin-top: 18px; }

.prob-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 9px 0;
}

.prob-name {
    width: 68px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #94a3b8;
    flex-shrink: 0;
}

.prob-bar-bg {
    flex: 1;
    height: 10px;
    background: rgba(15, 23, 42, 0.9);
    border-radius: 5px;
    overflow: hidden;
    border: 1px solid rgba(51, 65, 85, 0.5);
}

.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.35s ease;
    box-shadow: 0 0 8px currentColor;
}

.prob-pct {
    width: 46px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #cbd5e1;
    flex-shrink: 0;
}

.section-title {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748b;
    margin: 0 0 10px 0;
    border-bottom: 1px solid rgba(51, 65, 85, 0.45);
    padding-bottom: 8px;
}

.footer-strip {
    text-align: center;
    color: #475569;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 28px;
    padding-top: 16px;
    border-top: 1px solid rgba(51, 65, 85, 0.35);
}

.footer-strip span { color: #64748b; }
"""


def _prob_color(class_name: str) -> str:
    return {"Awake": "#22c55e", "Drowsy": "#ef4444", "Yawning": "#f59e0b"}.get(class_name, "#38bdf8")


def format_probability_bars(probs: Dict[str, float]) -> str:
    if not probs:
        return '<p style="color:#64748b;font-size:0.85rem;">Awaiting inference...</p>'
    rows = []
    for name, p in sorted(probs.items(), key=lambda x: -x[1]):
        pct = p * 100
        color = _prob_color(name)
        rows.append(
            f"""
            <div class="prob-row">
                <span class="prob-name">{name}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{pct:.1f}%;background:{color};color:{color};"></div>
                </div>
                <span class="prob-pct">{pct:.1f}%</span>
            </div>"""
        )
    return f'<div class="prob-section"><div class="section-title">Class Probabilities</div>{"".join(rows)}</div>'


def format_detection_panel(
    label: str,
    confidence: float,
    ear_avg: float,
    alert: bool,
    status_message: str,
    probs: Optional[Dict[str, float]] = None,
    face_detected: bool = True,
) -> str:
    panel_class = "alert" if alert else "safe"
    if not face_detected or label == "No Face":
        panel_class = ""
        label = "NO FACE"
        status_message = "Align face within camera frame"

    icon = "⚠" if alert else "●"
    status_color = "#ef4444" if alert else "#22c55e"

    return f"""
    <div class="status-panel {panel_class}">
        <div class="status-label">System State</div>
        <div class="status-value" style="color:{status_color};">{icon} {label.upper()}</div>
        <p class="status-message">{status_message}</p>
        <div class="status-grid">
            <div class="stat-item">
                <div class="k">Confidence</div>
                <div class="v">{confidence * 100:.1f}%</div>
            </div>
            <div class="stat-item">
                <div class="k">EAR Index</div>
                <div class="v">{ear_avg:.3f}</div>
            </div>
            <div class="stat-item">
                <div class="k">Alert Level</div>
                <div class="v" style="color:{status_color};">{"HIGH" if alert else "NORMAL"}</div>
            </div>
        </div>
        {format_probability_bars(probs or {})}
    </div>
    """


def build_header_html(metrics: dict | None = None) -> str:
    acc = metrics.get("accuracy", "—") if metrics else "—"
    f1 = metrics.get("f1_macro", "—") if metrics else "—"
    if isinstance(acc, float):
        acc = f"{acc * 100:.1f}%"
    if isinstance(f1, float):
        f1 = f"{f1 * 100:.1f}%"

    return f"""
    <div class="tech-header">
        <h1>
            <span class="logo-mark">⬡</span>
            Driver Drowsiness Detection System
        </h1>
        <p class="subtitle">
            Real-time computer vision pipeline for in-cabin driver monitoring — CNN + geometric EAR fusion
        </p>
        <div class="tech-badges">
            <span class="tech-badge green">EfficientNet-B0</span>
            <span class="tech-badge">Face Mesh / EAR</span>
            <span class="tech-badge">MRL Eye Dataset</span>
            <span class="tech-badge amber">Live Inference</span>
            <span class="tech-badge red">Accident Alert</span>
        </div>
        <div class="metrics-row">
            <div class="metric-card"><div class="value">{acc}</div><div class="label">Test Accuracy</div></div>
            <div class="metric-card"><div class="value">{f1}</div><div class="label">F1 Macro</div></div>
            <div class="metric-card"><div class="value">3</div><div class="label">Output Classes</div></div>
            <div class="metric-card"><div class="value">224²</div><div class="label">Input Tensor</div></div>
        </div>
        <div class="pipeline-box">
            <span>Webcam</span> <span class="arrow">→</span>
            <span>Face Detection</span> <span class="arrow">→</span>
            <span>EAR Compute</span> <span class="arrow">→</span>
            <span>EfficientNet-B0</span> <span class="arrow">→</span>
            <span>Score Fusion</span> <span class="arrow">→</span>
            <span>HUD + Alert</span>
        </div>
        <div class="system-strip">
            <span class="dot"></span>
            <span class="live">SYSTEM ONLINE</span>
            <span>·</span>
            <span>Model: drowsiness_model.pth</span>
            <span>·</span>
            <span>Inference: CPU/GPU auto</span>
            <span>·</span>
            <span>Latency: ~real-time</span>
        </div>
    </div>
    """


def build_tab_intro(title: str, hint: str) -> str:
    return f'<p class="tab-section-title"><span>▸</span> {title} — {hint}</p>'
