/**
 * RsiMode: controller for the "♾️ RSI Loop" tab (cybersecurity).
 *
 * Starts runs via POST /start_rsi, receives `RSI_EVENT:` lines from the shared
 * /stream_log SSE feed (routed here by index.html), and keeps the Ouroboros
 * Lattice, the stage rail, the instrument cards and the result panes in sync.
 */
const RsiMode = (() => {
    'use strict';

    const $ = id => document.getElementById(id);
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const FUNCTION = {
        Ni: 'threat forecasting', Ne: 'red-team testing', Si: 'audit logging', Se: 'monitoring & alerting',
        Ti: 'access rules', Te: 'incident response', Fi: 'identity & least privilege', Fe: 'coordination & rollout',
    };
    // Drive presets mirror deepthink/nomosloop/world.py DRIVES.
    const PRESETS = {
        leak: { s_min: 0.62, zeta: 0.3, theta_p: 0.2, q: 0.03 },
        bal: { s_min: 0.5, zeta: 0.15, theta_p: 0.3, q: 0.02 },
        stock: { s_min: 0.38, zeta: 0.08, theta_p: 0.45, q: 0.01 },
    };
    const SLIDERS = ['s_min', 'zeta', 'theta_p', 'q', 'r_scale'];

    let active = false;
    let report = '';
    let reportName = 'rsi_report.md';
    let loopLog = [];
    let drive = 'bal';
    let touched = new Set();

    function setStatus(text, type) {
        const el = $('rsi-status');
        if (!el) return;
        el.textContent = text || '';
        if (typeof setAppStatus === 'function') setAppStatus(el, type);
    }

    // ── drive + sensitivity ──────────────────────────────────────────────
    function setDrive(d) {
        drive = d;
        document.querySelectorAll('[data-rsi-drive]').forEach(b => b.classList.toggle('active', b.dataset.rsiDrive === d));
        const preset = PRESETS[d];
        Object.entries(preset).forEach(([k, v]) => {
            if (touched.has(k)) return;
            const el = $(`rsi-s-${k}`);
            if (el) { el.value = v; showSlider(k); }
        });
        const hint = $('rsi-drive-hint');
        if (hint) {
            hint.textContent = {
                leak: 'Defensive: agents that leak heal first. Expect many findings and few new controls.',
                bal: 'Balanced: heal what leaks, evolve where there is surplus.',
                stock: 'Evolving: agents with surplus write controls. Expect posture to rise and fewer findings.',
            }[d];
        }
    }

    function showSlider(k) {
        const el = $(`rsi-s-${k}`), out = $(`rsi-s-${k}-v`);
        if (el && out) out.textContent = Number(el.value).toFixed(k === 'q' ? 3 : 2);
    }

    function sensitivity() {
        const out = {};
        SLIDERS.forEach(k => {
            const el = $(`rsi-s-${k}`);
            if (el && (touched.has(k) || k in PRESETS[drive])) out[k] = parseFloat(el.value);
        });
        return out;
    }

    // ── stage rail ───────────────────────────────────────────────────────
    function buildRail() {
        const rail = $('rsi-rail');
        if (!rail) return;
        rail.innerHTML = RsiLattice.STAGES.map((name, i) => {
            const sep = i === 0 ? '' : (i === 2 ? '<span class="rsi-rail__sep">⟶</span>' : '<span class="rsi-rail__sep">·</span>');
            return `${sep}<span class="rsi-rail__step" data-stage="${name}">${RsiLattice.STAGE_META[name].label}</span>`;
        }).join('') + '<span class="rsi-rail__loopback" title="lora routes back to correspond while loops remain">↺</span>';
    }

    function markStage(name) {
        document.querySelectorAll('.rsi-rail__step').forEach(el => {
            const on = el.dataset.stage === name;
            if (el.classList.contains('is-active') && !on) el.classList.add('is-done');
            el.classList.toggle('is-active', on);
        });
    }

    // ── instrument cards ─────────────────────────────────────────────────
    function renderPosture(st) {
        const post = (st && st.posture) || [];
        const box = $('rsi-posture');
        if (!box || !post.length) return;
        const last = post[post.length - 1], first = post[0];
        const delta = last.score - first.score;
        $('rsi-posture-version').textContent = `${post.length} version${post.length === 1 ? '' : 's'}`;
        const w = 260, h = 64, pad = 6;
        const vals = post.map(p => p.score);
        const lo = Math.min(...vals) - 0.02, hi = Math.max(...vals) + 0.02;
        const x = i => pad + (post.length === 1 ? (w - 2 * pad) / 2 : i * (w - 2 * pad) / (post.length - 1));
        const y = v => h - pad - (v - lo) / (hi - lo || 1) * (h - 2 * pad);
        let d = `M ${x(0)} ${y(vals[0])}`;
        for (let i = 1; i < vals.length; i++) d += ` H ${x(i)} V ${y(vals[i])}`;
        const missing = (last.missing || []).map(s => `<span class="rsi-chip-mini" title="${esc(FUNCTION[s])}">${s}</span>`).join('') || '<span class="rsi-empty">none</span>';
        box.innerHTML = `
            <div><span class="rsi-capacity__value">${Number(last.score).toFixed(3)}</span>
            <span class="rsi-capacity__delta ${delta > 1e-9 ? 'is-up' : 'is-flat'}">${delta > 1e-9 ? '▲ +' + delta.toFixed(3) : '— baseline'}</span></div>
            <div class="rsi-capacity__meta">diversity ${Number(last.diversity).toFixed(2)} · ${last.contradictions} contradictory pair${last.contradictions === 1 ? '' : 's'}</div>
            <svg class="rsi-spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Posture per policy version">
                <defs><linearGradient id="rsi-spark-fill" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0" stop-color="#34d399" stop-opacity="0.3"/><stop offset="1" stop-color="#34d399" stop-opacity="0"/>
                </linearGradient></defs>
                <path d="${d} V ${h} H ${x(0)} Z" fill="url(#rsi-spark-fill)"/>
                <path d="${d}" fill="none" stroke="#34d399" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
            </svg>
            <div class="rsi-capacity__meta">missing functions: ${missing}</div>`;
    }

    function renderFunctions(st) {
        const post = (st && st.posture) || [];
        const box = $('rsi-functions');
        if (!box || !post.length || !post[post.length - 1].functions) return;
        const f = post[post.length - 1].functions;
        const max = Math.max(...Object.values(f), 0.01);
        box.innerHTML = Object.entries(f).map(([sp, share]) => {
            const c = (RsiLattice.SPECIES_COL[sp] || [255, 255, 255]).join(',');
            return `<div class="rsi-fn" title="${esc(sp)}: ${esc(FUNCTION[sp])}">
                <span class="rsi-fn__sp" style="color:rgb(${c})">${sp}</span>
                <span class="rsi-fn__name">${esc(FUNCTION[sp])}</span>
                <span class="rsi-fn__bar"><i style="width:${(share / max * 100).toFixed(1)}%;background:rgb(${c})"></i></span>
                <span class="rsi-fn__val">${(share * 100).toFixed(0)}%</span></div>`;
        }).join('');
    }

    function renderAgents(st) {
        const box = $('rsi-agents');
        if (!box || !st || !Array.isArray(st.agents)) return;
        const by = { leak: 0, stock: 0, idle: 0 };
        const ranks = {};
        st.agents.forEach(a => { by[a.state] = (by[a.state] || 0) + 1; ranks[a.rank] = (ranks[a.rank] || 0) + 1; });
        $('rsi-agents-count').textContent = `${st.agents.length} agents`;
        const ens = (st.ensembles || []).slice(0, 4).map(e =>
            `<details class="rsi-ens"><summary><b>${esc(e.title)}</b> · ${e.members.length} members · ${esc(e.climate)} · L ${e.L}</summary><pre>${esc(e.text)}</pre></details>`).join('');
        box.innerHTML = `
            <div class="rsi-states">
                <span class="rsi-state rsi-state--leak">${by.leak} leaking</span>
                <span class="rsi-state rsi-state--stock">${by.stock} stocking</span>
                <span class="rsi-state">${by.idle} idle</span>
            </div>
            <div class="rsi-capacity__meta">${['Attr', 'Cyc', 'Res', 'Seed', 'Inr'].filter(r => ranks[r]).map(r => `${ranks[r]} ${r}`).join(' · ')} · rounds/solve ${st.rounds_per_solve ?? '—'}</div>
            ${ens || '<span class="rsi-empty">No ensemble yet: agents cluster on stems and duals.</span>'}`;
    }

    function renderLists(st) {
        if (!st) return;
        const fbox = $('rsi-findings');
        const ins = (st.inspections || []).slice().sort((a, b) => (b.severity || 0) - (a.severity || 0));
        $('rsi-tab-findings-n').textContent = ins.length ? ` ${ins.length}` : '';
        if (fbox) {
            fbox.innerHTML = ins.length ? ins.map(f => `
                <div class="rsi-finding">
                    <div class="rsi-finding__head"><span class="rsi-sev" style="--sev:${Math.min(1, f.severity || 0)}">${Number(f.severity || 0).toFixed(2)}</span>
                    <b>${esc(f.agent)}</b> heal <code>${esc(f.op)}</code> · ${esc(f.cause)} on ${esc(f.species)} · Leak ${f.leak_before} → ${f.leak_after}${f.memory ? ' · <span title="reused from distilled memory">recalled</span>' : ''}</div>
                    ${(f.clashes || []).map(c => `<div class="rsi-clash"><code>${esc(c.a1)}</code> × <code>${esc(c.a2)}</code> <span>f=${Number(c.f).toFixed(2)}</span></div>`).join('')}
                    <p>${esc(f.finding)}</p>
                </div>`).join('') : '<span class="rsi-empty">No agent leaked enough to need healing.</span>';
        }
        const cbox = $('rsi-controls');
        const ctrls = st.controls || [];
        $('rsi-tab-controls-n').textContent = ctrls.length ? ` ${ctrls.length}` : '';
        if (cbox) {
            cbox.innerHTML = ctrls.length ? ctrls.slice().reverse().map(c => {
                const col = (RsiLattice.SPECIES_COL[c.function] || [255, 255, 255]).join(',');
                return `<div class="rsi-control"><span class="rsi-control__id">${esc(c.id)}</span>
                    <span class="rsi-control__fn" style="color:rgb(${col})">${esc(c.function)} · ${esc(FUNCTION[c.function])}</span>
                    <p>${esc(c.text)}</p>
                    <span class="rsi-capacity__meta">by ${esc(c.agent)} via <code>${esc(c.op)}</code> on <code>${esc(c.clause)}</code> · posture ${Number(c.posture_before).toFixed(3)} → ${Number(c.posture_after).toFixed(3)}</span></div>`;
            }).join('') : '<span class="rsi-empty">No control improved the measured posture yet.</span>';
        }
        const tbox = $('rsi-toc');
        if (tbox && st.toc) {
            tbox.innerHTML = `<table class="rsi-table"><thead><tr><th>TC</th><th>Artifact</th><th>Agent</th><th>Species projection</th><th>A</th><th>conf</th><th>mapper</th></tr></thead><tbody>${
                st.toc.slice(0, 200).map(r => `<tr><td>${r.n}</td><td><code>${esc(r.ax)}</code></td><td>${esc(r.agent)}</td><td>${Object.entries(r.p).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ')}</td><td>${Number(r.A).toFixed(2)}</td><td>${Number(r.conf).toFixed(2)}</td><td>${esc(r.mapper)}</td></tr>`).join('')
            }</tbody></table>`;
        }
        const lbox = $('rsi-lora');
        if (lbox && st.lora) {
            const L = st.lora;
            lbox.innerHTML = `<div class="rsi-capacity__meta">examples ${L.examples || 0} · scale ${Number(L.scale || 0).toFixed(2)} (last good ${Number(L.good_scale || 0).toFixed(2)}) · trained ${L.trained || 0}×</div>
                ${(L.history || []).map(h => `<div class="rsi-lora-row"><code>t=${h.t}</code> <b>${esc(h.decision)}</b> scale → ${Number(h.clamp?.scale ?? 0).toFixed(2)} · pushed ${h.clamp?.pushed ? 'yes' : 'no'}${h.clamp?.reason ? ` (${esc(h.clamp.reason)})` : ''} · rounds/solve ${h.metric?.rounds_per_solve} · leak ${h.metric?.leak} · posture ${h.metric?.capacity}</div>`).join('')}
                ${(L.programs || []).length ? `<div class="rsi-capacity__meta" style="margin-top:0.6rem">weight programs</div>` : ''}
                ${(L.programs || []).map(p => {
                    const t = p.train || {};
                    const mix = (p.mix || []).map(m => `${Number(m.id)}×${Number(m.scale).toFixed(2)}`).join(' + ') || 'unchanged';
                    const fixes = (p.corrections || []).length ? ` · ${p.corrections.length} correction(s): ${esc(p.corrections.slice(0, 3).join('; '))}` : '';
                    return `<div class="rsi-lora-row"><code>#${Number(p.n)}</code> <b>${esc(p.source)}</b> · examples ${Number(p.examples_in)} → ${Number(p.examples_out)} · r ${Number(t.rank)} α ${Number(t.alpha)} lr ${esc(String(t.learning_rate ?? '—'))} · ${esc((t.target_modules || []).join(','))} · mix ${esc(mix)}${fixes}${p.rationale ? `<br><span class="app-hint">${esc(p.rationale)}</span>` : ''}</div>`;
                }).join('')}`;
        }
    }

    function pushLoopLog(ev) {
        if (!ev || ev.phase !== 'exit') return;
        (ev.log || []).forEach(line => loopLog.push({ cls: 'is-node', text: `▸ ${line}` }));
        const box = $('rsi-looplog');
        const events = (ev.state && ev.state.events) || [];
        if (box) {
            const evLines = events.slice(-40).map(e => {
                const cls = e.kind === 'leak' || e.kind === 'clash' ? 'is-rollback' : e.kind === 'stock' ? 'is-elevate' : '';
                return `<div class="${cls}">${esc(e.text)}</div>`;
            }).join('');
            box.innerHTML = loopLog.map(l => `<div class="${l.cls}">${esc(l.text)}</div>`).join('') + '<div class="rsi-looplog__sep">— recent NX-1 events —</div>' + evLines;
            box.scrollTop = box.scrollHeight;
        }
    }

    const VERDICT_NOTE = {
        dissolves: 'removes a contradiction', improves: 'posture rises', breeds: 'breeds a new structure',
        leaks: 'the lattice leaks where the text shows nothing', breaks: 'adds a contradiction', neutral: 'no measurable change',
        'load-bearing': 'reversing it heats the lattice', slack: 'reversing it changes little',
    };

    function universeCard(u, adopted) {
        const d = u.delta || {};
        const sign = v => (v > 0 ? '+' : '') + Number(v || 0).toFixed(3);
        const ops = (u.mutations || []).map(m => `<code>${esc(m.symbol)}@${esc(String(m.site).split('/').pop())}</code>`).join(' ');
        const badge = adopted === u.id ? ' · <b style="color: var(--app-accent-green, #34d399)">adopted</b>'
            : (!u.probe && !u.adoptable ? ' · <span class="app-hint" title="rewrites, removals and anything that weakens a restriction are never adopted">what-if only</span>' : '');
        return `<div class="rsi-finding rsi-universe rsi-universe--${esc(u.verdict)}">
            <div class="rsi-finding__head"><b>${esc(u.id)}</b> ${ops} · <b>${esc(u.verdict)}</b> <span class="app-hint">${esc(VERDICT_NOTE[u.verdict] || '')}</span>${badge}
            <span class="rsi-capacity__meta">${u.probe ? `heat ${Number(u.heat || 0).toFixed(2)}` : `fitness ${Number(u.fitness).toFixed(2)}`} · Δposture ${sign(d.posture)} · Δcontradictions ${d.contradictions > 0 ? '+' : ''}${d.contradictions ?? 0} · ΔL_G ${sign(d.L_G)}${(u.parents || []).length ? ` · from ${esc(u.parents.join(' + '))}` : ''}${u.crossover ? ' · crossover' : ''}</span></div>
            <p class="rsi-universe__whatif">${esc(u.what_if)}</p>
            ${(u.diff || []).map(l => `<div class="rsi-clash"><code>${esc(l)}</code></div>`).join('')}
            ${(u.consequences || []).length ? `<p>${esc(u.consequences.join('; '))}.</p>` : ''}
            ${(u.mutations || []).filter(m => m.agent_change).map(m => `<div class="rsi-capacity__meta">${esc(m.symbol)}: ${esc(m.agent_change)}</div>`).join('')}
            ${(u.structures || []).map(s => `<div class="rsi-capacity__meta">bred <code>${esc(s.agent)}</code> ${esc(s.name)}${s.klein_close ? ' · Klein-close' : ''}</div>`).join('')}
        </div>`;
    }

    function renderUniverses(evo) {
        const box = $('rsi-universes');
        const us = (evo && evo.universes) || [];
        const probes = (evo && evo.probes) || [];
        $('rsi-tab-universes-n').textContent = us.length ? ` ${us.length}` : '';
        if (!box) return;
        if (!evo || (!us.length && !probes.length)) {
            box.innerHTML = evo && evo.skipped
                ? `<span class="rsi-empty">Loop ${esc(evo.loop)}: no branching, ${esc(evo.skipped)} (branch only at equilibrium).</span>`
                : '<span class="rsi-empty">Turn on Active evolution to breed alternate universes. Each one is a what-if on the policy, with its edits, consequences and the structures it bred.</span>';
            return;
        }
        const b = evo.baseline || {};
        box.innerHTML = `<div class="rsi-capacity__meta">Loop ${esc(evo.loop)} · seed ${esc(evo.seed)} · baseline posture ${Number(b.posture || 0).toFixed(3)}, ${b.contradictions ?? 0} contradictions, L_G ${Number(b.L_G || 0).toFixed(3)} · adopted: ${esc(evo.adopted || 'none')}</div>`
            + us.map(u => universeCard(u, evo.adopted)).join('')
            + (probes.length ? '<div class="rsi-capacity__meta" style="margin-top:0.8rem">ω probes: what if a restriction were reversed?</div>' + probes.map(u => universeCard(u, null)).join('') : '');
    }

    function onState(st, ev) {
        if (st) { renderPosture(st); renderFunctions(st); renderAgents(st); renderLists(st); renderUniverses(st.evolution); }
        if (ev && ev.type === 'complete') { markStage(null); return; }
        pushLoopLog(ev);
    }

    // ── results ──────────────────────────────────────────────────────────
    function showPane(name) {
        document.querySelectorAll('[data-rsi-pane]').forEach(b => b.classList.toggle('active', b.dataset.rsiPane === name));
        document.querySelectorAll('[data-rsi-pane-body]').forEach(p => p.classList.toggle('hidden', p.dataset.rsiPaneBody !== name));
    }

    function renderResult(result) {
        $('rsi-results').classList.remove('hidden');
        if (result.error) {
            $('rsi-report').innerHTML = `<p style="color: var(--app-accent-danger)">RSI run failed: ${esc(result.error)}</p>`;
            showPane('report');
            return;
        }
        report = result.artifact_code || '';
        reportName = (result.artifact_path || 'rsi_report.md').split(/[\\/]/).pop();
        // The report quotes policy text and model output: never inject it unsanitised.
        $('rsi-report').innerHTML = (window.marked && marked.parse && window.DOMPurify)
            ? DOMPurify.sanitize(marked.parse(report))
            : `<pre>${esc(report)}</pre>`;
        $('rsi-download-btn').disabled = !report;
        if (result.snapshot) renderLists(result.snapshot);
        renderSurface(result);
        if (result.snapshot) renderUniverses(result.snapshot.evolution);
        showPane((result.findings || []).length ? 'findings' : 'controls');
    }

    const SURFACE_STATUS = { contradicts: 'contradicts the policy', uncovered: 'not covered by the policy', permitted: 'permitted by the policy' };

    function renderSurface(result) {
        const box = $('rsi-surface');
        const rows = result.discrepancies || [];
        $('rsi-tab-surface-n').textContent = rows.length ? ` ${rows.length}` : '';
        if (!box) return;
        const meta = result.surface || {};
        const head = [];
        const pol = (result.sources || {}).policies;
        if (pol) head.push(`Policies: ${(pol.files || []).length} documents (${esc((pol.files || []).slice(0, 6).join(', '))}).`);
        if (meta.code && meta.code.repos && Object.keys(meta.code.repos).length) head.push(`Repositories: ${esc(Object.entries(meta.code.repos).map(([k, v]) => `${k} (${v})`).join(', '))}.`);
        if (meta.code) head.push(`Repository: ${Number(meta.code.files_scanned)} files scanned, ${Number(meta.code.facts)} code facts. Secrets are redacted; nothing was executed.`);
        if (meta.social) head.push(`Social engineering: ${Number(meta.social.roles)} roles, authorized by ${esc(meta.social.authorized_by)}${(meta.social.dropped || []).length ? ` · not admitted: ${esc(meta.social.dropped.slice(0, 8).join(', '))}` : ''}.`);
        if (!rows.length && !head.length) {
            box.innerHTML = '<span class="rsi-empty">Add a repository path or a social-engineering profile to read code and procedures against the policy.</span>';
            return;
        }
        box.innerHTML = head.map(h => `<div class="rsi-capacity__meta">${h}</div>`).join('') + (rows.length ? rows.map(r => {
            const refs = (r.contradicts.length ? r.contradicts : r.permitted_by).map(c => `<code>${esc(c)}</code>`).join(' ');
            return `<div class="rsi-finding rsi-surface--${esc(r.status)}">
                <div class="rsi-finding__head"><span class="rsi-sev" style="--sev:${Math.min(1, r.severity || 0)}">${Number(r.severity || 0).toFixed(2)}</span>
                <b>${esc(r.ref)}</b> ${esc(r.title)}${r.count > 1 ? ` ×${Number(r.count)}` : ''} · ${esc(SURFACE_STATUS[r.status] || r.status)} ${refs}</div>
                <div class="rsi-clash"><code>${esc(r.location)}</code></div>
                <p>${esc(r.statement)} <b>Remediation:</b> ${esc(r.remediation)}</p>
                ${r.evidence ? `<div class="rsi-clash"><code>${esc(r.evidence)}</code></div>` : ''}
            </div>`;
        }).join('') : '<span class="rsi-empty">No discrepancies found.</span>');
    }

    function download() {
        if (!report) return;
        const blob = new Blob([report], { type: 'text/markdown;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = reportName;
        document.body.appendChild(a); a.click(); a.remove();
        URL.revokeObjectURL(url);
    }

    // ── run lifecycle ────────────────────────────────────────────────────
    function setRunning(on) {
        active = on;
        const btn = $('rsi-start-btn');
        if (btn) { btn.disabled = on; btn.textContent = on ? 'Looping…' : 'Start RSI Loop'; }
    }

    async function start(e) {
        e.preventDefault();
        const val = id => ($(id) ? $(id).value.trim() : '');
        if (!val('rsi-policies-dir')) { setStatus('Choose a policies directory, or click Load demo.', 'warn'); return; }
        const num = (id, d) => { const v = parseFloat(val(id)); return Number.isFinite(v) ? v : d; };
        const payload = {
            policies_dir: val('rsi-policies-dir'),
            law_title: val('rsi-title') || 'policy',
            objective: val('rsi-objective'),
            drive,
            iterations: Math.round(num('rsi-iterations', 2)),
            ticks: Math.round(num('rsi-ticks', 3)),
            mutators: Math.round(num('rsi-mutators', 8)),
            lambda_am: num('rsi-lambda', 0.7),
            sensitivity: sensitivity(),
            offline: $('rsi-offline').checked,
            llamacpp_url: val('llamacpp-url'),
            llamacpp_model: val('llamacpp-model'),
            api_key: val('openrouter-api-key'),
            mapper_model: val('rsi-mapper-model'),
            mapper_api_key: val('rsi-mapper-key') || val('openrouter-api-key'),
            driver_mode: val('rsi-driver-mode') || 'local',
            driver_models: val('rsi-driver-models'),
            repos_dir: val('rsi-repos-dir'),
            social_dir: val('rsi-social-dir'),
            evolve: $('rsi-evolve-on') && $('rsi-evolve-on').checked ? {
                enabled: true,
                universes: Math.round(num('rsi-evolve-universes', 6)),
                generations: Math.round(num('rsi-evolve-generations', 2)),
                keep: Math.round(num('rsi-evolve-keep', 3)),
                ticks: Math.round(num('rsi-evolve-ticks', 3)),
                probes: Math.round(num('rsi-evolve-probes', 2)),
                trigger: val('rsi-evolve-trigger') || 'always',
                adopt: val('rsi-evolve-adopt') || 'none',
                seed: val('rsi-evolve-seed') === '' ? null : Math.round(num('rsi-evolve-seed', 0)),
            } : { enabled: false },
            lora: {
                enabled: $('rsi-lora-on').checked,
                adapter_id: Math.round(num('rsi-lora-id', 0)),
                clamp_max: num('rsi-lora-max', 1.0),
            },
        };
        if ($('rsi-wsp-on') && $('rsi-wsp-on').checked) {
            payload.lora.program = {
                enabled: true,
                model: val('rsi-editor-model'),
                adapter_ids: val('rsi-wsp-adapters').split(',').map(s => parseInt(s, 10)).filter(Number.isFinite),
            };
        }
        loopLog = [];
        $('rsi-looplog').innerHTML = '';
        $('rsi-results').classList.add('hidden');
        document.querySelectorAll('.rsi-rail__step').forEach(el => el.classList.remove('is-active', 'is-done'));
        RsiLattice.reset();
        setRunning(true);
        setStatus(payload.offline ? 'Running offline engine…' : 'Running on the local driver…');
        if (typeof addLogMessage === 'function') addLogMessage(`--- ♾️ RSI security loop (${drive}, ${payload.iterations} loops, λ_AM ${payload.lambda_am}, offline=${payload.offline}) ---`, { color: 'cyan' });
        try {
            const resp = await fetch('/start_rsi', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.message || `HTTP ${resp.status}`);
            setStatus(`Looping “${data.law_title}” · mapper: ${data.mapper}`, null);
        } catch (err) {
            setRunning(false);
            RsiLattice.stop();
            setStatus(err.message, 'error');
        }
    }

    function handleEvent(jsonStr) {
        let data;
        try { data = JSON.parse(jsonStr.trim()); } catch (e) { console.error('RSI event parse', e); return; }
        if (data.type === 'rsi_event') {
            if (!RsiLattice.isRunning()) { RsiLattice.reset(); setRunning(true); }
            RsiLattice.event(data);
        } else if (data.type === 'rsi_complete') {
            const result = data.result || {};
            RsiLattice.complete(result.snapshot || null);
            const wait = () => {
                if (RsiLattice.isRunning()) { setTimeout(wait, 200); return; }
                setRunning(false);
                renderResult(result);
                if (result.error) setStatus('Run failed.', 'error');
                else setStatus(`Done · ${result.findings.length} findings · ${result.controls.length} controls · posture ${Number(result.posture_baseline).toFixed(3)} → ${Number(result.posture_final).toFixed(3)}`, 'success');
            };
            wait();
        }
    }

    // ── inputs ───────────────────────────────────────────────────────────
    async function loadDemo(fill = true) {
        try {
            const d = await (await fetch('/rsi_demo')).json();
            if (!d.available) { $('rsi-demo-btn')?.classList.add('hidden'); return; }
            const set = (id, v) => { if (fill || !$(id).value) $(id).value = v; };
            set('rsi-policies-dir', d.policies_dir);
            set('rsi-repos-dir', d.repos_dir);
            set('rsi-social-dir', d.social_dir);
            if (fill || $('rsi-title').value === 'policy') $('rsi-title').value = 'demo';
            const f = d.files || {};
            const n = k => (f[k] || []).length;
            const repos = new Set((f.repos_dir || []).map(p => p.split('/')[0])).size;
            const box = $('rsi-demo-files');
            if (fill) {
                box.innerHTML = `<b>✓ Demo data loaded</b>: ${n('policies_dir')} policy documents, ${repos} repositories (${n('repos_dir')} files) and ${n('social_dir')} profile files, in PDF, Word, Markdown, text and JSON. The three directories below now point to it.`;
                box.classList.add('rsi-demo-loaded');
                ['rsi-policies-dir', 'rsi-repos-dir', 'rsi-social-dir'].forEach(id => {
                    const el = $(id);
                    el.classList.remove('rsi-flash');
                    void el.offsetWidth;  // restart the highlight
                    el.classList.add('rsi-flash');
                });
                // The demo runs on one free OpenRouter model, as driver and mapper.
                const model = d.model || '';
                if (model) {
                    $('rsi-driver-mode').value = 'remote-test';
                    $('rsi-driver-mode').dispatchEvent(new Event('change'));
                    $('rsi-driver-models').value = model;
                    $('rsi-mapper-model').value = model;
                    $('rsi-offline').checked = false;
                    box.innerHTML += ` <br>Model: <code>${esc(model)}</code> on OpenRouter, as both driver and mapper (free, LoRA-less).`;
                }
                const hasKey = !!(($('rsi-mapper-key') && $('rsi-mapper-key').value.trim()) || ($('openrouter-api-key') && $('openrouter-api-key').value.trim()));
                setStatus(hasKey ? 'Demo data loaded. Click Start RSI Loop to run it.'
                    : 'Demo data loaded. Add your OpenRouter token in Models (or tick Simulation Mode to run without models).', hasKey ? 'success' : 'warn');
            } else {
                box.textContent = `Demo available: ${n('policies_dir')} policy documents, ${repos} repositories, ${n('social_dir')} profile files.`;
            }
        } catch (e) {
            $('rsi-demo-files').textContent = 'Could not load the demo from the server.';
            setStatus('Could not load the demo from the server.', 'error');
        }
    }

    function init() {
        if (!$('rsi-mode')) return;
        RsiLattice.init('rsi-lattice', { onState, onStage: markStage });
        buildRail();
        $('rsi-form').addEventListener('submit', start);
        $('rsi-download-btn').addEventListener('click', download);
        $('rsi-wsp-on')?.addEventListener('change', ev => $('rsi-wsp-fields')?.classList.toggle('hidden', !ev.target.checked));
        $('rsi-evolve-on')?.addEventListener('change', ev => $('rsi-evolve-fields')?.classList.toggle('hidden', !ev.target.checked));
        document.querySelectorAll('[data-rsi-pane]').forEach(b => b.addEventListener('click', () => showPane(b.dataset.rsiPane)));
        document.querySelectorAll('[data-rsi-drive]').forEach(b => b.addEventListener('click', () => setDrive(b.dataset.rsiDrive)));
        SLIDERS.forEach(k => {
            const el = $(`rsi-s-${k}`);
            if (!el) return;
            el.addEventListener('input', () => { touched.add(k); showSlider(k); });
            showSlider(k);
        });
        const lam = $('rsi-lambda');
        if (lam) {
            const show = () => { $('rsi-lambda-v').textContent = Number(lam.value).toFixed(2); };
            lam.addEventListener('input', show);
            show();
        }
        $('rsi-reset-sens')?.addEventListener('click', () => { touched = new Set(); setDrive(drive); $('rsi-s-r_scale').value = 0.1; showSlider('r_scale'); });
        $('rsi-demo-btn')?.addEventListener('click', () => loadDemo(true));
        $('rsi-driver-mode')?.addEventListener('change', ev => {
            const remote = ev.target.value === 'remote-test';
            $('rsi-driver-models-field')?.classList.toggle('hidden', !remote);
            ['rsi-lora-on', 'rsi-wsp-on'].forEach(id => {
                const el = $(id);
                if (!el) return;
                if (remote && el.checked) { el.checked = false; el.dispatchEvent(new Event('change')); }
                el.disabled = remote;
                el.title = remote ? 'LoRA needs a local driver' : '';
            });
            if (remote) setStatus('Test driver: OpenRouter models, LoRA-less. Needs an OpenRouter token.', 'warn');
        });
        setDrive('bal');
        loadDemo(false);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();

    return { handleEvent, isActive: () => active };
})();

if (typeof window !== 'undefined') window.RsiMode = RsiMode;
