const ROUTES = {
    white: { label: 'Đi thẳng 0°', color: 'var(--white)' },
    green: { label: 'Gạt trái +45°', color: 'var(--green)' },
    red:   { label: 'Gạt phải −45°', color: 'var(--red)' },
};
const colorOf = c => (ROUTES[c] ? ROUTES[c].color : 'var(--other)');
const $ = id => document.getElementById(id);
let activeCam = 'detection';

// ── Theme ──────────────────────────────────────────────────
const setTheme = t => { document.documentElement.dataset.theme = t; localStorage.setItem('theme', t); };
setTheme(localStorage.getItem('theme') || 'dark');
$('btn-theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

// ── Class cards ────────────────────────────────────────────
const cards = {};
for (const key of [...Object.keys(ROUTES), 'other']) {
    const el = document.createElement('div');
    el.className = 'cls';
    el.style.setProperty('--c', colorOf(key));
    el.innerHTML = `<div class="name">${key === 'other' ? 'Khác' : key}</div>
        <div class="route">${key === 'other' ? 'Bỏ qua, không gạt' : ROUTES[key].label}</div>
        <div class="count">0</div>`;
    $('classes').appendChild(el);
    cards[key] = el;
}

// ── Nodes ──────────────────────────────────────────────────
const nodeEls = {};
function renderNodes(nodes) {
    for (const [key, n] of Object.entries(nodes)) {
        let el = nodeEls[key];
        if (!el) {
            el = nodeEls[key] = document.createElement('div');
            el.className = 'node';
            el.innerHTML = `<i class="st"></i>
                <div class="info"><div class="nm">${n.name}</div><div class="meta"></div></div>
                <div class="ctrl">
                    <button class="btn sm ok" data-a="start">Start</button>
                    <button class="btn sm" data-a="restart" title="Restart">↻</button>
                    <button class="btn sm danger" data-a="stop">Stop</button>
                </div>`;
            el.querySelectorAll('button').forEach(b => b.onclick = () => act(`/api/node/${key}/${b.dataset.a}`));
            $('nodes').appendChild(el);
        }
        el.classList.toggle('run', n.running);
        const m = Math.floor(n.uptime / 60), s = n.uptime % 60;
        el.querySelector('.meta').textContent = n.running
            ? `PID ${n.pid} · ${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : 'Đã dừng';
        el.querySelector('[data-a=start]').disabled = n.running;
        el.querySelector('[data-a=stop]').disabled = !n.running;
        el.querySelector('[data-a=restart]').disabled = !n.running;
    }
}
const act = url => fetch(url, { method: 'POST' }).then(poll);
$('btn-start-all').onclick = () => act('/api/all/start');
$('btn-stop-all').onclick = () => act('/api/all/stop');
$('btn-reset').onclick = () => act('/api/counts/reset');

// ── Franka Checkpoint Dropdown & VLA Recorder ──────────────
async function loadCheckpoints() {
    try {
        const data = await (await fetch('/api/checkpoints')).json();
        const sel = $('ckpt-select');
        sel.innerHTML = data.checkpoints.map(c => `<option value="${c.path}">${c.label}</option>`).join('');
        if (data.current && data.current.checkpoint) sel.value = data.current.checkpoint;
        if (data.current) $('chk-record').checked = !!data.current.record;
    } catch {}
}
loadCheckpoints();

async function updateFrankaConfig() {
    await fetch('/api/franka/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ checkpoint: $('ckpt-select').value, record: $('chk-record').checked }),
    });
    poll();
}
$('ckpt-select').onchange = updateFrankaConfig;
$('chk-record').onchange = updateFrankaConfig;

// ── Camera Stream Switcher ─────────────────────────────────
const video = $('video');
function connectVideo() { video.src = `/api/stream?cam=${activeCam}&t=${Date.now()}`; }
video.onerror = () => setTimeout(connectVideo, 1500);
connectVideo();

document.querySelectorAll('.cam-btn').forEach(btn => btn.onclick = () => {
    document.querySelectorAll('.cam-btn').forEach(x => x.classList.toggle('active', x === btn));
    activeCam = btn.dataset.cam;
    connectVideo();
    poll();
});

// ── Live state ─────────────────────────────────────────────
function render(s) {
    $('conn-pill').className = 'pill on';
    $('conn-text').textContent = s.ros ? 'ROS bridge online' : 'Server online · không có rclpy';

    const live = s.frame_age !== null && s.frame_age < 2;
    $('no-signal').classList.toggle('hidden', live);
    $('fps').textContent = live ? s.fps.toFixed(0) : 0;

    if (activeCam === 'detection') {
        const { class: cls, confidence } = s.det;
        const seen = live && cls !== 'none' && s.det_age !== null && s.det_age < 1.5;
        $('det-chip').innerHTML = seen
            ? `<i class="chip-dot" style="background:${colorOf(cls)}"></i>${cls} · ${(confidence * 100).toFixed(0)}%`
            : '<i class="chip-dot" style="background:var(--other)"></i>Không thấy vật';
    } else {
        $('det-chip').innerHTML = `<i class="chip-dot" style="background:var(--accent)"></i>${activeCam === 'table' ? 'Franka Table Cam' : 'Franka Wrist Cam'}`;
    }

    let other = 0;
    for (const [c, n] of Object.entries(s.counts)) if (!ROUTES[c]) other += n;
    for (const key of Object.keys(cards)) {
        const n = key === 'other' ? other : (s.counts[key] || 0);
        cards[key].querySelector('.count').textContent = n;
        cards[key].classList.toggle('active', s.det && key === s.det.class && s.det_age < 1.5);
    }

    $('needle').style.transform = `rotate(${-s.angle}deg)`;
    $('angle').textContent = s.angle.toFixed(0);
    if (s.franka) $('npz-badge').textContent = `${s.franka.npz_count} demos`;

    $('events').innerHTML = s.events.length
        ? s.events.map(e => `<li><i class="chip-dot" style="background:${colorOf(e.class)}"></i>
            <b>${e.class}</b><span class="t">${e.time}</span><span class="cf">${(e.confidence * 100).toFixed(0)}%</span></li>`).join('')
        : '<li class="empty">Chưa có vật nào</li>';

    renderNodes(s.nodes);
}

async function poll() {
    try {
        render(await (await fetch(`/api/state?cam=${activeCam}`)).json());
    } catch {
        $('conn-pill').className = 'pill off';
        $('conn-text').textContent = 'Mất kết nối server';
    }
}
poll();
setInterval(poll, 250);

// ── Logs ───────────────────────────────────────────────────
let logs = [], tab = 'all', sse = null;
const body = $('logs-body');

function logRow(e) {
    const cls = /error|failed|exception|traceback/i.test(e.text) ? 'err' : /warn/i.test(e.text) ? 'wrn' : '';
    const row = document.createElement('div');
    row.className = 'l';
    row.innerHTML = `<span class="tm">${e.time}</span> <span class="src ${e.source}">[${e.source.toUpperCase()}]</span> `;
    const t = document.createElement('span');
    t.className = cls;
    t.textContent = e.text;
    row.appendChild(t);
    return row;
}
function renderLogs() {
    body.replaceChildren(...logs.filter(l => tab === 'all' || l.source === tab).slice(-200).map(logRow));
    if ($('chk-scroll').checked) body.scrollTop = body.scrollHeight;
}
function openLogs() {
    sse = new EventSource('/api/logs/stream');
    sse.onmessage = ev => {
        const e = JSON.parse(ev.data);
        logs.push(e);
        if (logs.length > 500) logs.shift();
        if (tab === 'all' || e.source === tab) {
            body.appendChild(logRow(e));
            while (body.childElementCount > 200) body.firstElementChild.remove();
            if ($('chk-scroll').checked) body.scrollTop = body.scrollHeight;
        }
    };
}
function toggleLogs(show) {
    $('logs').classList.toggle('hidden', !show);
    localStorage.setItem('showLogs', show ? '1' : '0');
    if (show && !sse) { logs = []; openLogs(); }
    if (!show && sse) { sse.close(); sse = null; }
}
$('chk-logs').onchange = e => toggleLogs(e.target.checked);
$('chk-logs').checked = localStorage.getItem('showLogs') === '1';
toggleLogs($('chk-logs').checked);

document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
    document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === b));
    tab = b.dataset.tab;
    renderLogs();
});
$('btn-clear').onclick = async () => { logs = []; body.replaceChildren(); await fetch('/api/logs/clear', { method: 'POST' }); };
$('btn-copy').onclick = () =>
    navigator.clipboard.writeText(logs.map(l => `[${l.time}] [${l.source}] ${l.text}`).join('\n'));
