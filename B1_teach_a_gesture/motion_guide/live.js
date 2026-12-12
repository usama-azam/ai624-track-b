// Live controller for B1_motion_guide_3d.html, served by python/live_web.py (which owns the board's USB port).
// Laptop layout: the 3D movement scene fills the left, the controller is on the right, no scrolling needed.
// Uses the guide's globals: G, pick, countdown, t0, resize, pretty.
(() => {
const api = (n, a = {}) => fetch('/api/' + n, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(a)}).then(r => r.json());
const idx = n => G.findIndex(g => g.name === n);
const nice = n => pretty(n);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const BASE10 = ["swipe_right", "swipe_left", "swipe_up", "swipe_down", "poke_right", "poke_left", "poke_up", "poke_down", "v_shape", "x_shape"];
const ABORT = 'aborted';

// ------------------------------------------------------------------ layout
const css = `body.lvmode{overflow:hidden;background:#eef3f8}body.lvmode>.wrap{display:none}
.lvgrid{display:grid;grid-template-columns:minmax(0,1fr) clamp(310px,32vw,420px);gap:10px;height:100vh;padding:10px;box-sizing:border-box}
.lvgrid .scene{height:100%;min-height:0}.lvgrid .scene #c{height:100%}
.lvright{display:flex;flex-direction:column;gap:8px;min-height:0;overflow:auto;color:#15203a}
.lv{border:2px solid #00979d;border-radius:12px;padding:10px 12px;background:#fff}
.lv h2{margin:0 0 6px;font-size:18px;display:flex;align-items:center;gap:6px}
.lv .row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;font-size:13px}
.lv select,.lv button{font:600 13px 'Segoe UI';padding:6px 9px;border-radius:8px;border:1px solid #00979d;background:#fff;color:#00979d;cursor:pointer}
.lv button.p{background:#00979d;color:#fff}.lv button.r{border-color:#d63b2f;color:#d63b2f}.lv button:disabled{opacity:.4;cursor:default}
.lv .msg{font-size:19px;font-weight:700;margin:8px 0 2px;line-height:1.25}.lv .sub{font-size:14px;color:#33415c;min-height:20px}
.lv .res{font-size:22px;font-weight:800;margin:6px 0;min-height:30px;line-height:1.2}.lv .ok{color:#0b8f4d}.lv .bad{color:#d63b2f}.lv .miss{color:#a07800}
.lv .stats{display:flex;gap:6px;flex-wrap:wrap}.lv .stats span{background:#f1f5fb;border-radius:8px;padding:3px 9px;font-size:13px}
.lv .prog{height:6px;background:#e5eaf3;border-radius:3px;margin-top:6px;overflow:hidden}.lv .prog i{display:block;height:100%;width:0;background:#00979d;transition:width .3s}
.lv .log{font:12px Consolas,monospace;color:#33415c;max-height:90px;overflow:auto;margin-top:6px;background:#f8fafc;border-radius:8px;padding:5px 7px}
.lv .dot{display:inline-block;width:10px;height:10px;border-radius:5px;background:#bbb}.lv .dot.on{background:#0b8f4d}
.lvcard{background:#fff;border-radius:12px;padding:8px 12px;font-size:13px}.lvcard h3{margin:0 0 4px;font-size:15px}.lvcard ol{margin:0;padding-left:18px}
.lvright .side{gap:6px}.lvright .big{font-size:22px;padding:4px}.lvright .btns button{padding:6px 8px;font-size:13px}
.lvright .facts{grid-template-columns:repeat(3,1fr)}.lvright .facts span{font-size:13px}.lvright .facts small{font-size:11px}
.lvover{position:absolute;left:50%;top:14px;transform:translateX(-50%);font:800 64px 'Segoe UI';color:#fff;text-shadow:0 2px 12px rgba(0,0,0,.6);pointer-events:none}
.lvover.go{color:#2fd3c9}.lvover.small{font-size:26px;top:20px;color:rgba(255,255,255,.85)}`;
document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`);

const box = document.createElement('div'); box.className = 'lv';
box.innerHTML = `<h2><span class="dot" id="lvdot"></span>Live with the board</h2>
<div class="row"><label>Base <select id="lvbase"><option value="10">10 gestures</option><option value="14">all 14</option></select></label>
<label>Tries <select id="lvreps"><option>1</option><option selected>2</option><option>3</option></select></label>
<label>Teach <select id="lvteach"><option value="all">all 6</option><option value="twists">2 twists</option><option value="none">none</option></select></label></div>
<div class="row" style="margin-top:6px"><button class="p" id="lvstart">Start</button><button id="lvpause" disabled>Pause</button>
<button id="lvredo" disabled>Redo (R)</button><button id="lvskip" disabled>Skip</button><button class="r" id="lvreset">Reset</button></div>
<div class="msg" id="lvmsg">Press Start.</div>
<div class="sub" id="lvsub">Each gesture: watch it once, then 3-2-1 and do it together with the animation on GO.</div>
<div class="res" id="lvres"></div>
<div class="stats" id="lvstats"></div><div class="prog"><i id="lvprog"></i></div><div class="log" id="lvlog"></div>`;

const practice = document.createElement('div'); practice.className = 'lvcard';
practice.innerHTML = `<div class="row" style="display:flex;gap:6px;align-items:center"><b>Practise:</b>
<select id="lvpick" style="flex:1;font:600 13px 'Segoe UI';padding:5px;border-radius:8px;border:1px solid #c9d3e6">${G.map((g, i) => `<option value="${i}">${pretty(g.name)}</option>`).join('')}</select></div>`;
const howCard = document.createElement('div'); howCard.className = 'lvcard';
howCard.append(document.getElementById('gname'), document.getElementById('how'));

const grid = document.createElement('div'); grid.className = 'lvgrid';
const scene = document.querySelector('.scene'), right = document.createElement('div'); right.className = 'lvright';
right.append(box, practice, document.querySelector('.side'), howCard);
grid.append(scene, right); document.body.prepend(grid); document.body.classList.add('lvmode');
const over = document.createElement('div'); over.className = 'lvover small'; scene.append(over);
new ResizeObserver(() => resize()).observe(scene); resize();
// big countdown over the scene, mirrored from the guide's phase box
const phaseEl = document.getElementById('phase');
new MutationObserver(() => { const t = phaseEl.textContent; const big = /^[123]…$|^GO!$/.test(t);
  over.textContent = big ? t.replace('…', '') : (lvRunning ? t : ''); over.className = 'lvover' + (big ? (t === 'GO!' ? ' go' : '') : ' small') })
  .observe(phaseEl, {childList: true, characterData: true, subtree: true});
const $ = id => document.getElementById(id);
$('lvpick').onchange = e => pick(+e.target.value);

// ------------------------------------------------------------------ helpers
const log = s => { $('lvlog').insertAdjacentHTML('afterbegin', `<div>${new Date().toLocaleTimeString()}  ${s}</div>`) };
const msg = (m, s = '') => { $('lvmsg').textContent = m; $('lvsub').innerHTML = s };
const res = (t, cls = '') => { $('lvres').className = 'res ' + cls; $('lvres').innerHTML = t };
let paused = false, redo = false, skip = false, prev = null, tok = null, lvRunning = false, boardFresh = false;
const S = {correct: 0, wrong: 0, missed: 0};
const stats = () => { $('lvstats').innerHTML = `<span>correct <b>${S.correct}</b></span><span>wrong <b>${S.wrong}</b></span><span>missed <b>${S.missed}</b></span>` };
const chk = t => { if (t.dead) throw ABORT };
const call = async (t, n, a) => { const r = await api(n, a); chk(t); return r };
async function gate(t) { while (paused) { chk(t); await sleep(150) } chk(t) }
async function hold(t, ms) { const end = performance.now() + ms; while (performance.now() < end || paused) { chk(t); if (redo || skip) return; await sleep(100) } }
function setPaused(p) { paused = p; $('lvpause').textContent = p ? 'Resume (space)' : 'Pause (space)'; $('lvpause').classList.toggle('p', p) }
function play(name) { const i = idx(name); pick(i); $('lvpick').value = i; countdown = 1; t0 = performance.now(); return G[i].dur }
async function watch(t, name) {
  if (prev === name) return; prev = name;
  const i = idx(name); pick(i); $('lvpick').value = i;
  msg('Watch: ' + nice(name), G[i].how[1] || G[i].how[0]); res('');
  await hold(t, (2.2 + G[i].dur) * 1000);
}

async function trial(t, phase, name, label) {
  for (;;) {
    await gate(t); skip = false; redo = false;
    await watch(t, name);
    msg(label + ': ' + nice(name), '3-2-1, then do it <b>with the animation on GO</b>. Hold still before and after.'); res('');
    const dur = play(name);
    const r = await call(t, 'trial', {phase, name, window: 4 + dur + 3});
    if (r.missed) { S.missed++; res('— not detected' + (r.rejected ? ' (too short/long)' : '') + '. Bigger and faster.', 'miss'); log(`${name}: missed`) }
    else if (r.correct) { S.correct++; res(`✔ correct <small>(p ${r.p.toFixed(2)}, ${r.dur_ms} ms)</small>`, 'ok'); log(`${name}: correct p=${r.p.toFixed(2)}`) }
    else { S.wrong++; res(`✘ board said ${nice(r.pred)} <small>(p ${r.p.toFixed(2)})</small>`, 'bad'); log(`${name}: board said ${r.pred}`) }
    stats(); $('lvredo').disabled = false;
    await hold(t, 2600);
    if (redo) { await call(t, 'undo', {phase}); if (r.missed) S.missed--; else if (r.correct) S.correct--; else S.wrong--; stats(); prev = null; log('redo'); continue }
    return r;
  }
}

async function teach(t, cls) {
  const name = G[cls].name;
  await gate(t); prev = null;
  msg('Teach the board: ' + nice(name), '5 examples. Watch it first.');
  await watch(t, name);
  const st = await call(t, 'teach_start', {cls});
  if (!st.ok) { res('board did not enter teaching mode', 'bad'); return }
  let got = 0;
  while (got < 5) {
    await gate(t);
    if (skip) { await call(t, 'cancel'); log('teaching skipped'); skip = false; return }
    msg(`Teach ${nice(name)}: example ${got + 1} of 5`, '3-2-1, then do it with the animation on GO.');
    const dur = play(name);
    const r = await call(t, 'teach_example', {window: 4 + dur + 4});
    if (r.ok) { got = r.example; res(`✔ example ${got}/5 captured (${r.dur_ms} ms)`, 'ok'); log(`${name} example ${got}/5`) }
    else { res(`— ${r.why}. Do it again.`, 'miss'); log(`${name}: ${r.why}`) }
    await hold(t, 1500);
  }
  msg('The board is training on ' + nice(name), 'Keep the board still. About 37 s, everything runs on the Nano.');
  const t1 = performance.now(), tm = setInterval(() => res(`training… ${((performance.now() - t1) / 1000).toFixed(0)} s`), 500);
  try { var tr = await call(t, 'teach_train') } finally { clearInterval(tm) }
  if (tr.ok) { res(`✔ trained in ${(tr.train_ms / 1000).toFixed(1)} s on the board (loss ${tr.loss.toFixed(3)})`, 'ok'); log(`trained ${name} ${(tr.train_ms / 1000).toFixed(1)} s`) }
  else res('training timed out', 'bad');
  await hold(t, 2500);
}

function uiIdle() {
  lvRunning = false; setPaused(false);
  ['lvstart', 'lvbase', 'lvreps', 'lvteach', 'lvpick'].forEach(i => $(i).disabled = false);
  ['lvpause', 'lvskip', 'lvredo'].forEach(i => $(i).disabled = true);
  over.textContent = '';
}

async function run() {
  const t = tok = {dead: false}; lvRunning = true;
  const base = $('lvbase').value === '14' ? G.slice(0, 14).map(g => g.name) : BASE10;
  const reps = +$('lvreps').value, tmode = $('lvteach').value;
  const taught = tmode === 'all' ? [14, 15, 16, 17, 18, 19] : tmode === 'twists' ? [18, 19] : [];
  const total = 1 + reps * base.length + taught.length * 4 + (taught.length ? base.length : 0) + (taught.includes(18) && taught.includes(19) ? 6 : 0);
  let done = 0; const step = () => { done++; $('lvprog').style.width = (100 * done / total) + '%' };
  ['lvstart', 'lvbase', 'lvreps', 'lvteach', 'lvpick'].forEach(i => $(i).disabled = true);
  ['lvpause', 'lvskip'].forEach(i => $(i).disabled = false);
  Object.assign(S, {correct: 0, wrong: 0, missed: 0}); stats(); prev = null; $('lvprog').style.width = '0';
  msg('Connecting to the board…'); const inf = await call(t, 'info');
  $('lvdot').classList.toggle('on', !!inf.ok); log(inf.ok ? `board ${inf.info.model}, budget ${inf.info.budget} B` : 'board did not answer');
  if (!boardFresh) { msg('Resetting the board to the pre-trained model…', 'About 25 s.'); res(''); const rs = await call(t, 'reset'); log(`board reset ${rs.seconds} s`) }
  boardFresh = false;
  // wait until the user holds the board
  setPaused(true); msg('Board ready. Pick it up and hold it as the guide shows.', 'Press <b>Resume</b> (or space) when you are ready.'); res('');
  await gate(t);
  msg('Hold the board STILL for 15 s', 'False-trigger test: any detection now is a false trigger.');
  const ts = performance.now(), tm = setInterval(() => res(`${Math.max(0, 15 - (performance.now() - ts) / 1000).toFixed(0)} s`), 300);
  let stl; try { stl = await call(t, 'still', {seconds: 15}) } finally { clearInterval(tm) }
  res(stl.detections ? `${stl.detections} false trigger(s)` : '✔ no false triggers', stl.detections ? 'bad' : 'ok'); log(`still test: ${stl.detections}`); step();
  await hold(t, 2000);
  const seq = []; for (let k = 0; k < reps; k++) base.forEach(n => seq.push(n));
  for (let i = 0; i < seq.length; i++) { await trial(t, 'base_before', seq[i], `Base ${i + 1}/${seq.length}`); skip = false; step() }
  for (const cls of taught) {
    await teach(t, cls); step();
    for (let k = 0; k < 3; k++) { await trial(t, 'taught_test', G[cls].name, `Taught test ${k + 1}/3`); skip = false; step() }
  }
  if (taught.length) for (let i = 0; i < base.length; i++) { await trial(t, 'base_after', base[i], `Forgetting ${i + 1}/${base.length}`); skip = false; step() }
  if (taught.includes(18) && taught.includes(19)) for (let k = 0; k < 6; k++) { await trial(t, 'mirror', k % 2 ? 'twist_ccw' : 'twist_cw', `Twist pair ${k + 1}/6`); skip = false; step() }
  msg('Saving the results…'); const sv = await call(t, 'save');
  const sm = sv.summary || {}, f = x => x ? `${x.correct}/${x.n} correct, ${x.missed} missed` : '–';
  msg('Done. Saved ' + sv.file, `Base before: ${f(sm.base_before)}<br>After teaching: ${f(sm.base_after)}<br>Taught: ${f(sm.taught_test)}` +
      (sm.mirror_confusion !== undefined ? `<br>Twist mirror: ${(sm.mirror_confusion * 100).toFixed(0)} %` : '') + `<br>Still: ${sv.still} false triggers`);
  res('✔ finished', 'ok'); uiIdle();
}

async function resetAll() {
  if (!confirm('Reset the live demo? The board goes back to the pre-trained model; results so far are kept as a _partial file.')) return;
  if (tok) tok.dead = true;
  setPaused(false); redo = skip = false;
  ['lvstart', 'lvpause', 'lvskip', 'lvredo', 'lvreset'].forEach(i => $(i).disabled = true);
  msg('Resetting the board…', 'If it was training, this waits until that finishes (up to ~40 s).'); res('');
  const r = await api('restart');
  boardFresh = !!(r && r.ok); Object.assign(S, {correct: 0, wrong: 0, missed: 0}); stats(); $('lvprog').style.width = '0'; prev = null;
  log(r && r.ok ? `reset done (${r.seconds} s)` : 'reset: board did not answer');
  uiIdle(); $('lvreset').disabled = false;
  msg(r && r.ok ? 'Reset done. Press Start for a new run.' : 'Reset failed: check the cable and the terminal.', ''); res('');
}

$('lvstart').onclick = () => run().catch(e => { if (e === ABORT) return; res('error: ' + e, 'bad'); log(String(e)); uiIdle() });
$('lvpause').onclick = () => { setPaused(!paused); log(paused ? 'paused' : 'resumed') };
$('lvredo').onclick = () => { redo = true };
$('lvskip').onclick = () => { skip = true };
$('lvreset').onclick = () => resetAll();
document.addEventListener('keydown', e => { if (e.target.tagName === 'SELECT') return;
  if (e.code === 'Space' && !$('lvpause').disabled) { e.preventDefault(); $('lvpause').click() }
  if ((e.key === 'r' || e.key === 'R') && !$('lvredo').disabled) $('lvredo').click() });
stats();
})();
