// Run with node tools/test_app.cjs; no browser dependencies required.
// A minimal DOM, a fake performance clock, stub timers and per-URL fetch routes stand in for the browser.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const path = require('path'), root = path.resolve(__dirname, '..');

function matches(node, selector) {
  if (selector.startsWith('#')) return node.attrs.id === selector.slice(1);
  if (selector.startsWith('.')) return node.className.split(' ').includes(selector.slice(1));
  if (selector.startsWith('[')) {
    const [name, value] = selector.slice(1, -1).split('=');
    return Object.hasOwn(node.attrs, name) && (value === undefined || node.attrs[name] === value);
  }
  return node.tag === selector;
}

class Node {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attrs = {};
    this.style = {};
    this.className = '';
    const node = this;
    this.classList = {
      toggle(name, force) {
        const set = new Set(node.className.split(' ').filter(Boolean));
        const on = force === undefined ? !set.has(name) : Boolean(force);
        if (on) set.add(name);
        else set.delete(name);
        node.className = [...set].join(' ');
        return on;
      },
      contains: name => node.className.split(' ').includes(name)
    };
  }
  append(...children) {
    for (const child of children) child.parent = this;
    this.children.push(...children);
  }
  replaceChildren(...children) {this.children = children;}
  setAttribute(k, v) {this.attrs[k] = String(v); if (k === 'class') this.className = String(v);}
  addEventListener(k, v) {
    if (k === 'click') this.onclick = v;
    else if (k === 'close') this.onClose = v;
    else this[k] = v;
  }
  click(event = {}) {
    if (this.disabled) return;
    this.clicked = true;
    return this.onclick?.(event);
  }
  remove() {this.parent.children = this.parent.children.filter(child => child !== this);}
  querySelectorAll(selector) {
    const found = [];
    for (const child of this.children) {
      if (matches(child, selector)) found.push(child);
      found.push(...child.querySelectorAll(selector));
    }
    return found;
  }
  querySelector(selector) {return this.querySelectorAll(selector)[0] ?? null;}
  reportValidity() {return Boolean(this.value);}
  showModal() {assert.equal(this.tag, 'dialog'); this.open = true;}
  close() {this.open = false; this.onClose?.();}
  pressEscape() {
    let prevented = false;
    this.cancel?.({preventDefault() {prevented = true;}});
    if (!prevented) this.close();
  }
  getBoundingClientRect() {return {left: 20, right: 340, top: 200, bottom: 360};}
}
const text = node => (node.textContent || '') + node.children.map(text).join('');

const studyData = {version: 2, fps: 5};
for (const [task, count] of [['q1', 3], ['q2', 4]]) {
  studyData[task] = Array.from({length: 10}, (_, i) => {
    const folder = `media/${task}/${i}`;
    return {id: task + '_' + i, meta: {scene: i}, video: {width: 900, height: 600, poster: folder + '/poster.png'},
      candidates: ['a3f9c1d2', 'bbe60a77', 'de2c9a24', 'ae7d92c6'].slice(0, count)
        .map(id => ({id, video: folder + '/' + id + '.mp4'}))};
  });
}
studyData.q3 = Array.from({length: 5}, (_, i) => {
  const id = 'q3_' + (i + 1);
  return {id, kind: 'video', meta: {scene: i},
    fps: 5, obs_frames: 10, actor: 7,
    video: {obs: `media/${id}/obs.mp4`, poster: `media/${id}/poster.png`, width: 900, height: 600},
    options: [7, 1, 9, 4, 2, 3, 5, 6, 8, 10, 11].map((slot, n) => ({slot, x: 50 + 75*n, y: 300, self: slot === 7}))};
});
// The quizzes have one public practice answer and five private answer keys.
const quizKeys = {select: {}, success: {}};
for (const task of ['select', 'success']) {
  studyData[task] = Array.from({length: 6}, (_, i) => {
    const id = task + '_' + i, tutorial = i === 0;
    const answer = task === 'select' ? {receiver: 8, probs: {6: 0.0613, 8: 0.927}}
      : {success: i % 2 === 0, prob: 1 - i / 8, receiver: {team: i % 2 ? 'red' : 'blue', number: 10}};
    answer.image = tutorial ? id + '.png' : 'data:image/png;base64,AQ==';
    if (!tutorial) quizKeys[task][id] = answer;
    return {id, tutorial, passer: 1, video: {src: id + '.mp4', poster: id + '.png'},
      ...(task === 'select' ? {options: [6, 8]} : {target: 10}), ...(tutorial ? {answer} : {})};
  });
}
const mp4 = () => ({ok: true, blob: async () => new Blob(['clip'], {type: 'video/mp4'})});
class Video extends Node {
  constructor() {super('video'); this.currentTime = 0; this.duration = 8;}
  set src(url) {
    assert.ok(url.startsWith('blob:'));
    this.objectUrl = url;
    queueMicrotask(() => {
      this.loadedmetadata?.();
      if (this.currentTime > 0) this.seeked?.();
    });
  }
  play() {this.playing = true; return Promise.resolve();}
  pause() {this.playing = false;}
}
const i18n = fs.readFileSync(path.join(root, 'static/i18n.js'), 'utf8').replace('export const strings', 'const strings');
const source = fs.readFileSync(path.join(root, 'static/app.js'), 'utf8').replace(/^import[\s\S]*?from ['"][^'"]+['"];\n/gm, '');
const bootAt = source.lastIndexOf('\ntry {');

const json = (status, body, headers = {}) => ({
  ok: status >= 200 && status < 300, status,
  headers: {get: name => headers[name.toLowerCase()] ?? null},
  json: async () => body
});

// storage stands for localStorage (shared by tabs), session for one tab's sessionStorage.
function createPage(search, storage = new Map(), session = new Map()) {
  const app = new Node('main');
  const fake = {now: 0, intervals: new Map(), timeouts: new Map(), nextId: 1};
  const listeners = {window: {}, document: {}};
  const calls = [], beacons = [], anchors = [], objectUrls = [];
  const routes = {
    './data/study.json': () => json(200, studyData),
    './api/log': () => json(500, {}),
    './api/state': () => json(200, {ok: true})
  };
  for (const scene of [...studyData.select, ...studyData.success]) routes['./' + scene.video.src] = mp4;
  for (const scene of studyData.q3) routes['./' + scene.video.obs] = mp4;
  for (const scene of [...studyData.q1, ...studyData.q2]) {
    for (const c of scene.candidates) routes['./' + c.video] = mp4;
  }
  const revoked = [];
  const document = {
    createElementNS: (_, tag) => new Node(tag),
    documentElement: {}, visibilityState: 'visible',
    querySelector: () => app,
    createElement: tag => {
      const node = tag === 'video' ? new Video() : new Node(tag);
      if (tag === 'a') anchors.push(node);
      return node;
    },
    addEventListener: (type, fn) => {listeners.document[type] = fn;}
  };
  const context = vm.createContext({
    assert, AbortController, AbortSignal, TextEncoder, URLSearchParams, Date, Math, Map, Set, JSON, Promise,
    Blob, Number, structuredClone, decodeURIComponent,
    setTimeout: (fn, ms) => {const id = fake.nextId++; fake.timeouts.set(id, {fn, ms}); return id;},
    clearTimeout: id => fake.timeouts.delete(id),
    performance: {now: () => fake.now},
    setInterval: fn => {const id = fake.nextId++; fake.intervals.set(id, fn); return id;},
    clearInterval: id => fake.intervals.delete(id),
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    location: {search}, document,
    localStorage: {getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v)},
    sessionStorage: {getItem: k => session.get(k) ?? null, setItem: (k, v) => session.set(k, v), removeItem: k => session.delete(k)},
    URL: {createObjectURL: blob => {objectUrls.push(blob); return 'blob:test-' + objectUrls.length;}, revokeObjectURL: url => revoked.push(url)},
    crypto: require('node:crypto').webcrypto,
    navigator: {userAgent: 'test', sendBeacon: (url, blob) => {beacons.push({url, blob}); return true;}},
    innerWidth: 1440, innerHeight: 900,
    matchMedia: () => ({matches: true}),
    addEventListener: (type, fn) => {listeners.window[type] = fn;},
    fetch: async (url, options = {}) => {
      calls.push({url, options});
      if (!routes[url]) throw new TypeError('Failed to fetch');
      return routes[url](options);
    },
    studyData, app, storage
  });
  const run = code => vm.runInContext(code, context);
  run(i18n);
  run(source.slice(0, bootAt));
  const saved = () => JSON.parse(storage.get('soccer-study-v4:' + run('pid')));
  const records = () => JSON.parse(storage.get('soccer-study-queue:' + run('pid')) || '[]');
  // Advance the fake clock, then fire the one-second display timers once.
  const advance = ms => {
    fake.now += ms;
    for (const fn of [...fake.intervals.values()]) fn();
  };
  // Run the pending setTimeout callbacks (state sync, URL revocation).
  const runTimeouts = () => {
    const pending = [...fake.timeouts.values()];
    fake.timeouts.clear();
    for (const {fn} of pending) fn();
  };
  const settle = () => new Promise(resolve => setImmediate(resolve));
  return {app, context, run, saved, records, fake, listeners, document, advance, runTimeouts, settle,
    routes, calls, beacons, anchors, objectUrls, revoked, session, storage,
    boot: () => run('(async()=>{' + source.slice(bootAt) + '})()')};
}

const taskIds = ['q1', 'q2', 'q3'];
const koTitles = ['실제 장면 맞추기 1', '실제 장면 맞추기 2', '선택 결과 시뮬레이션'];
const enTitles = ['Spot the real play 1', 'Spot the real play 2', 'What-if simulation'];
const submitEvent = {preventDefault() {}};

const loginForm = page => page.app.querySelector('.login-form');
const loginError = page => loginForm(page).querySelector('.form-error');

// Fill the login form and submit it. The /api/login route decides the answer.
async function submitLogin(page, id, password) {
  const form = loginForm(page);
  form.querySelector('#login-id').value = id;
  form.querySelector('#login-password').value = password;
  await form.onsubmit(submitEvent);
}

function participantRoute(page, {pid = 'pkimminsu001', state = null, created = true} = {}) {
  page.routes['./api/login'] = options => {
    const body = JSON.parse(options.body);
    page.lastLogin = body;
    return json(200, {role: 'participant', pid, token: pid + '.token', created, state});
  };
}

async function loginAs(page, id, options) {
  participantRoute(page, options);
  await submitLogin(page, id, '1234');
}

function agree(page) {
  const form = page.app.querySelector('.start-form');
  form.querySelector('.agree-check').checked = true;
  form.onsubmit(submitEvent);
}

const navItems = page => page.app.querySelector('.nav').children;
const navTab = (page, id) => navItems(page)[['select', 'success', ...taskIds, 'survey', 'history'].indexOf(id)];
const navCounts = page => navItems(page).slice(2, 5).map(item => item.querySelector('.nav-count').textContent);
const cards = page => page.app.querySelector('.scene-grid').children;
// The task submission control appears on both scenes and the grid.
const next = page => page.app.querySelector('.submit');
const stepPrev = page => page.app.querySelector('.step-prev');
const stepNext = page => page.app.querySelector('.step-next');
const timerText = page => page.app.querySelector('.timer-text').textContent;
const back = page => page.app.querySelector('.crumb-link').click();
const entry = (page, task, id) => page.saved().items[task][id];

function openTab(page, id) {
  navTab(page, id).click();
}

// Click thumbnail n. The first click in a category shows the instructions; OK opens the item.
function openItem(page, n) {
  cards(page)[n - 1].click();
  if (page.saved().screen === 'intro') page.app.querySelector('.intro-ok').click();
  const {screen, task, scene, order} = page.saved();
  assert.equal(screen, 'item');
  assert.equal(scene, order[task][n - 1]);
  return scene;
}

function selects(page) {
  return page.app.querySelector('.candidate-grid').children.map(card => card.querySelector('.rank-select'));
}

function setRank(page, index, rank) {
  const select = selects(page)[index];
  select.value = rank ? String(rank) : '';
  select.change();
}

function confidence(page, value) {
  page.app.querySelector('.confidence').querySelector('.rating-buttons').children[value - 1].click();
}

function rankAll(page, ranks = selects(page).length === 3 ? [2, 1, 3] : [3, 1, 4, 2]) {
  ranks.forEach((rank, i) => setRank(page, i, rank));
  confidence(page, 4);
}

// 나가기 in the sidebar or the phone top bar.
function leave(page) {
  page.app.querySelector('.end-link').click();
}

function stubGeneration(page, respond = response => response) {
  let count = 0;
  page.routes['./api/cond/generate'] = options => {
    assert.equal(options.method, 'POST');
    const {target, scene_id} = JSON.parse(options.body);
    assert.deepStrictEqual(JSON.parse(options.body), {pid: page.run('pid'), scene_id: page.saved().scene, target});
    assert.ok(studyData.q3.find(scene => scene.id === scene_id).options.some(o => o.slot === target));
    const id = 'gen-' + ++count;
    page.routes['./api/cond/job?id=' + id] = () => json(200, {stage: 'done', generator: 'model', stage_ms: {infer: 80, render: 90}});
    page.routes['./api/cond/video/' + id] = mp4;
    return respond(json(200, {job_id: id}));
  };
}
const choices = page => page.app.querySelector('.receiver-buttons').children;
const player = page => page.app.querySelector('video');
const redoPick = page => page.app.querySelector('.pick-redo');
const nextPick = page => page.app.querySelector('.pick-next');
// The paused decision frame of the open Q5 scene. Next pick first confirms an answered pending pick.
async function decision(page) {
  await page.settle();
  if (!nextPick(page).disabled) {
    nextPick(page).click();
    await page.settle();
    assert.equal(player(page).currentTime, 1.9);
  } else {
    player(page).ended();
  }
}
async function generateItem(page) {
  await decision(page);
  await choices(page)[2].click();
}
function rate(page, field, score) {
  const rating = page.app.querySelector('.ratings').children[field];
  rating.querySelector('.rating-buttons').children[score - 1].click();
}
const pickChips = page => page.app.querySelector('.choice-row').children;
const chipText = chip => chip.children.map(part => part.textContent).join(' ');
const legends = page => page.app.querySelector('.ratings').children.map(field => field.querySelector('legend').textContent);
const chosen = fields => fields.map(f => f.querySelector('.rating-buttons').children.findIndex(b => b.classList.contains('selected')) + 1);
const shownRatings = page => chosen(page.app.querySelector('.ratings').children);
// Different picks in the open Q5 scene (player buttons 2, 3, 4 = slots 9, 4, 2), each answered. Picks 1 and 2 are
// confirmed with Next pick. The third has no Next pick and counts once answered.
async function completeScene(page, buttons = [2, 3, 4], scores = [4, 3]) {
  for (const i of buttons) {
    await decision(page);
    await choices(page)[i].click();
    await page.settle();
    scores.forEach((score, field) => rate(page, field, score));
    if (!nextPick(page).disabled) nextPick(page).click();
  }
}

const submits = (page, task) => page.records().filter(record => record.type === 'submit' && (!task || record.task === task));
const visits = page => page.records().filter(record => record.type === 'visit');

async function finishRemaining(page, fromGrid = false) {
  const task = page.saved().task;
  openTab(page, task);
  for (let i = 0; i < cards(page).length; i++) {
    if (cards(page)[i].classList.contains('done')) continue;
    openItem(page, i + 1);
    if (task === 'q3') await completeScene(page, [2, 3, 4], [5, 5]);
    else rankAll(page);
    back(page);
  }
  if (!fromGrid) openItem(page, 1);
  assert.equal(next(page).disabled, false);
  next(page).click();
  page.app.querySelector('.confirm-submit').click();
}

async function testSeedAndThumbnails() {
  const page = createPage('?pid=TEST');
  await page.boot();
  const other = createPage('?pid=OTHER');
  const english = createPage('?pid=TEST&lang=en');
  await other.boot();
  await english.boot();
  assert.deepStrictEqual(page.saved().order, english.saved().order);
  assert.notDeepStrictEqual(page.saved().order.candidates, other.saved().order.candidates);
  for (const task of taskIds) {
    openTab(page, task);
    openTab(english, task);
    cards(page).forEach((card, i) => {
      const id = page.saved().order[task][i];
      const scene = studyData[task].find(scene => scene.id === id);
      assert.equal(card.querySelector('img').attrs.src, scene.video.poster);
      assert.equal(text(card.querySelector('.scene-info')), '장면 ' + (i + 1));
      assert.equal(text(cards(english)[i].querySelector('.scene-info')), 'Scene ' + (i + 1));
    });
  }
  console.log('PASS: seeded participant orders, poster thumbnails and scene numbers in both languages');
}

async function testLoginScreen() {
  const page = createPage('');
  await page.boot();
  const form = loginForm(page);
  assert.equal(form.querySelector('h1').textContent, '로그인');
  // The hint lives in the field: placeholder and aria-label, with an icon. No card around the form.
  assert.deepStrictEqual(['#login-id', '#login-password'].map(id => [form.querySelector(id).attrs.placeholder, form.querySelector(id).attrs['aria-label']]),
    [['아이디 (본인 이름)', '아이디 (본인 이름)'], ['비밀번호 (휴대전화 뒤 네 자리)', '비밀번호 (휴대전화 뒤 네 자리)']]);
  assert.deepStrictEqual(form.querySelectorAll('.field').map(field => field.querySelector('.field-icon').innerHTML.startsWith('<svg')), [true, true]);
  assert.ok(page.app.querySelector('.login-icon').innerHTML.startsWith('<svg'));
  assert.equal(page.app.querySelector('.panel'), null);
  // The brand sits beside the form, on the navy panel.
  assert.equal(text(page.app.querySelector('.brand-title')), 'AI618. Team 3 Project : Generative Forecasting and Counterfactual Simulation of Soccer Plays');
  const password = form.querySelector('#login-password');
  assert.deepStrictEqual(['type', 'inputmode', 'autocomplete', 'maxlength', 'pattern'].map(name => password.attrs[name]),
    ['password', 'numeric', 'current-password', '4', '[0-9]{4}']);
  assert.equal(form.querySelector('#login-id').attrs.maxlength, '40');
  assert.equal(form.querySelector('.primary').textContent, '로그인');
  assert.equal(page.app.querySelector('.consent-text'), null, 'consent comes after login');
  assert.ok(loginError(page).hidden);
  // Checked in the browser first: no request for a blank id or a malformed password.
  await submitLogin(page, '   ', '1234');
  await submitLogin(page, '김 민수', '12a4');
  assert.equal(loginError(page).textContent, '비밀번호는 숫자 네 자리입니다.');
  assert.ok(!page.calls.some(call => call.url === './api/login'));
  // Server answers map to one short line each. The button is off while the request runs.
  for (const [status, body, message] of [
      [401, {error: 'wrong_password'}, '비밀번호가 맞지 않습니다.'],
      [429, {error: 'locked'}, '여러 번 틀려 잠시 막혔습니다. 5분 뒤 다시 시도하세요.'],
      [400, {error: 'invalid'}, '비밀번호는 숫자 네 자리입니다.'],
      [500, {error: 'Could not save account'}, '서버에 연결하지 못했습니다.']
    ]) {
    let answer;
    page.routes['./api/login'] = () => new Promise(resolve => {answer = () => resolve(json(status, body));});
    const pending = submitLogin(page, '김 민수', '1234');
    await page.settle();
    assert.ok(form.querySelector('.primary').disabled, 'busy while waiting');
    answer();
    await pending;
    assert.equal(loginError(page).textContent, message);
    assert.equal(loginError(page).hidden, false);
    assert.equal(form.querySelector('.primary').disabled, false);
    assert.equal(page.app.querySelector('.login-form'), form, 'still on the login screen');
  }
  delete page.routes['./api/login'];
  await submitLogin(page, '김 민수', '1234');
  assert.equal(loginError(page).textContent, '서버에 연결하지 못했습니다.');
  assert.equal(page.session.size, 0);

  const en = createPage('?lang=en');
  await en.boot();
  assert.equal(loginForm(en).querySelector('h1').textContent, 'Log in');
  en.routes['./api/login'] = () => json(401, {error: 'wrong_password'});
  await submitLogin(en, 'Sam', '0000');
  assert.equal(loginError(en).textContent, 'The password does not match.');
  console.log('PASS: login screen fields, client checks, error lines for 401/429/400/network, busy button');
}

async function testConsentShellAndIntro() {
  const storage = new Map();
  const page = createPage('', storage);
  await page.boot();
  await loginAs(page, '  김 민수  ', {pid: 'pkimminsu001'});
  assert.deepStrictEqual(page.lastLogin, {id: '김 민수', password: '1234'});
  assert.deepStrictEqual(JSON.parse(page.session.get('soccer-study-session')),
    {role: 'participant', pid: 'pkimminsu001', token: 'pkimminsu001.token', id: '김 민수'});
  // First login: consent without a name field. Nothing starts until the box is checked.
  const form = page.app.querySelector('.start-form');
  assert.equal(form.querySelector('h1').textContent, '연구 참여 동의서');
  assert.equal(form.querySelector('#name'), null);
  assert.equal(form.querySelector('.primary').textContent, '동의하고 시작');
  form.querySelector('.agree-check').checked = false;
  form.onsubmit(submitEvent);
  assert.equal(page.app.querySelector('.start-form'), form);
  assert.deepStrictEqual(page.records(), []);
  agree(page);
  const consent = page.records().find(record => record.task === 'consent');
  assert.equal(consent.type, 'consent');
  assert.equal(consent.consent_version, 'v5');
  assert.equal(consent.name, '김 민수');
  assert.equal(consent.pid, 'pkimminsu001');
  const pid = page.run('pid');
  assert.equal(pid, 'pkimminsu001');
  assert.equal(storage.get('soccer-study-names'), undefined);

  // Default tab: the first category not fully done, straight to its grid. No instructions on tab open.
  let state = page.saved();
  assert.deepStrictEqual([state.screen, state.task], ['category', 'select']);
  assert.equal(page.app.querySelector('.title-row').querySelector('h1').textContent, '패스 선택 예측');
  openTab(page, 'q1');
  assert.equal(cards(page).length, 10);
  assert.equal(page.app.querySelector('.intro-ok'), null);
  assert.deepStrictEqual(state.task_order, [], 'a category counts as started at its first thumbnail click');

  // Sidebar: name, End, four tabs with done counts, History without a count.
  assert.equal(page.app.querySelector('.who-name').textContent, '김 민수');
  assert.equal(page.app.querySelector('.end-link').textContent, '나가기');
  assert.deepStrictEqual(navItems(page).map(item => item.querySelector('.nav-label').textContent), ['패스 선택 예측', '패스 성공 예측', ...koTitles, '최종 설문', 'History']);
  assert.ok(navItems(page).every(item => item.querySelector('.nav-icon').innerHTML.startsWith('<svg')));
  assert.deepStrictEqual(navCounts(page), ['0/10', '0/10', '0/5']);
  assert.equal(navTab(page, 'history').querySelector('.nav-count'), null);
  assert.equal(navTab(page, 'survey').querySelector('.nav-count').textContent, '');
  assert.deepStrictEqual(navItems(page).map(item => item.attrs['aria-current'] ?? ''), ['', '', 'page', '', '', '', '']);

  // The guide stays beside the grid (sidebar), and folds behind a button on phones.
  const sideGuide = page.app.querySelector('.side-guide');
  assert.equal(sideGuide.querySelector('h2').textContent, '가이드');
  assert.equal(sideGuide.querySelector('.steps').children.length, 4);
  assert.equal(page.app.querySelector('.guide-panel').querySelector('.steps').children.length, 4);
  assert.equal(page.app.querySelector('.title-row').querySelector('.guide-toggle').textContent, '가이드');

  // Tabs go straight to the grid, also for a category never opened.
  openTab(page, 'q2');
  assert.equal(cards(page).length, 10);
  assert.equal(page.app.querySelector('.intro-ok'), null);
  openTab(page, 'history');
  assert.equal(page.app.querySelector('.page-title').textContent, 'History');
  assert.equal(page.app.querySelector('.empty').textContent, '아직 제출한 답이 없습니다.');
  assert.equal(page.app.querySelector('.side-guide'), null);

  // The first thumbnail click in a category shows the instructions. OK opens the clicked item.
  openTab(page, 'q2');
  const q2Order = page.saved().order.q2;
  cards(page)[2].click();
  state = page.saved();
  assert.deepStrictEqual([state.screen, state.task, state.scene], ['intro', 'q2', q2Order[2]]);
  assert.equal(page.app.querySelector('.page-title').textContent, koTitles[1]);
  assert.equal(page.app.querySelector('.steps').children.length, 4);
  assert.equal(page.app.querySelector('.intro-ok').textContent, '확인');
  assert.equal(page.app.querySelector('.side-guide'), null, 'no duplicate guide beside the instructions');
  assert.deepStrictEqual(state.task_order, ['q2']);
  assert.deepStrictEqual(state.item_order, [], 'the item opens only after OK');
  page.app.querySelector('.intro-ok').click();
  state = page.saved();
  assert.deepStrictEqual([state.screen, state.task, state.scene], ['item', 'q2', q2Order[2]]);
  assert.equal(page.app.querySelector('.crumb-current').textContent, '장면 3');
  assert.deepStrictEqual(state.intro_seen, {q2: true});
  // Only once per category.
  back(page);
  cards(page)[0].click();
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', q2Order[0]]);
  // Leaving the instructions without OK shows them again on the next click. Other categories have their own.
  openTab(page, 'q1');
  cards(page)[4].click();
  assert.equal(page.saved().screen, 'intro');
  openTab(page, 'q1');
  assert.equal(page.saved().screen, 'category');
  cards(page)[0].click();
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['intro', page.saved().order.q1[0]]);
  page.app.querySelector('.intro-ok').click();
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', page.saved().order.q1[0]]);
  assert.deepStrictEqual(page.saved().intro_seen, {q2: true, q1: true});
  assert.deepStrictEqual(page.saved().task_order, ['q2', 'q1']);

  // Direct pid: no name in the sidebar, End is still there. English labels.
  const direct = createPage('?pid=DIRECT&lang=en');
  await direct.boot();
  assert.equal(direct.app.querySelector('.who-name'), null);
  assert.equal(direct.app.querySelector('.end-link').textContent, 'Log out');
  const fullTitle = 'AI618. Team 3 Project : Generative Forecasting and Counterfactual Simulation of Soccer Plays';
  assert.equal(text(direct.app.querySelector('.brand-title')), fullTitle);
  assert.deepStrictEqual(['.brand-course', '.brand-name'].map(cls => direct.app.querySelector(cls).textContent),
    ['AI618. Team 3 Project', 'Generative Forecasting and Counterfactual Simulation of Soccer Plays']);
  assert.equal(direct.run('document.title'), fullTitle);
  assert.equal(text(page.app.querySelector('.brand-title')), fullTitle, 'same title in Korean');
  assert.deepStrictEqual(navItems(direct).map(item => item.querySelector('.nav-label').textContent), ['Who gets the pass', 'Will the pass work', ...enTitles, 'Final survey', 'History']);
  assert.strictEqual(direct.saved().name, null);
  console.log('PASS: consent, sidebar tabs and counts, tabs open the grid, instructions on the first thumbnail click per category, OK opens the clicked item');
}

async function testDropdownRanking() {
  const page = createPage('?pid=DROP');
  await page.boot();
  openTab(page, 'q2');
  const id = openItem(page, 2);
  const order = page.saved().order.candidates[id];
  // Header: breadcrumb and timer, no instruction line, counter or Exit.
  assert.equal(page.app.querySelector('.crumb-link').textContent, koTitles[1]);
  assert.equal(page.app.querySelector('.crumb-current').textContent, '장면 2');
  assert.equal(timerText(page), '0:00');
  for (const gone of ['.instruction', '.counter', '.exit-button', '.topbar']) assert.equal(page.app.querySelector(gone), null);
  assert.ok(!text(page.app).includes('실제 같은 순서대로'));

  const options = selects(page)[0].children.map(option => [option.attrs.value, option.textContent]);
  assert.deepStrictEqual(options, [['', '순위 선택'], ['1', '1위'], ['2', '2위'], ['3', '3위'], ['4', '4위']]);
  const values = () => selects(page).map(select => select.value);
  const ranks = () => page.saved().items.q2[id].draft.ranks;
  assert.ok(next(page).disabled);
  setRank(page, 0, 1);
  setRank(page, 1, 2);
  setRank(page, 2, 3);
  confidence(page, 4);
  assert.equal(page.saved().items.q2[id].draft.confidence, null);
  assert.ok(next(page).disabled, 'three of four ranked');
  assert.deepStrictEqual(values(), ['1', '2', '3', '']);
  // D takes 1st from A. A had no other rank to give back, so A is cleared.
  setRank(page, 3, 1);
  assert.deepStrictEqual(ranks(), {[order[1]]: 2, [order[2]]: 3, [order[3]]: 1});
  assert.equal(selects(page)[0].value, '');
  assert.ok(next(page).disabled);
  // A takes 2nd from B. B gets A's previous rank, which is none.
  setRank(page, 0, 2);
  assert.equal(selects(page)[1].value, '');
  setRank(page, 1, 4);
  assert.ok(next(page).disabled, 'confidence required after ranking');
  confidence(page, 4);
  // Each confidence score shows its meaning next to its number.
  const levels = Array.from(page.app.querySelector('.confidence').querySelector('.rating-buttons').children, text);
  assert.equal(levels.length, 5);
  assert.equal(levels[0], '1전혀 모르겠어서 랜덤으로 선택함');
  assert.equal(levels[4], '51위가 실제 장면이라고 생각하고, 나머지 순위도 맞게 정했다고 생각함');
  // A swap between two ranked candidates keeps every rank distinct.
  setRank(page, 2, 4);
  assert.deepStrictEqual(selects(page).map(select => select.value), ['2', '3', '4', '1']);
  assert.ok(selects(page).every(select => select.classList.contains('has-rank')));
  assert.equal(navCounts(page)[1], '1/10');
  setRank(page, 0, null);
  assert.ok(next(page).disabled, 'clearing a rank blocks Next');
  setRank(page, 0, 2);
  assert.equal(navCounts(page)[1], '1/10');
  const events = page.saved().items.q2[id].draft.rank_events;
  assert.deepStrictEqual(events.map(({candidate, rank, prev}) => [candidate, rank, prev]), [
    [order[0], 1, null], [order[1], 2, null], [order[2], 3, null],
    [order[3], 1, null], [order[0], null, 1],
    [order[0], 2, null], [order[1], null, 2],
    [order[1], 4, null],
    [order[2], 4, 3], [order[1], 3, 4],
    [order[0], null, 2],
    [order[0], 2, null]
  ]);
  assert.ok(events.every(event => Object.keys(event).join() === 'candidate,rank,prev,t' && event.t === 0));

  // Each clip's own select ranks it: B takes 1st from D, which gets B's 3rd.
  assert.deepStrictEqual(selects(page).map(select => select.attrs['aria-label']), ['A 순위', 'B 순위', 'C 순위', 'D 순위']);
  setRank(page, 1, 1);
  assert.deepStrictEqual(values(), ['2', '1', '4', '3']);

  assert.ok(next(page).disabled);
  await finishRemaining(page, true);
  const record = submits(page)[1];
  assert.equal(record.type, 'submit');
  assert.equal(record.task, 'q2');
  assert.equal(record.scene_id, id);
  assert.equal(record.item_index, 1);
  assert.equal(record.item_number, 2);
  assert.equal(record.revision, 1);
  assert.equal(record.record_id, page.saved().session_id + ':task_submit:q2:' + id);
  assert.deepStrictEqual(record.display_order, order);
  assert.deepStrictEqual(record.ranking, [order[1], order[0], order[3], order[2]]);
  assert.deepStrictEqual(record.ranks, {[order[0]]: 2, [order[1]]: 1, [order[2]]: 4, [order[3]]: 3});
  assert.equal(record.rank_events.length, 14);
  assert.equal(record.confidence, 4);
  assert.equal(record.layout, 'list');
  assert.deepStrictEqual(record.study_order, page.saved().order);
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['category', 'q3']);
  assert.deepStrictEqual(navCounts(page), ['0/10', '제출 완료', '0/5']);
  console.log('PASS: dropdown ranks swap, 제출 needs distinct ranks, rank_events, one select per clip, ranking record');
}

// Q3 and Q4 show every clip in one column with its own player and rank, on phones and wide screens alike.
async function testRankList() {
  for (const [task, width] of [['q1', 1440], ['q1', 390], ['q2', 1440], ['q2', 390]]) {
    const page = createPage('?pid=RANKLIST');
    page.context.matchMedia = () => ({matches: width >= 900});
    await page.boot();
    openTab(page, task);
    const id = openItem(page, 1);
    await page.settle();
    const order = page.saved().order.candidates[id];
    const cards = page.app.querySelector('.candidate-grid').children;
    assert.equal(cards.length, task === 'q1' ? 3 : 4);
    for (const [i, card] of cards.entries()) {
      for (const part of ['video', '.transport', '.rank-track', '.play-time', '.rank-select']) {
        assert.equal(card.querySelectorAll(part).length, 1, part);
      }
      assert.equal(card.querySelector('.candidate-letter').textContent, 'ABCD'[i]);
      assert.equal(card.querySelector('.transport').attrs['aria-label'], 'ABCD'[i] + ' 재생');
    }
    for (const gone of ['.tabs', '.mobile-rank', '.carousel-prev', '.carousel-next']) assert.equal(page.app.querySelector(gone), null);
    const videos = cards.map(card => card.querySelector('video'));
    const play = i => cards[i].querySelector('.transport');
    assert.ok(videos.every(video => !video.playing), 'nothing plays before the participant presses play');
    // One clip plays at a time: starting another pauses the playing one. A tap on the clip works like its button.
    play(1).click();
    assert.deepStrictEqual(videos.map(v => Boolean(v.playing)), videos.map((_, i) => i === 1));
    videos[1].currentTime = 3;
    page.advance(100);
    play(2).click();
    assert.deepStrictEqual(videos.map(v => Boolean(v.playing)), videos.map((_, i) => i === 2));
    videos[0].click();
    assert.deepStrictEqual(videos.map(v => Boolean(v.playing)), videos.map((_, i) => i === 0));
    assert.equal(cards[1].querySelector('.play-time').textContent, '0:03 / 0:08');
    rankAll(page);
    const draft = page.saved().items[task][id].draft;
    assert.equal(draft.layout, 'list');
    assert.deepStrictEqual(draft.play_events.map(e => [e.type, e.candidate, e.time, e.automatic ?? false]), [
      ['play', order[1], 0, false], ['pause', order[1], 3, true], ['play', order[2], 0, false],
      ['pause', order[2], 0, true], ['play', order[0], 0, false]
    ]);
  }
  console.log('PASS: Q3/Q4 one column, a player and rank per clip, no autoplay, one clip at a time, per-clip play events');
}

async function testRankPlayback() {
  for (const task of ['q1', 'q2']) {
    const page = createPage('?pid=PLAY');
    await page.boot();
    openTab(page, task);
    const id = openItem(page, 1);
    await page.settle();
    const videos = page.app.querySelectorAll('video');
    const toggles = page.app.querySelectorAll('.transport');
    const tracks = page.app.querySelectorAll('.rank-track');
    const times = () => page.app.querySelectorAll('.play-time').map(t => t.textContent);
    const urls = videos.map(v => v.objectUrl);
    assert.equal(videos.length, task === 'q1' ? 3 : 4);
    assert.ok(videos.every(v => !v.playing && v.muted && 'playsinline' in v.attrs));
    const scene = studyData[task].find(scene => scene.id === id);
    const order = page.saved().order.candidates[id];
    assert.deepStrictEqual(page.calls.filter(c => c.url.endsWith('.mp4')).map(c => c.url),
      order.map(id => './' + scene.candidates.find(c => c.id === id).video));
    // Each clip keeps its own position.
    toggles[0].click();
    videos[0].currentTime = 2;
    page.advance(100);
    assert.deepStrictEqual(times(), ['0:02 / 0:08', ...Array(videos.length - 1).fill('0:00 / 0:08')]);
    toggles[0].click();
    assert.ok(videos.every(v => !v.playing));
    tracks[1].value = '5.5';
    tracks[1].oninput();
    tracks[1].onchange();
    assert.equal(videos[1].currentTime, 5.5);
    assert.equal(videos[0].currentTime, 2);
    // The end frame stays, the button turns into replay, and replay starts over.
    toggles[1].click();
    videos[1].ended();
    assert.ok(!videos[1].playing && videos[1].currentTime === 8);
    assert.equal(times()[1], '0:08 / 0:08');
    assert.equal(toggles[1].attrs['aria-label'], 'B 다시 재생');
    toggles[1].click();
    assert.ok(videos[1].playing && videos[1].currentTime === 0);
    const events = entry(page, task, id).draft.play_events;
    assert.deepStrictEqual(events.map(e => [e.type, e.candidate, e.time]), [
      ['play', order[0], 0], ['pause', order[0], 2], ['seek', order[1], 5.5], ['play', order[1], 5.5], ['replay', order[1], 0]
    ]);
    rankAll(page);
    stepNext(page).click();
    assert.equal(entry(page, task, id).draft.confidence, 4);
    assert.deepStrictEqual(page.revoked, urls);
    back(page); // Navigate before the following scene's loads finish.
    await page.settle();
    assert.equal(page.objectUrls.length, urls.length);
  }
  console.log('PASS: Q3/Q4 blob playback, per-clip play/pause/seek, end frame, replay, events and URL cleanup');
}

async function testTimer() {
  const storage = new Map();
  let page = createPage('?pid=TIMER', storage);
  await page.boot();
  openTab(page, 'q1');
  page.advance(30000);
  const first = openItem(page, 1);
  assert.equal(timerText(page), '0:00', 'time on the grid does not count');
  for (let i = 0; i < 5; i++) page.advance(1000);
  assert.equal(timerText(page), '0:05');
  assert.equal(entry(page, 'q1', first).time_ms, 5000, 'saved every few seconds while running');
  // A hidden tab pauses the timer.
  page.document.visibilityState = 'hidden';
  page.listeners.document.visibilitychange();
  page.advance(10000);
  assert.equal(timerText(page), '0:05');
  page.document.visibilityState = 'visible';
  page.listeners.document.visibilitychange();
  page.advance(2000);
  assert.equal(timerText(page), '0:07');
  // pagehide pauses and saves. A page restored from the back-forward cache resumes.
  page.listeners.window.pagehide();
  assert.equal(entry(page, 'q1', first).time_ms, 7000);
  page.advance(3000);
  page.listeners.window.pageshow({persisted: true});
  page.advance(1000);
  assert.equal(timerText(page), '0:08');
  // Leaving without submitting records a visit and stops the timer.
  back(page);
  assert.equal(page.saved().screen, 'category');
  assert.deepStrictEqual(visits(page).at(-1), {...visits(page).at(-1),
    type: 'visit', task: 'q1', scene_id: first, item_number: 1, revision: 0, t_visit_ms: 8000, t_item_ms: 8000});
  assert.equal(visits(page).at(-1).record_id, page.saved().session_id + ':visit:1');
  assert.equal(cards(page)[0].querySelector('.scene-badge').textContent, '0:08');
  assert.equal(cards(page)[0].querySelector('.scene-bar'), null);
  page.advance(60000);
  // Returning continues from the stored value.
  openItem(page, 1);
  assert.equal(timerText(page), '0:08');
  page.advance(4000);
  assert.equal(timerText(page), '0:12');
  rankAll(page);
  stepNext(page).click();
  const record = visits(page).at(-1);
  assert.equal(record.t_item_ms, 12000);
  assert.equal(record.t_visit_ms, 4000);
  assert.equal(entry(page, 'q1', first).visits, 2);
  assert.ok(entry(page, 'q1', first).draft.rank_events.every(event => event.t === 12000));
  const second = page.saved().scene;
  assert.equal(second, page.saved().order.q1[1]);
  assert.equal(timerText(page), '0:00');
  page.advance(3000);
  page.listeners.window.pagehide();
  // Reload: the times survive, the visit left open by the closed page is recorded, and the same item opens again.
  page = createPage('?pid=TIMER', storage);
  await page.boot();
  assert.deepStrictEqual(visits(page).at(-1), {...visits(page).at(-1),
    task: 'q1', scene_id: second, item_number: 2, t_visit_ms: 3000, t_item_ms: 3000});
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', second]);
  assert.equal(timerText(page), '0:03');
  page.advance(2000);
  assert.equal(timerText(page), '0:05');
  back(page);
  assert.equal(entry(page, 'q1', first).time_ms, 12000);
  assert.equal(cards(page)[0].querySelector('.scene-badge').textContent, '완료 · 0:12');
  assert.ok(cards(page)[0].querySelector('.scene-bar'), 'done: accent bar along the thumbnail');
  console.log('PASS: per-item timer counts only on its visible page, pauses on hide, continues across visits and reloads');
}

async function testTaskConfirmation() {
  const page = createPage('');
  await page.boot();
  await loginAs(page, 'Kim', {pid: 'ptestconfirm'});
  agree(page);
  openTab(page, 'q1');
  const peer = createPage('', page.storage, new Map(page.session));
  await peer.boot();
  openItem(peer, 3);
  const order = page.saved().order.q1;
  for (let i = 0; i < order.length; i++) {
    openItem(page, i + 1);
    page.advance(1000 + i);
    rankAll(page);
    assert.equal(next(page).disabled, i < 9);
    assert.equal(navCounts(page)[0], (i + 1) + '/10');
    back(page);
    assert.ok(cards(page)[i].querySelector('.scene-bar'));
    assert.equal(page.app.querySelector('.grid-progress').textContent, (i + 1) + '/10');
  }
  next(page).click();
  assert.ok(text(page.app).includes('제출하면 이 과제의 답을 바꿀 수 없습니다.'));
  page.app.querySelector('.cancel-submit').click();
  assert.equal(submits(page).length, 0);
  openItem(page, 2);
  setRank(page, 0, null);
  assert.equal(navCounts(page)[0], '9/10');
  assert.ok(next(page).disabled);
  setRank(page, 0, 2);
  next(page).click();
  page.app.querySelector('.confirm-submit').click();
  const state = page.saved();
  assert.equal(state.task, 'q2');
  const marker = page.records().at(-1);
  assert.deepStrictEqual(marker.scene_ids, order);
  assert.equal(marker.type, 'task_submit');
  assert.equal(marker.task, 'q1');
  assert.equal(marker.t_task_ms, 10045);
  const batch = page.records().slice(-11, -1);
  assert.deepStrictEqual(batch.map(r => r.scene_id), order);
  batch.forEach((r, i) => {
    assert.deepStrictEqual([r.type, r.item_index, r.item_number, r.revision, r.t_item_ms, r.visits],
      ['submit', i, i + 1, 1, 1000 + i, i === 1 ? 2 : 1]);
    assert.equal(r.t_visit_ms, i === 1 ? 0 : 1000 + i);
    assert.ok(Array.isArray(r.play_events));
  });
  assert.ok(Date.parse(state.submitted_tasks.q1));
  assert.deepStrictEqual(JSON.parse(stateCalls(page).at(-1).options.body).state, state);
  peer.listeners.window.storage({key: 'soccer-study-v4:ptestconfirm', newValue: JSON.stringify(state)});
  assert.equal(next(peer), null);
  assert.ok(selects(peer).every(b => b.disabled));
  peer.advance(6000);
  assert.deepStrictEqual(peer.saved().items.q1, state.items.q1);
  // A later save on another device can have newer drafts and an older view of q1.
  const stale = {...state, saved_at: '2099-01-01T00:00:00Z', submitted_tasks: {},
    items: {...state.items, q1: {}}};
  const restored = createPage('', new Map([['soccer-study-v4:ptestconfirm', JSON.stringify(stale)]]));
  await restored.boot();
  await loginAs(restored, 'Kim', {pid: 'ptestconfirm', state: {state}});
  assert.deepStrictEqual(restored.saved().items.q1, state.items.q1);
  assert.equal(navCounts(restored)[0], '제출 완료');
  openTab(page, 'q1');
  assert.equal(next(page), null);
  openItem(page, 1);
  await page.settle();
  assert.ok(page.app.querySelectorAll('select').every(b => b.disabled));
  assert.ok(page.app.querySelector('.confidence').querySelectorAll('button').every(b => b.disabled));
  page.app.querySelector('.transport').click();
  assert.ok(player(page).playing);
  assert.equal(next(page), null);
  stepNext(page).click();
  assert.equal(page.saved().scene, order[1]);
  stepPrev(page).click();
  assert.equal(page.saved().scene, order[0]);
  await page.run('sending');
  const posted = [];
  page.routes['./api/log'] = options => {
    posted.push(JSON.parse(options.body));
    return json(200, {ok: true});
  };
  page.listeners.window.online();
  await page.run('sending');
  assert.deepStrictEqual(posted.slice(-11).map(r => r.record_id), [...batch, marker].map(r => r.record_id));
  assert.equal(page.records().length, 0);
  console.log('PASS: task progress, inline cancel/confirm, ordered records, immediate sync and locked review');
}

async function testReceiver() {
  const page = createPage('?pid=CT2&lang=en');
  await page.boot();
  openTab(page, 'q3');
  const q3Id = openItem(page, 1);
  stubGeneration(page, response => response);
  assert.ok(choices(page).every(b => b.disabled));
  assert.equal(choices(page)[0].textContent, '7 dribble');
  assert.equal(choices(page).length, 11);
  assert.deepStrictEqual(pickChips(page).map(chip => [chipText(chip), chip.disabled]),
    [['Pick 1 -', true], ['Pick 2 -', true], ['Pick 3 -', true]]);
  // Both buttons show from the start, disabled until there is a pick to take back or to confirm.
  assert.deepStrictEqual([page.app.querySelector('.pick-actions').hidden, redoPick(page).disabled, nextPick(page).disabled,
    nextPick(page).textContent], [false, true, true, 'Next pick']);
  page.advance(5000);
  await generateItem(page);
  await page.settle();
  assert.ok(player(page).playing);
  // Two questions about the result on screen. Next pick waits for both answers, Redo pick does not.
  assert.deepStrictEqual(legends(page), ['Did the ball possessor try to pass to the player you instructed?',
    'Could the play after your pick happen in a real match?']);
  assert.deepStrictEqual(Array.from(page.app.querySelector('.ratings').children, f => f.querySelector('.rating-buttons').children.length), [5, 5]);
  assert.equal(redoPick(page).disabled, false);
  assert.ok(nextPick(page).disabled);
  rate(page, 0, 4);
  assert.ok(nextPick(page).disabled);
  rate(page, 1, 3);
  assert.equal(nextPick(page).disabled, false);
  assert.deepStrictEqual(shownRatings(page), [4, 3]);
  // Redo pick takes the pick back. The same player can be picked again: a new result with new answers.
  const firstUrl = player(page).objectUrl;
  redoPick(page).click();
  await page.settle();
  assert.equal(player(page).currentTime, 1.9);
  assert.ok(page.revoked.includes(firstUrl));
  assert.ok(page.app.querySelector('.ratings').hidden, 'no questions while picking');
  assert.deepStrictEqual(pickChips(page).map(chipText), ['Pick 1 -', 'Pick 2 -', 'Pick 3 -']);
  assert.ok(redoPick(page).disabled && nextPick(page).disabled);
  const overlay = page.app.querySelector('svg');
  assert.equal(overlay.attrs.viewBox, '0 0 900 600');
  assert.equal(overlay.children.length, 11);
  overlay.getBoundingClientRect = () => ({left: 25, top: 100, width: 360, height: 240});
  overlay.click({clientX: 25, clientY: 100});
  assert.equal(entry(page, 'q3', q3Id).draft.generations.length, 1);
  overlay.click({clientX: 25 + 200 * 0.4, clientY: 220});
  await page.settle();
  await page.settle();
  assert.ok(nextPick(page).disabled);
  assert.deepStrictEqual(shownRatings(page), [0, 0]);
  assert.deepStrictEqual(pickChips(page).map(chip => [chipText(chip), chip.disabled, chip.classList.contains('selected')]),
    [['Pick 1 9', false, true], ['Pick 2 -', true, false], ['Pick 3 -', true, false]]);
  rate(page, 0, 5);
  rate(page, 1, 4);
  // Next pick confirms pick 1 and opens pick 2. A confirmed player is not offered again.
  nextPick(page).click();
  await page.settle();
  assert.equal(player(page).currentTime, 1.9);
  assert.ok(page.app.querySelector('.ratings').hidden);
  assert.deepStrictEqual(choices(page).map(b => !b.disabled), [true, true, false, true, true, true, true, true, true, true, true]);
  assert.ok(overlay.children[2].classList.contains('off'));
  // The dribble pick asks the first question in its own words.
  await choices(page)[0].click();
  await page.settle();
  assert.equal(legends(page)[0], 'Did the ball possessor carry the ball as you instructed?');
  assert.ok(pickChips(page)[0].disabled, 'a confirmed pick waits until the pending pick is confirmed or taken back');
  rate(page, 0, 2);
  rate(page, 1, 2);
  nextPick(page).click();
  await page.settle();
  // A confirmed pick opens its result again with fixed answers, and Next pick goes back to picking.
  // Pick 3: Next pick stays off. Both answers complete the scene.
  assert.ok(pickChips(page).slice(0, 2).every(chip => chip.disabled), 'confirmed picks open once the scene is complete');
  await choices(page)[3].click();
  await page.settle();
  assert.ok(nextPick(page).disabled);
  rate(page, 0, 1);
  assert.equal(navCounts(page)[2], '0/5');
  assert.ok(page.app.querySelector('.choice-done').hidden);
  rate(page, 1, 1);
  assert.ok(nextPick(page).disabled, 'Next pick never turns on at pick 3');
  assert.equal(navCounts(page)[2], '1/5');
  assert.equal(page.app.querySelector('.choice-done').hidden, false);
  assert.ok(choices(page).every(b => b.disabled));
  // A complete scene opens each pick. Answers of a confirmed pick are fixed, and Redo pick works on pick 3 only.
  pickChips(page)[0].click();
  await page.settle();
  assert.equal(page.calls.filter(c => c.url.startsWith('./api/cond/video/')).at(-1).url, './api/cond/video/gen-2');
  assert.deepStrictEqual(shownRatings(page), [5, 4]);
  assert.ok(page.app.querySelector('.ratings').querySelectorAll('button').every(b => b.disabled));
  assert.ok(redoPick(page).disabled && nextPick(page).disabled);
  pickChips(page)[2].click();
  await page.settle();
  assert.deepStrictEqual(shownRatings(page), [1, 1]);
  assert.equal(redoPick(page).disabled, false);
  // Redo pick on pick 3 takes it back: the scene is open again and only unconfirmed players can be picked.
  redoPick(page).click();
  await page.settle();
  assert.equal(navCounts(page)[2], '0/5');
  assert.ok(page.app.querySelector('.choice-done').hidden);
  assert.deepStrictEqual(choices(page).map(b => !b.disabled), [false, true, false, true, true, true, true, true, true, true, true]);
  await choices(page)[3].click();
  await page.settle();
  rate(page, 0, 3);
  rate(page, 1, 3);
  assert.equal(navCounts(page)[2], '1/5');
  assert.ok(player(page).playing);
  assert.ok(nextPick(page).disabled);
  const requests = () => page.calls.filter(c => c.url === './api/cond/generate').length;
  assert.equal(requests(), 5);
  assert.deepStrictEqual(pickChips(page).map(chipText), ['Pick 1 9', 'Pick 2 7 dribble', 'Pick 3 4']);
  assert.deepStrictEqual(entry(page, 'q3', q3Id).draft.play_events.filter(e => e.type !== 'replay').map(e => [e.type, e.generation_id]),
    [['redo', 'gen-1'], ['confirm', 'gen-2'], ['confirm', 'gen-3'], ['redo', 'gen-4']]);
  back(page);
  openItem(page, 1);
  await page.settle();
  assert.ok(player(page).playing);
  assert.deepStrictEqual(shownRatings(page), [3, 3]);
  for (let i = 2; i <= 4; i++) {
    stepNext(page).click();
    await completeScene(page);
  }
  // A new generation in another scene cannot race task confirmation on the grid.
  stepNext(page).click();
  await completeScene(page, [2, 3], [4, 3]);
  let finish;
  stubGeneration(page, response => new Promise(resolve => { finish = () => resolve(response); }));
  await decision(page);
  const pending = choices(page)[4].click();
  back(page);
  assert.ok(next(page).disabled);
  finish();
  await pending;
  assert.equal(navCounts(page)[2], '4/5', 'the third pick is not answered yet');
  assert.equal(page.app.querySelector('.grid-progress').textContent, '4/5');
  openItem(page, 5);
  await page.settle();
  rate(page, 0, 5);
  assert.ok(next(page).disabled);
  rate(page, 1, 5);
  assert.equal(next(page).disabled, false);
  next(page).click();
  assert.ok(text(page.app).includes("Once submitted, you can't change this task's answers."));
  page.app.querySelector('.confirm-submit').click();
  assert.equal(page.saved().task, 'select');
  const q3 = submits(page, 'q3')[0];
  assert.equal(q3.rating_scale, 5);
  assert.equal(q3.ratings, undefined);
  assert.deepStrictEqual(q3.choices, [
    {choice: 1, target: 9, dribble: false, generation_id: 'gen-2', ratings: {follow: 5, realism: 4}},
    {choice: 2, target: 7, dribble: true, generation_id: 'gen-3', ratings: {follow: 2, realism: 2}},
    {choice: 3, target: 4, dribble: false, generation_id: 'gen-5', ratings: {follow: 3, realism: 3}}
  ]);
  assert.deepStrictEqual(q3.targets, [9, 9, 7, 4, 4]);
  assert.deepStrictEqual(q3.generations[0], {
    target: 9, actor: 7, t_submit_ms: 5000, latency_ms: 0, generator: 'model',
    generation_id: 'gen-1', stage_ms: {infer: 80, render: 90}, ok: true, ratings: {follow: 4, realism: 3}
  });
  const last = submits(page, 'q3')[4];
  assert.deepStrictEqual(last.choices.map(c => [c.target, c.ratings]), [[9, {follow: 4, realism: 3}], [4, {follow: 4, realism: 3}], [2, {follow: 5, realism: 5}]]);
  assert.deepStrictEqual(last.targets, [9, 4, 2]);
  openTab(page, 'q3');
  openItem(page, 1);
  await page.settle();
  assert.equal(page.calls.filter(c => c.url.startsWith('./api/cond/video/')).at(-1).url, './api/cond/video/gen-5');
  assert.ok(player(page).playing);
  assert.equal(next(page), null);
  assert.ok(choices(page).every(b => b.disabled));
  assert.ok(page.app.querySelector('.ratings').querySelectorAll('button').every(b => b.disabled));
  assert.equal(page.app.querySelector('.receiver-overlay').style.display, 'none');
  assert.ok(page.app.querySelector('.pick-actions').hidden);
  assert.ok(page.app.querySelector('.choice-done').hidden);
  // The review opens each pick.
  pickChips(page)[0].click();
  await page.settle();
  assert.equal(page.calls.filter(c => c.url.startsWith('./api/cond/video/')).at(-1).url, './api/cond/video/gen-2');
  assert.deepStrictEqual(shownRatings(page), [5, 4]);
  const before = requests();
  choices(page)[2].click();
  page.app.querySelector('.replay-video').click();
  assert.equal(requests(), before);
  console.log('PASS: q3 Redo pick and Next pick, pick 3 without Next pick, two answers per pick, the dribble question, generation history, locked review');
}

async function testHistory() {
  const page = createPage('?pid=HIST');
  await page.boot();
  openTab(page, 'q1');
  openItem(page, 2);
  page.advance(5000);
  rankAll(page);
  openTab(page, 'history');
  assert.ok(page.app.querySelector('.empty'));
  openTab(page, 'q1');
  await finishRemaining(page, true);
  openTab(page, 'q3');
  stubGeneration(page, response => response);
  for (const n of [3, 1]) {
    if (page.saved().screen === 'item') back(page);
    openItem(page, n);
    page.advance(n * 1000);
    await completeScene(page);
    back(page);
  }
  await finishRemaining(page, true);
  openTab(page, 'q2');
  openItem(page, 1);
  page.advance(65000);
  rankAll(page);
  await finishRemaining(page, true);

  openTab(page, 'history');
  assert.equal(page.saved().screen, 'history');
  assert.equal(page.app.querySelector('.page-title').textContent, 'History');
  assert.equal(page.app.querySelector('.side-guide'), null);
  assert.equal(navTab(page, 'history').attrs['aria-current'], 'page');
  const table = page.app.querySelector('.history-table');
  assert.deepStrictEqual(table.querySelector('thead').querySelectorAll('th').map(th => text(th)),
    ['과제', '장면', '선택', '시간', '다시 보기']);
  const rows = table.querySelector('tbody').children;
  const cells = [rows[1], rows[10], rows[20], rows[22]].map(row => [
    row.querySelector('.h-scene').textContent,
    row.querySelector('.h-answer').children.map(line => line.textContent).join(' / '),
    row.querySelector('.h-time').textContent,
    text(row.querySelector('.h-action'))
  ]);
  assert.deepStrictEqual(cells, [
    ['2', '1위 B · 2위 A · 3위 C · 확신 4', '0:05', '다시 보기'],
    ['1', '1위 B · 2위 D · 3위 A · 4위 C · 확신 4', '1:05', '다시 보기'],
    ['1', '선택 9 (4·3) · 4 (4·3) · 2 (4·3)', '0:01', '다시 보기'],
    ['3', '선택 9 (4·3) · 4 (4·3) · 2 (4·3)', '0:03', '다시 보기']
  ]);
  const groups = rows.map(row => row.querySelector('.h-task')).filter(Boolean);
  assert.deepStrictEqual(groups.map(th => [th.textContent, th.attrs.rowspan, th.attrs.scope]),
    [[koTitles[0], '10', 'rowgroup'], [koTitles[1], '10', 'rowgroup'], [koTitles[2], '5', 'rowgroup']]);
  // Narrow screens: the same rows as stacked cards under category headings.
  const stacked = page.app.querySelector('.history-cards').children;
  assert.deepStrictEqual(stacked.map(group => group.querySelector('h2').textContent), koTitles);
  assert.deepStrictEqual(stacked.map(group => group.querySelectorAll('.history-card').length), [10, 10, 5]);
  const card = stacked[2].querySelectorAll('.history-card')[2];
  assert.deepStrictEqual([card.querySelector('strong').textContent, card.querySelector('.hc-time').textContent,
    card.querySelector('.hc-answer').children.map(line => line.textContent).join(' / ')],
  ['장면 3', '0:03', '선택 9 (4·3) · 4 (4·3) · 2 (4·3)']);
  // Review opens the item with its answers.
  card.querySelector('.review').click();
  assert.deepStrictEqual([page.saved().screen, page.saved().task, page.saved().scene], ['item', 'q3', page.saved().order.q3[2]]);
  assert.equal(choices(page)[4].attrs['aria-pressed'], 'true');
  openTab(page, 'history');
  page.app.querySelector('.history-table').querySelector('.review').click();
  assert.deepStrictEqual(selects(page).map(select => select.value), ['2', '1', '3']);

  const en = createPage('?pid=HIST&lang=en', new Map([[`soccer-study-v4:HIST`, JSON.stringify(page.saved())]]));
  await en.boot();
  openTab(en, 'history');
  const enRows = en.app.querySelector('.history-table').querySelector('tbody').children;
  assert.deepStrictEqual([enRows[1], enRows[10], enRows[20], enRows[22]].map(row => row.querySelector('.h-answer').children.map(line => line.textContent).join(' / ')), [
    '1st B · 2nd A · 3rd C · Confidence 4', '1st B · 2nd D · 3rd A · 4th C · Confidence 4',
    'Picks 9 (4·3) · 4 (4·3) · 2 (4·3)', 'Picks 9 (4·3) · 4 (4·3) · 2 (4·3)'
  ]);
  enRows[10].querySelector('.review').click();
  assert.ok(selects(en).every(b => b.disabled));
  assert.ok(en.app.querySelector('.confidence').querySelectorAll('button').every(b => b.disabled));
  assert.equal(next(en), null);
  console.log('PASS: History rows grouped by category, answer summaries in both languages, times, cards and review links');
}

async function testPendingGeneration() {
  const page = createPage('?pid=GENERATE&lang=en');
  await page.boot();
  openTab(page, 'q3');
  const id = openItem(page, 1);
  let resolveRequest;
  stubGeneration(page, response => new Promise(resolve => {resolveRequest = () => resolve(response);}));
  await decision(page);
  let request = choices(page)[2].click();
  openTab(page, 'q2');
  openItem(page, 1);
  await page.settle();
  const candidate = player(page);
  candidate.currentTime = 2;
  resolveRequest();
  await request;
  assert.strictEqual(player(page), candidate);
  assert.equal(candidate.currentTime, 2);
  assert.equal(page.saved().items.q3[id].draft.generations[0].ok, true);
  openTab(page, 'q3');
  openItem(page, 1);
  await page.settle();
  for (let i = 0; i < 2; i++) rate(page, i, 4);
  assert.equal(navCounts(page)[2], '0/5', 'one of three picks');
  await decision(page);
  request = choices(page)[3].click();
  back(page);
  openItem(page, 1);
  assert.ok(choices(page).every(b => b.disabled));
  assert.equal(page.app.querySelector('.generation-stage').textContent, 'Waiting');
  assert.ok(next(page).disabled);
  resolveRequest();
  await request;
  assert.equal(redoPick(page).disabled, false);
  assert.deepStrictEqual(page.saved().items.q3[id].draft.generations.map(g => g.ratings), [{follow: 4, realism: 4}, undefined]);
  assert.equal(page.saved().items.q3[id].draft.generations.length, 2);

  await page.settle();
  for (let i = 0; i < 2; i++) rate(page, i, 4);
  await decision(page);
  request = choices(page)[4].click();
  leave(page);
  const logout = page.records().at(-1);
  assert.equal(logout.type, 'logout');
  assert.ok(page.app.querySelector('.login-form'));
  assert.strictEqual(page.saved().items.q3[id].draft.generations.at(-1).ok, null, 'the draft is kept');
  resolveRequest();
  await request;
  assert.strictEqual(page.run('state'), null);
  assert.deepStrictEqual(page.records().at(-1), logout, 'a result arriving after logout records nothing');
  assert.ok(page.app.querySelector('.login-form'), 'and does not render anything');
  console.log('PASS: pending generation across item switches, regeneration and logout');
}

// A Q5 draft saved before 12-14 has no confirmed picks: its answered picks count as confirmed, and an unanswered
// result on screen becomes the pending pick.
async function testOldQ5Draft() {
  const page = createPage('?pid=OLDQ5&lang=en');
  await page.boot();
  openTab(page, 'q3');
  const id = openItem(page, 1);
  const g = (n, target, ratings) => ({target, actor: 7, generation_id: 'old-' + n, ok: true, stage_ms: {}, ...(ratings && {ratings})});
  const old = {generations: [g(1, 9, {follow: 4, realism: 4}), g(2, 7, {follow: 3, realism: 2}), g(3, 9)], shown: 'old-3', target: 9};
  page.run(`const d = state.items.q3[state.scene].draft; Object.assign(d, ${JSON.stringify(old)}); delete d.confirmed; delete d.pending;`);
  back(page);
  for (let n = 1; n <= 3; n++) page.routes['./api/cond/video/old-' + n] = mp4;
  stubGeneration(page, response => response);
  assert.equal(navCounts(page)[2], '0/5');
  openItem(page, 1);
  await page.settle();
  const draft = () => entry(page, 'q3', id).draft;
  assert.deepStrictEqual([draft().confirmed, draft().pending], [['old-2'], 'old-3']);
  assert.deepStrictEqual(pickChips(page).map(chip => [chipText(chip), chip.disabled]),
    [['Pick 1 7 dribble', true], ['Pick 2 9', false], ['Pick 3 -', true]]);
  assert.deepStrictEqual(shownRatings(page), [0, 0]);
  assert.equal(redoPick(page).disabled, false);
  assert.ok(nextPick(page).disabled);
  rate(page, 0, 5);
  rate(page, 1, 5);
  await decision(page);
  assert.deepStrictEqual(draft().confirmed, ['old-2', 'old-3']);
  assert.deepStrictEqual(choices(page).map(b => !b.disabled), [false, true, false, true, true, true, true, true, true, true, true]);
  await choices(page)[3].click();
  await page.settle();
  rate(page, 0, 1);
  rate(page, 1, 2);
  assert.ok(nextPick(page).disabled);
  assert.equal(navCounts(page)[2], '1/5');
  console.log('PASS: q3 drafts from before 12-14 keep their answered picks and the unanswered result on screen');
}

async function testReceiverStages() {
  const page = createPage('?pid=STAGES');
  await page.boot();
  openTab(page, 'q3');
  const id = openItem(page, 1);
  page.run("Object.assign(state.items.q3[state.scene].draft, {prompt: 'old', generations: [{prompt: 'old', ok: true}]})");
  back(page);
  openItem(page, 1);
  await decision(page);
  assert.ok(next(page).disabled);
  page.app.querySelector('.replay-video').click();
  assert.ok(choices(page).every(b => b.disabled));
  player(page).ended();
  page.routes['./api/cond/generate'] = () => json(502, {error: 'unavailable'});
  await choices(page)[0].click();
  assert.ok(!page.app.querySelector('.error').hidden);
  assert.equal(choices(page)[0].disabled, false);
  assert.equal(entry(page, 'q3', id).draft.generations.length, 1);
  assert.equal(entry(page, 'q3', id).draft.generations[0].ok, false);

  page.routes['./api/cond/generate'] = () => json(200, {job_id: 'dribble'});
  const stages = ['queued', 'infer', 'render', 'done'];
  page.routes['./api/cond/job?id=dribble'] = () => json(200, {stage: stages.shift(), generator: 'mock', stage_ms: {}});
  page.routes['./api/cond/video/dribble'] = mp4;
  const request = choices(page)[0].click();
  const status = page.app.querySelector('.generation-stage');
  for (const message of ['차례를 기다리는 중', '플레이를 만드는 중', '영상을 그리는 중']) {
    await page.settle();
    assert.equal(status.textContent, message);
    assert.equal(status.hidden, false);
    assert.ok(choices(page).every(b => b.disabled));
    choices(page)[1].click();
    assert.equal(page.calls.filter(c => c.url === './api/cond/generate').length, 2);
    assert.ok([...page.fake.timeouts.values()].some(timer => timer.ms === 400));
    page.runTimeouts();
  }
  await request;
  assert.ok(status.hidden);
  assert.deepStrictEqual(entry(page, 'q3', id).draft.generations.map(g => [g.target, g.ok]), [[7, false], [7, true]]);
  const result = player(page);
  result.currentTime = 8;
  result.ended();
  page.app.querySelector('.replay-video').click();
  assert.equal(result.currentTime, 0);
  assert.equal(page.app.querySelector('.receiver-overlay').style.display, 'none');
  back(page);
  assert.ok(page.revoked.includes(result.objectUrl));
  console.log('PASS: legacy prompt drafts, dribble, error recovery, 400 ms job stages, busy picks, replay and URL cleanup');
}

async function testLogoutAndReturn() {
  const storage = new Map(), session = new Map();
  const page = createPage('?lang=en', storage, session);
  await page.boot();
  await loginAs(page, 'Sam', {pid: 'psam00000001'});
  agree(page);
  openTab(page, 'q1');
  assert.equal(page.app.querySelector('.end-link').textContent, 'Log out');
  const first = openItem(page, 1);
  page.advance(2000);
  setRank(page, 0, 2);
  const queue = page.records();
  const before = page.saved();
  leave(page);
  // No dialog and no end page: straight back to the login, session cleared.
  assert.ok(page.app.querySelector('.login-form'));
  assert.equal(page.app.querySelector('dialog'), null);
  assert.equal(session.size, 0);
  const records = page.records();
  assert.equal(records.length, queue.length + 2);
  const [visit, logout] = records.slice(-2);
  assert.deepStrictEqual([visit.type, visit.scene_id, visit.t_visit_ms, visit.t_item_ms], ['visit', first, 2000, 2000]);
  assert.equal(logout.record_id, before.session_id + ':logout:1');
  assert.deepStrictEqual([logout.type, logout.task, logout.name, logout.pid], ['logout', 'logout', 'Sam', 'psam00000001']);
  assert.deepStrictEqual(logout.completed, {select: 0, success: 0, q1: 0, q2: 0, q3: 0});
  const times = Object.fromEntries(['select', 'success', ...taskIds].map(task => [task, Object.fromEntries(before.order[task].map(id => [id, 0]))]));
  times.q1[first] = 2000;
  assert.deepStrictEqual(logout.item_times, times);
  assert.ok(!Object.hasOwn(logout, 'partial'));
  assert.deepStrictEqual(logout.task_order, ['q1']);
  assert.deepStrictEqual(logout.item_order, ['q1:' + first]);
  assert.ok(records.every(record => record.type !== 'exit'));
  // The log queue is flushed and the state goes out at once with sendBeacon. The draft stays.
  await page.run('sending');
  assert.ok(page.calls.some(call => call.url === './api/log'));
  const beacon = JSON.parse(await page.beacons.at(-1).blob.text());
  assert.deepStrictEqual([beacon.pid, beacon.token], ['psam00000001', 'psam00000001.token']);
  assert.deepStrictEqual(beacon.state, page.saved());
  assert.deepStrictEqual(page.saved().items.q1[first].draft.ranks, {[before.order.candidates[first][0]]: 2});
  assert.equal(page.saved().screen, 'item');
  assert.ok(!Object.hasOwn(page.saved(), 'exited'));

  // Logging in again continues at the same item with its draft and time. Queued records go out.
  const sent = [];
  page.routes['./api/log'] = options => {
    sent.push(JSON.parse(options.body));
    return json(200, {ok: true});
  };
  await loginAs(page, 'Sam', {pid: 'psam00000001', created: false});
  assert.equal(page.app.querySelector('.start-form'), null, 'consent is not asked again');
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', first]);
  assert.deepStrictEqual(selects(page).map(select => select.value), ['2', '', '']);
  assert.equal(timerText(page), '0:02');
  await page.run('sending');
  assert.deepStrictEqual(sent, records);
  assert.deepStrictEqual(page.records(), []);
  leave(page);
  assert.equal(page.records().at(-1).record_id, before.session_id + ':logout:2');
  console.log('PASS: 나가기 logs out without a dialog, records visit and logout, sends the state, login continues at the same item');
}

async function testOldEndStateRecovers() {
  const stale = {version: 2, order: {task1: []}, items: {task1: {}}};
  const old = createPage('?pid=STALE', new Map([['soccer-study-v4:STALE', JSON.stringify(stale)]]));
  await old.boot();
  assert.equal(old.saved().task, 'select');
  // A state saved by the removed End button: screen 'done' and an exited flag.
  const source = createPage('?pid=poldend00001');
  await source.boot();
  openTab(source, 'q1');
  const first = openItem(source, 1);
  rankAll(source);
  back(source);
  const legacy = source.saved();
  delete legacy.submitted_tasks;
  delete legacy.task_answers;
  for (const task of ['select', 'success']) {
    delete legacy.order[task];
    delete legacy.items[task];
  }
  const item = legacy.items.q1[first];
  item.submitted = {ranks: item.draft.ranks, confidence: item.draft.confidence};
  item.draft = null;
  item.revision = 2;
  const ended = {...legacy, screen: 'done', task: null, scene: null,
    exited: {screen: 'item', t: '2026-12-01T03:00:00.000Z'}, consent: {version: 'v2', agreed_at: '2026-12-01T01:00:00.000Z'}};
  // Through the login, as the server would return it.
  let page = createPage('', new Map());
  await page.boot();
  await loginAs(page, '옛 참가자', {pid: 'poldend00001', created: false, state: {saved_at: '2026-12-01T03:00:01+00:00', state: ended}});
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['category', 'select'], 'opens at the default tab');
  assert.ok(!Object.hasOwn(page.saved(), 'exited'));
  openTab(page, 'q1');
  assert.equal(cards(page).length, 10);
  assert.deepStrictEqual(navCounts(page), ['1/10', '0/10', '0/5']);
  assert.equal(page.saved().items.q1[first].revision, 2, 'progress kept');
  assert.equal(page.app.querySelector('.start-form'), null);
  // From this browser's own storage, too.
  page = createPage('?pid=poldend00001', new Map([['soccer-study-v4:poldend00001', JSON.stringify(ended)]]));
  await page.boot();
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['category', 'select']);
  openTab(page, 'q1');
  openItem(page, 2);
  rankAll(page);
  next(page).click();
  assert.equal(submits(page).length, 0);
  assert.deepStrictEqual(page.saved().submitted_tasks, {});
  openTab(page, 'history');
  assert.ok(page.app.querySelector('.empty'));
  openTab(page, 'q1');
  openItem(page, 1);
  assert.ok(selects(page).every(b => !b.disabled));
  assert.deepStrictEqual(selects(page).map(b => b.value), ['2', '1', '3']);
  console.log('PASS: states saved on the old done screen open normally at the default tab with their progress');
}

async function testPrevNext() {
  const page = createPage('?pid=STEPS');
  await page.boot();
  openTab(page, 'q1');
  const order = page.saved().order.q1;
  openItem(page, 1);
  assert.deepStrictEqual([stepPrev(page).textContent, stepNext(page).textContent, next(page).textContent],
    ['‹ 이전 장면', '다음 장면 ›', '과제 제출']);
  assert.ok(stepPrev(page).disabled, 'no previous scene on item 1');
  assert.equal(stepNext(page).disabled, false);
  page.advance(3000);
  setRank(page, 0, 3);
  stepNext(page).click();
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', order[1]]);
  assert.equal(page.app.querySelector('.crumb-current').textContent, '장면 2');
  assert.equal(submits(page).length, 0, 'moving does not submit');
  assert.deepStrictEqual(visits(page).at(-1), {...visits(page).at(-1), scene_id: order[0], item_number: 1, t_visit_ms: 3000});
  assert.equal(stepPrev(page).disabled, false);
  for (let n = 3; n <= order.length; n++) stepNext(page).click();
  assert.equal(page.saved().scene, order.at(-1));
  assert.ok(stepNext(page).disabled, 'no next scene on the last item');
  stepNext(page).click();
  assert.equal(page.saved().scene, order.at(-1), 'no wrap');
  while (!stepPrev(page).disabled) stepPrev(page).click();
  assert.equal(page.saved().scene, order[0]);
  // The draft and the time are still there.
  assert.equal(selects(page)[0].value, '3');
  assert.equal(timerText(page), '0:03');
  assert.equal(submits(page).length, 0);
  // A single answered scene cannot submit the task.
  rankAll(page);
  next(page).click();
  assert.equal(page.saved().scene, order[0]);
  // Q2 and Q3 have the same buttons. English labels.
  openTab(page, 'q2');
  openItem(page, 10);
  assert.ok(stepNext(page).disabled);
  assert.equal(stepPrev(page).disabled, false);
  stepPrev(page).click();
  assert.equal(page.app.querySelector('.crumb-current').textContent, '장면 9');
  openTab(page, 'q3');
  openItem(page, 1);
  assert.ok(stepPrev(page).disabled);
  assert.equal(next(page).textContent, '과제 제출');
  const english = createPage('?pid=STEPS&lang=en');
  await english.boot();
  openItem(english, 2);
  assert.deepStrictEqual([stepPrev(english).textContent, stepNext(english).textContent, next(english).textContent],
    ['‹ Previous', 'Next ›', 'Submit task']);
  console.log('PASS: previous / next scene move without submitting, keep drafts, stop at the ends');
}

async function testAllDoneStaysOpen() {
  const storage = new Map();
  let page = createPage('?pid=ALLDONE', storage);
  await page.boot();
  for (const task of ['select', 'success']) {
    await finishQuiz(page, task);
  }
  openTab(page, 'q1');
  await finishRemaining(page);
  assert.equal(page.saved().task, 'q2');
  page.context.matchMedia = () => ({matches: false});
  await finishRemaining(page);
  assert.equal(page.saved().task, 'q3');
  stubGeneration(page);
  await finishRemaining(page);
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['survey', 'survey'], 'the survey follows the last task');
  assert.deepStrictEqual(navCounts(page), Array(3).fill('제출 완료'));
  assert.equal(page.app.querySelector('.all-done'), null);
  answerSurvey(page);
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['history', null]);
  assert.equal(page.app.querySelector('.all-done').textContent, '모든 과제를 마쳤습니다. 참여해 주셔서 감사합니다.');
  assert.equal(submits(page, 'q2').at(-1).layout, 'list');
  assert.deepStrictEqual(page.saved().task_order, ['select', 'success', 'q1', 'q2', 'q3']);
  for (const task of taskIds) {
    const submitted = submits(page, task);
    assert.deepStrictEqual(submitted.map(record => record.scene_id), page.saved().order[task]);
    assert.deepStrictEqual(submitted.map(record => record.item_number), submitted.map((_, i) => i + 1));
    assert.ok(submitted.every(record => record.revision === 1 && record.pid === 'ALLDONE' && record.name === null));
  }
  page = createPage('?pid=ALLDONE', storage);
  await page.boot();
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['history', null], 'reload returns to the last page');
  // With everything submitted, the default tab (new or old End state) is History.
  storage.set('soccer-study-v4:ALLDONE', JSON.stringify({...page.saved(), screen: 'done', task: null, scene: null, exited: {screen: 'category'}}));
  page = createPage('?pid=ALLDONE', storage);
  await page.boot();
  assert.equal(page.saved().screen, 'history');
  assert.equal(page.app.querySelector('.history-table').querySelector('tbody').children.length, 36);
  console.log('PASS: finishing every item keeps the study open; reload returns to the last page, default tab becomes History');
}

const surveyFields = page => page.app.querySelector('.survey-items').children;
function answerSurvey(page, scores = [4, 3, 5]) {
  const ratings = surveyFields(page).filter(field => field.tag === 'fieldset');
  scores.forEach((score, i) => ratings[i].querySelector('.rating-buttons').children[score - 1].click());
  for (const box of surveyFields(page).map(field => field.querySelector('textarea')).filter(Boolean)) {
    box.value = '답';
    box.input();
  }
  next(page).click();
  page.app.querySelector('.confirm-submit').click();
}

async function testSurvey() {
  const storage = new Map();
  let page = createPage('?pid=SURVEY', storage);
  await page.boot();
  openTab(page, 'survey');
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['survey', 'survey']);
  assert.equal(navTab(page, 'survey').attrs['aria-current'], 'page');
  // Before Q5 is submitted the questions show, but the survey cannot be submitted even when every answer is given.
  assert.equal(page.app.querySelector('.survey-wait').textContent, '설문은 ‘선택 결과 시뮬레이션’ 과제를 제출한 뒤에 제출할 수 있습니다.');
  assert.equal(surveyFields(page).length, 7);
  surveyFields(page).filter(field => field.tag === 'fieldset').forEach(field => field.querySelector('.rating-buttons').children[0].click());
  for (const box of surveyFields(page).map(field => field.querySelector('textarea')).filter(Boolean)) {
    box.value = '미리 본 답';
    box.input();
  }
  assert.ok(next(page).disabled);
  next(page).click();
  assert.equal(page.app.querySelector('.confirm-submit'), null);
  assert.equal(submits(page, 'survey').length, 0);
  page.run("Object.assign(state.task_answers.survey, {ratings: {}, text: {}})");
  page.app.querySelector('.survey-open-q3').click();
  assert.deepStrictEqual([page.saved().screen, page.saved().task], ['category', 'q3']);
  page.run("state.submitted_tasks.q3 = '2026-12-14T04:00:00Z'");
  openTab(page, 'survey');
  assert.equal(page.app.querySelector('.survey-wait'), null);
  const fields = surveyFields(page);
  assert.deepStrictEqual(fields.map(field => field.tag === 'fieldset'
    ? field.querySelector('legend').textContent : field.querySelector('label').textContent), [
    '공을 가진 선수의 행동을 고르고 이에 따른 결과를 확인하는 방법이 쉽게 이해됐나요?',
    '선택 후 결과를 기다리는 시간은 적절했나요?',
    '생성 결과가 실제와 다른 선택을 평가하는 데 도움이 되나요?',
    '축구 경기를 리뷰하는 입장에서, 또는 콘텐츠를 즐기는 팬의 입장에서 유용하다고 생각되는 점은 무엇인가요?',
    '같은 선택에도 결과가 매번 달라지는 것이 분석에 도움이 되나요?',
    '실제 경기와 다르거나 어색하다고 느낀 부분이 있었다면, 그 이유가 무엇인가요?',
    '실제 경기 분석에 쓰려면 무엇이 개선돼야 한다고 생각하나요?'
  ]);
  assert.deepStrictEqual(fields[0].querySelector('.anchors').children.map(end => end.textContent), ['전혀 아니다', '매우 그렇다']);
  assert.deepStrictEqual(fields[1].querySelector('.anchors').children.map(end => end.textContent), ['너무 길었다', '다소 길었다', '적절했다']);
  assert.equal(fields[1].querySelector('.anchors').className, 'anchors three');
  assert.equal(next(page).textContent, '설문 제출');
  assert.ok(next(page).disabled);
  const ratings = fields.filter(field => field.tag === 'fieldset');
  [4, 2, 5].forEach((score, i) => ratings[i].querySelector('.rating-buttons').children[score - 1].click());
  assert.ok(next(page).disabled, 'every free-text answer is required');
  const boxes = fields.map(field => field.querySelector('textarea')).filter(Boolean);
  ['  다른 선택을 바로 볼 수 있다 ', '그렇다', '공이 혼자 꺾였다'].forEach((value, i) => {
    boxes[i].value = value;
    boxes[i].input();
  });
  boxes[3].value = '   ';
  boxes[3].input();
  assert.ok(next(page).disabled, 'blank text is not an answer');
  // Answers survive a reload before submission.
  page = createPage('?pid=SURVEY', storage);
  await page.boot();
  assert.equal(page.saved().screen, 'survey');
  assert.equal(surveyFields(page)[3].querySelector('textarea').value, '  다른 선택을 바로 볼 수 있다 ');
  assert.deepStrictEqual(chosen(surveyFields(page).filter(field => field.tag === 'fieldset')), [4, 2, 5]);
  assert.ok(next(page).disabled);
  const last = surveyFields(page)[6].querySelector('textarea');
  last.value = '속도';
  last.input();
  assert.equal(next(page).disabled, false);
  next(page).click();
  page.app.querySelector('.confirm-submit').click();
  const record = submits(page, 'survey')[0];
  assert.deepStrictEqual([record.type, record.task, record.ratings, record.rating_scale, record.text], [
    'submit', 'survey', {ease: 4, waitTime: 2, helpful: 5}, 5,
    {strengths: '다른 선택을 바로 볼 수 있다', variation: '그렇다', awkward: '공이 혼자 꺾였다', improve: '속도'}
  ]);
  assert.equal(page.saved().screen, 'history');
  assert.equal(navTab(page, 'survey').querySelector('.nav-count').textContent, '제출 완료');
  const row = page.app.querySelector('.history-table').querySelector('tbody').children.at(-1);
  assert.deepStrictEqual(row.children.map(cell => text(cell)), ['최종 설문', '-', '평가 4 · 2 · 5', '-', '다시 보기']);
  row.querySelector('.review').click();
  assert.equal(page.saved().screen, 'survey');
  assert.ok(surveyFields(page).every(field => field.tag === 'fieldset'
    ? field.querySelectorAll('button').every(b => b.disabled) : field.querySelector('textarea').disabled));
  assert.equal(next(page), null);
  const en = createPage('?pid=SURVEY&lang=en', storage);
  await en.boot();
  assert.equal(en.app.querySelector('.page-title').textContent, 'Final survey');
  assert.deepStrictEqual(surveyFields(en)[1].querySelector('.anchors').children.map(end => end.textContent), ['Far too long', 'Somewhat long', 'Acceptable']);
  console.log('PASS: final survey waits for Q5, three required ratings then four required answers, reload, record, history row, read-only review');
}

const stateCalls = page => page.calls.filter(call => call.url === './api/state');

async function testSessionAndSync() {
  const storage = new Map(), session = new Map();
  let page = createPage('', storage, session);
  await page.boot();
  await loginAs(page, '이 영희', {pid: 'plee00000001'});
  agree(page);
  openTab(page, 'q1');
  const first = openItem(page, 1);
  rankAll(page);
  // Saves are batched: one pending sync, sent about two seconds later with the latest state.
  assert.deepStrictEqual([...page.fake.timeouts.values()].map(timer => timer.ms), [2000]);
  assert.equal(stateCalls(page).length, 0);
  page.runTimeouts();
  assert.equal(stateCalls(page).length, 1);
  const body = JSON.parse(stateCalls(page)[0].options.body);
  assert.deepStrictEqual(Object.keys(body).sort(), ['pid', 'state', 'token']);
  assert.deepStrictEqual([body.pid, body.token], ['plee00000001', 'plee00000001.token']);
  assert.deepStrictEqual(body.state, page.saved());
  assert.ok(Date.parse(body.state.saved_at) > 0, 'every save stamps saved_at');
  // A rejected session is ignored. The study goes on with the local copy.
  page.routes['./api/state'] = () => json(403, {error: 'Invalid session'});
  stepNext(page).click();
  page.runTimeouts();
  await page.settle();
  assert.equal(stateCalls(page).length, 2);
  assert.deepStrictEqual([page.saved().screen, page.saved().scene], ['item', page.saved().order.q1[1]]);
  page.routes['./api/state'] = () => {throw new TypeError('Failed to fetch');};
  setRank(page, 0, 1);
  page.runTimeouts();
  await page.settle();
  // Leaving the page sends the state at once with sendBeacon.
  setRank(page, 1, 2);
  page.listeners.window.pagehide();
  assert.equal(page.fake.timeouts.size, 0, 'the beacon replaces the pending sync');
  assert.equal(page.beacons.length, 1);
  assert.equal(page.beacons[0].url, './api/state');
  assert.equal(page.beacons[0].blob.type, 'application/json');
  const beacon = JSON.parse(await page.beacons[0].blob.text());
  assert.deepStrictEqual([beacon.pid, beacon.token], ['plee00000001', 'plee00000001.token']);
  assert.deepStrictEqual(beacon.state, page.saved());
  page.document.visibilityState = 'hidden';
  page.listeners.document.visibilitychange();
  assert.equal(page.beacons.length, 2, 'a hidden tab also sends its state');

  // Reload in the same tab: no login screen, same participant and progress.
  page = createPage('', storage, session);
  await page.boot();
  assert.equal(page.app.querySelector('.login-form'), null);
  assert.ok(!page.calls.some(call => call.url === './api/login'));
  assert.equal(page.run('pid'), 'plee00000001');
  assert.equal(page.app.querySelector('.who-name').textContent, '이 영희');
  assert.equal(page.saved().items.q1[first].revision, 0);
  assert.deepStrictEqual(navCounts(page), ['1/10', '0/10', '0/5']);
  page.runTimeouts();
  assert.equal(JSON.parse(stateCalls(page).at(-1).options.body).token, 'plee00000001.token', 'the token survives the reload');
  // A new tab has no session and asks for the login again.
  const other = createPage('', storage, new Map());
  await other.boot();
  assert.ok(other.app.querySelector('.login-form'));
  // A session without a local copy also logs in again, so a blank state never overwrites the server's.
  const cleared = createPage('', new Map(), new Map(session));
  await cleared.boot();
  assert.ok(cleared.app.querySelector('.login-form'));
  cleared.runTimeouts();
  assert.equal(stateCalls(cleared).length, 0);
  // The ?pid= test bypass has no token: no sync, no beacon, no session.
  const direct = createPage('?pid=NOSYNC');
  await direct.boot();
  direct.runTimeouts();
  direct.listeners.window.pagehide();
  assert.equal(stateCalls(direct).length, 0);
  assert.equal(direct.beacons.length, 0);
  assert.equal(direct.session.size, 0);
  console.log('PASS: state sync batched every ~2 s, beacon on pagehide and hide, 403 ignored, session reuse on reload');
}

async function testStateChoice() {
  // Build a state with progress, as the server would have it from another device.
  const source = createPage('?pid=pchoice00001');
  await source.boot();
  openTab(source, 'q1');
  const first = openItem(source, 1);
  rankAll(source);
  stepNext(source).click();
  const progressed = {...source.saved(), consent: {version: 'v2', agreed_at: '2026-12-01T01:00:00.000Z'}};
  const fresh = {...progressed, items: {q1: {}, q2: {}, q3: {}}, intro_seen: {}, screen: 'category', task: 'q1', scene: null, visit: null};
  const at = iso => ({saved_at: iso});
  const key = 'soccer-study-v4:pchoice00001';
  const cases = [
    ['server newer', {...fresh, ...at('2026-12-01T01:00:00.000Z')}, {...progressed, ...at('2026-12-01T02:00:00.000Z')}, 1],
    ['local newer', {...progressed, ...at('2026-12-01T03:00:00.000Z')}, {...fresh, ...at('2026-12-01T02:00:00.000Z')}, 1],
    ['server only', null, {...progressed, ...at('2026-12-01T02:00:00.000Z')}, 1],
    ['local only', {...progressed, ...at('2026-12-01T02:00:00.000Z')}, null, 1],
    ['server older', {...fresh, ...at('2026-12-01T03:00:00.000Z')}, {...progressed, ...at('2026-12-01T02:00:00.000Z')}, 0]
  ];
  for (const [label, local, remote, answered] of cases) {
    const storage = new Map(local ? [[key, JSON.stringify(local)]] : []);
    const page = createPage('', storage);
    await page.boot();
    await loginAs(page, '박 준', {pid: 'pchoice00001', created: false,
      state: remote && {saved_at: '2026-12-01T05:00:00+00:00', state: remote}});
    assert.equal(page.app.querySelector('.start-form'), null, label + ': consent already given');
    assert.equal(Number(Boolean(page.saved().items.q1[first]?.draft?.confidence)), answered, label);
    assert.equal(page.saved().session_id, progressed.session_id, label);
  }
  // Neither copy: a fresh participant starts with consent.
  const page = createPage('', new Map());
  await page.boot();
  await loginAs(page, '박 준', {pid: 'pchoice00001'});
  assert.ok(page.app.querySelector('.start-form'));
  agree(page);
  assert.deepStrictEqual(page.saved().items, {select: {}, success: {}, q1: {}, q2: {}, q3: {}});
  assert.notEqual(page.saved().session_id, progressed.session_id);
  console.log('PASS: login keeps the newer of the server and local states, fresh start when neither exists');
}

function localTime(iso) {
  const date = new Date(iso), two = n => String(n).padStart(2, '0');
  return `${two(date.getMonth() + 1)}-${two(date.getDate())} ${two(date.getHours())}:${two(date.getMinutes())}`;
}

async function testAdmin() {
  const session = new Map();
  let page = createPage('', new Map(), session);
  await page.boot();
  const summary = {
    participants: [
      {id: '김 민수', pid: 'p1', consent: '2026-12-01T02:05:00+00:00', first: '2026-12-01T02:05:00+00:00',
        last: '2026-12-01T03:07:00+00:00', complete: true, done: {q1: 10, q2: 10, q3: 5, survey: 1}, total_s: 600.5},
      {id: '이 영희', pid: 'p2', consent: null, first: '2026-12-01T04:00:00+00:00',
        last: '2026-12-01T04:10:00+00:00', complete: false, done: {q1: 2, q2: 0, q3: 1, survey: 0}, total_s: 90}
    ],
    stats: {
      q1: [{scene_id: 'q1_92', n: 2, metrics: {'실제 장면 평균 순위': 1.5, '실제 장면을 1위로 고른 비율(%)': null}}],
      q2: [{scene_id: 'q2_220', n: 0, metrics: {'527 최소 평균 순위': null}}],
      q3: [{scene_id: 'q3_470', n: 1, metrics: {a: 6, b: 5, c: 7}}],
      survey: [{scene_id: 'survey', n: 1, metrics: {'이해 쉬움 평균(1-5)': 4}}]
    },
    sizes: {q1: 10, q2: 10, q3: 5, survey: 1}
  };
  const auth = [];
  page.routes['./api/login'] = options => {
    assert.deepStrictEqual(JSON.parse(options.body), {id: 'admin', password: '1234'});
    return json(200, {role: 'admin', token: 'admin.99.sig'});
  };
  page.routes['./api/admin/summary'] = options => {
    auth.push(options.headers.Authorization);
    return json(200, summary);
  };
  await submitLogin(page, 'admin', '1234');
  assert.deepStrictEqual(JSON.parse(session.get('soccer-study-session')), {role: 'admin', token: 'admin.99.sig'});
  assert.deepStrictEqual(auth, ['Bearer admin.99.sig']);
  assert.equal(page.app.querySelector('.title-row').querySelector('h1').textContent, '관리자');
  assert.equal(page.app.querySelector('.who-name').textContent, '관리자');
  assert.equal(page.app.querySelector('.end-link').textContent, '로그아웃');
  assert.equal(page.app.querySelector('.nav'), null);
  const [refresh, exporter] = page.app.querySelector('.title-actions').children;
  assert.deepStrictEqual([refresh.textContent, refresh.className, exporter.textContent, exporter.className],
    ['새로고침', 'secondary', 'Excel 내보내기', 'primary']);
  assert.deepStrictEqual(page.app.querySelectorAll('.tile').map(tile => [tile.children[0].textContent, tile.children[1].textContent]),
    [['참가자 수', '2'], ['모든 장면 제출', '1'], ['평균 총 시간', '5:45']]);
  const [people, stats] = page.app.querySelectorAll('.admin-table');
  assert.deepStrictEqual(people.querySelector('thead').querySelectorAll('th').map(th => th.textContent),
    ['참가자', '동의', 'Q3', 'Q4', 'Q5', '설문', '총 시간', '모두 제출', '마지막 기록']);
  assert.deepStrictEqual(people.querySelector('tbody').children.map(row => row.children.map(cell => cell.textContent)), [
    ['김 민수', localTime(summary.participants[0].consent), '10/10', '10/10', '5/5', '1/1', '10:00', '예', localTime(summary.participants[0].last)],
    ['이 영희', '-', '2/10', '0/10', '1/5', '0/1', '1:30', '아니오', localTime(summary.participants[1].last)]
  ]);
  assert.deepStrictEqual(stats.querySelector('thead').querySelectorAll('th').map(th => th.textContent),
    ['과제', '장면', '응답 수', '지표', '값']);
  assert.deepStrictEqual(stats.querySelector('tbody').children.map(row => row.children.map(cell => cell.textContent)), [
    ['Q3', 'q1_92', '2', '실제 장면 평균 순위', '1.5'],
    ['실제 장면을 1위로 고른 비율(%)', '-'],
    ['Q4', 'q2_220', '0', '527 최소 평균 순위', '-'],
    ['Q5', 'q3_470', '1', 'a', '6'], ['b', '5'], ['c', '7'],
    ['설문', 'survey', '1', '이해 쉬움 평균(1-5)', '4']
  ]);
  assert.equal(stats.querySelector('tbody').children[0].children[0].attrs.rowspan, '2');
  // An older server sends `ended` but no `complete`: the counts decide.
  const legacy = createPage('', new Map(), new Map([['soccer-study-session', JSON.stringify({role: 'admin', token: 't'})]]));
  legacy.routes['./api/admin/summary'] = () => json(200, {...summary, participants: summary.participants.map(
    ({complete, ...p}) => ({...p, ended: !complete}))});
  await legacy.boot();
  await legacy.settle();
  assert.deepStrictEqual(legacy.app.querySelector('.admin-table').querySelector('tbody').children.map(row => row.children[7].textContent), ['예', '아니오']);
  assert.equal(legacy.app.querySelectorAll('.tile')[1].children[1].textContent, '1');
  // Narrow screens: the same data as cards.
  const [peopleCards, statCards] = page.app.querySelectorAll('.history-cards');
  assert.deepStrictEqual(peopleCards.querySelectorAll('.card-title').map(title => title.textContent), ['김 민수', '이 영희']);
  assert.deepStrictEqual(peopleCards.querySelectorAll('dd').slice(0, 7).map(dd => dd.textContent), ['10/10', '10/10', '5/5', '1/1', '10:00', '예', localTime(summary.participants[0].consent)]);
  assert.deepStrictEqual(statCards.querySelectorAll('h3').map(h => h.textContent), ['Q3', 'Q4', 'Q5', '설문']);
  assert.deepStrictEqual(statCards.querySelectorAll('dd').map(dd => dd.textContent), ['1.5', '-', '-', '6', '5', '7', '4']);

  // Export: Bearer header, busy button, download named by the server.
  let answer;
  const exportAuth = [];
  page.routes['./api/admin/export'] = options => {
    exportAuth.push(options.headers.Authorization);
    return new Promise(resolve => {answer = resolve;});
  };
  exporter.click();
  await page.settle();
  assert.ok(exporter.disabled);
  assert.equal(exporter.textContent, '내보내는 중');
  answer({ok: true, status: 200, headers: {get: name => name.toLowerCase() === 'content-disposition'
    ? 'attachment; filename="soccer_study_20261201_1200.xlsx"' : null}, blob: async () => new Blob(['PK-xlsx'])});
  await page.settle();
  assert.deepStrictEqual(exportAuth, ['Bearer admin.99.sig']);
  const link = page.anchors.at(-1);
  assert.deepStrictEqual([link.attrs.download, link.attrs.href, link.clicked], ['soccer_study_20261201_1200.xlsx', 'blob:test-1', true]);
  assert.equal(await page.objectUrls[0].text(), 'PK-xlsx');
  assert.equal(exporter.disabled, false);
  assert.equal(exporter.textContent, 'Excel 내보내기');
  page.routes['./api/admin/export'] = () => ({ok: true, status: 200, headers: {get: () => null}, blob: async () => new Blob(['x'])});
  exporter.click();
  await page.settle();
  assert.equal(page.anchors.at(-1).attrs.download, 'soccer_study.xlsx', 'fallback filename');
  page.routes['./api/admin/export'] = () => {throw new TypeError('Failed to fetch');};
  exporter.click();
  await page.settle();
  assert.equal(page.app.querySelector('.admin').querySelector('.form-error').textContent, '서버에 연결하지 못했습니다.');
  assert.equal(exporter.disabled, false);

  // Refresh fetches the summary again.
  summary.participants.pop();
  refresh.click();
  await page.settle();
  assert.equal(auth.length, 2);
  assert.equal(page.app.querySelectorAll('.tile')[0].children[1].textContent, '1');
  assert.ok(page.app.querySelector('.admin').querySelector('.form-error').hidden);

  // Reload keeps the admin page. 401 drops the token and returns to login.
  page = createPage('', new Map(), session);
  page.routes['./api/admin/summary'] = () => json(200, summary);
  await page.boot();
  await page.settle();
  assert.ok(page.app.querySelector('.admin'));
  assert.ok(!page.calls.some(call => call.url === './api/login'));
  page.routes['./api/admin/export'] = () => json(401, {error: 'Admin login required'});
  page.app.querySelector('.title-actions').children[1].click();
  await page.settle();
  assert.ok(page.app.querySelector('.login-form'));
  assert.equal(session.size, 0);
  session.set('soccer-study-session', JSON.stringify({role: 'admin', token: 'expired'}));
  page = createPage('', new Map(), session);
  page.routes['./api/admin/summary'] = () => json(401, {error: 'Admin login required'});
  await page.boot();
  await page.settle();
  assert.ok(page.app.querySelector('.login-form'));
  assert.equal(session.size, 0);
  // Log out from the sidebar.
  session.set('soccer-study-session', JSON.stringify({role: 'admin', token: 'admin.99.sig'}));
  page = createPage('?lang=en', new Map(), session);
  page.routes['./api/admin/summary'] = () => json(200, {participants: [], stats: {}, sizes: {}});
  await page.boot();
  await page.settle();
  assert.equal(page.app.querySelector('.title-row').querySelector('h1').textContent, 'Admin');
  assert.equal(page.app.querySelector('.title-actions').children[1].textContent, 'Export to Excel');
  assert.equal(page.app.querySelector('.empty').textContent, 'No participants yet.');
  page.app.querySelector('.end-link').click();
  assert.ok(page.app.querySelector('.login-form'));
  assert.equal(session.size, 0);
  console.log('PASS: admin login and reload, summary tiles and tables, Excel export with Bearer header and filename, 401 and logout');
}

async function finishQuiz(page, task, practice = false) {
  openTab(page, task);
  assert.deepStrictEqual(page.saved().order[task], studyData[task].map(scene => scene.id));
  const names = cards(page).slice(0, 6).map(card => text(card.querySelector('.scene-title')));
  assert.deepStrictEqual(names, ['연습 문제', ...[1, 2, 3, 4, 5].map(n => '문제 ' + n)]);
  if (practice) {
    openItem(page, 1);
    assert.equal(page.app.querySelector('.item').querySelectorAll('img').length, 0);
    const options = page.app.querySelector('.quiz-options').children;
    options[1].click();
    assert.equal(page.app.querySelector('.item').querySelector('img').attrs.src, task + '_0.png');
    assert.ok(text(page.app).includes(task === 'select' ? '정답: 파랑 8' : '결과: 성공'));
    options[0].click();
    back(page);
    assert.equal(page.app.querySelector('.grid-progress').textContent, '0/5');
    openItem(page, 1);
    assert.ok(page.app.querySelector('.quiz-options').children[0].disabled);
    const tutorials = page.records().filter(r => r.type === 'tutorial' && r.task === task);
    assert.equal(tutorials.length, 1);
    assert.equal(tutorials[0].scene_id, task + '_0');
    assert.deepStrictEqual(tutorials[0].answer, task === 'select' ? {choice: 8} : {success: false});
    back(page);
  }
  for (let i = 1; i <= 5; i++) {
    openItem(page, i + 1);
    assert.ok(next(page).disabled);
    await page.settle();
    page.app.querySelector('.quiz-options').children[0].click();
    back(page);
  }
  if (task === 'success') {
    assert.ok(next(page).disabled);
    page.app.querySelector('.quiz-rank-link').click();
    page.app.querySelector('.quiz-rank-card').querySelector('button').click();
    assert.equal(page.saved().scene, 'success_1');
    page.app.querySelector('.quiz-rank-link').click();
    const ranks = page.app.querySelectorAll('.rank-select');
    for (const [i, select] of ranks.entries()) {
      select.value = String(i === 4 ? 4 : i + 1);
      select.change();
    }
    assert.ok(next(page).disabled, 'duplicate ranks');
    ranks[4].value = '5';
    ranks[4].change();
  }
  assert.equal(next(page).disabled, false);
  next(page).click();
  page.app.querySelector('.confirm-submit').click();
  assert.equal(page.saved().screen, 'results');
}

async function testQuiz(task) {
  const page = createPage('?pid=QUIZ');
  await page.boot();
  let calls = 0;
  page.routes['./api/quiz/answers'] = options => {
    assert.deepStrictEqual(JSON.parse(options.body), {pid: 'QUIZ', task});
    return ++calls === 1 ? json(403, {}) : json(200, {task, answers: quizKeys[task]});
  };
  await finishQuiz(page, task, true);
  assert.ok(text(page.app).includes('정답을 불러오는 중'));
  await page.settle();
  const records = submits(page, task);
  assert.equal(records.length, 5);
  const marker = page.records().at(-1);
  assert.equal(marker.type, 'task_submit');
  assert.deepStrictEqual(marker.scene_ids, records.map(r => r.scene_id));
  assert.deepStrictEqual(records.map(r => r.item_number), [1, 2, 3, 4, 5]);
  assert.ok(records.every(r => r.visits >= 1 && r.play_events.length && (task === 'select' ? r.choice === 6 : r.success === true)));
  if (task === 'success') {
    assert.deepStrictEqual(marker.ranking, marker.scene_ids);
    assert.equal(marker.ranks.success_2, 2);
    assert.equal(marker.rank_events.length, 6);
  }
  assert.equal(calls, 1);
  page.routes['./api/log'] = () => json(200, {ok: true});
  page.runTimeouts();
  await page.settle();
  assert.equal(page.records().length, 0);
  assert.equal(calls, 2);
  assert.equal(page.app.querySelectorAll('article').length, 5);
  assert.ok(text(page.app).includes(task === 'select' ? '1.3/20점' : '총점 70.0/100점'));
  page.app.querySelector('.quiz-results').querySelector('.primary').click();
  assert.equal(page.saved().task, task === 'select' ? 'success' : 'q1');
  openTab(page, 'history');
  assert.equal(page.app.querySelectorAll('.history-card').length, 5);
  page.app.querySelector('.review').click();
  assert.equal(page.saved().screen, 'results');
  openTab(page, task);
  assert.equal(page.app.querySelectorAll('article').length, 5);
  assert.equal(page.app.querySelector('.submit'), null);
  assert.equal(calls, 2);
  // A fresh page restores the lock and fetches the key again after network recovery.
  const reload = createPage('?pid=QUIZ', page.storage);
  await reload.boot();
  assert.equal(reload.saved().screen, 'results');
  for (let i = 0; i < 4; i++) {
    await reload.settle();
    reload.runTimeouts();
  }
  await reload.settle();
  assert.equal(reload.calls.filter(call => call.url === './api/quiz/answers').length, 4);
  reload.routes['./api/quiz/answers'] = () => json(200, {task, answers: quizKeys[task]});
  reload.app.querySelector('.quiz-results').querySelector('.secondary').click();
  await reload.settle();
  assert.equal(reload.app.querySelectorAll('article').length, 5);
  console.log('PASS: ' + task + ' quiz, practice reveal, submission records, 403 retry, cached read-only results');
}

function testQuizScores() {
  const page = createPage('?pid=SCORES'), score = page.run('quizScore');
  const selected = score('select', ['a', 'b', 'c'], {
    a: quizKeys.select.select_1, b: {receiver: 1, probs: {1: 0.2, 2: 0.6}}, c: {receiver: 1, probs: {1: 1}}
  }, {a: {choice: 6}, b: {choice: 2}, c: {choice: 0}}, {});
  assert.ok(Math.abs(selected.total - 20 - 20 * 0.0613 / 0.927) < 1e-9);
  const keys = Object.keys(quizKeys.success), responses = quizKeys.success;
  const ranks = Object.fromEntries(keys.map((id, i) => [id, [2, 1, 3, 4, 5][i]]));
  // One adjacent reversal loses 1/20 of the total pair weight.
  assert.equal(score('success', keys, quizKeys.success, responses, ranks).total, 97.5);
  const tied = Object.fromEntries(keys.map(id => [id, {...responses[id], prob: 0.5}]));
  assert.equal(score('success', keys, tied, responses, ranks).total, 100);
  console.log('PASS: selection probability ratio, cap, missing option, weighted rank agreement and ties');
}

async function main() {
  await testSeedAndThumbnails();
  await testLoginScreen();
  await testConsentShellAndIntro();
  await testDropdownRanking();
  await testRankList();
  await testRankPlayback();
  await testTimer();
  await testTaskConfirmation();
  await testReceiver();
  await testOldQ5Draft();
  await testHistory();
  await testPendingGeneration();
  await testReceiverStages();
  await testLogoutAndReturn();
  await testOldEndStateRecovers();
  await testPrevNext();
  await testAllDoneStaysOpen();
  await testSurvey();
  await testSessionAndSync();
  await testStateChoice();
  await testAdmin();
  testQuizScores();
  await testQuiz('select');
  await testQuiz('success');
}
main().catch(error => {console.error(error); process.exitCode = 1;});
