import {strings} from './i18n.js';
const params = new URLSearchParams(location.search);
const lang = params.get('lang') === 'en' ? 'en' : 'ko';
const s = strings[lang];
const quizTasks = ['select', 'success'];
const isQuiz = task => quizTasks.includes(task);
const tasks = {
  select: {title: s.selectTitle, steps: s.selectSteps},
  success: {title: s.successTitle, steps: s.successSteps},
  q1: {title: s.q1Title, steps: s.rankSteps(3)},
  q2: {title: s.q2Title, steps: s.rankSteps(4)},
  q3: {title: s.q3Title, steps: s.q3Steps, notes: s.q3Notes}
};
const CONSENT_VERSION = 'v5';
const ADMIN_ID = 'admin';  // server.py's default ADMIN_ID: its password is free text, participants type 4 digits
const RATING_SCALE = 5;  // Q5 and the final survey rate 1-5 (Q5 records before 12-11 used 1-7 and have no rating_scale)
// Q5 asks for three different picks per scene and two answers about the latest result of each (12-13).
const Q3_CHOICES = 3;
const Q3_RATINGS = ['follow', 'realism'];
// The final survey after Q5, in page order: three 1-5 ratings, then four free-text answers, all required (12-14).
const SURVEY_RATINGS = ['ease', 'waitTime', 'helpful'];
const SURVEY_TEXTS = ['strengths', 'variation', 'awkward', 'improve'];
const SURVEY_ITEMS = [...SURVEY_RATINGS, ...SURVEY_TEXTS];
const surveyAnswered = ({ratings, text}) => isRated(ratings, SURVEY_RATINGS) && SURVEY_TEXTS.every(name => text[name]?.trim());
const taskIds = Object.keys(tasks);
const navTasks = [...taskIds, 'survey'];
document.documentElement.lang = lang;
document.title = s.title;
const app = document.querySelector('#app');
const validPid = value => /^[A-Za-z0-9_-]{1,32}$/.test(value);
let pid = params.get('pid') || '',
  study, state,
  cleanup = [];
// Item timer. timerSince is the performance.now() at which the running segment
// started, or null while the timer is paused. timerText is the mounted display.
let timerSince = null, timerText = null, guideOpen = false;
// Server session. token is null with the test-only ?pid= bypass, which skips login and state sync.
let token = null, syncTimer = 0, adminToken = null, adminView = null;
const SESSION = 'soccer-study-session';
const memory = new Map();

function read(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return memory.get(key) ?? fallback;
  }
}

function write(key, value) {
  memory.set(key, value);
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // In-memory recovery still permits download.
  }
}

function hash(value) {
  let h = 2166136261;
  for (const b of new TextEncoder().encode(value)) {
    h = Math.imul(h ^ b, 16777619);
  }
  return h >>> 0;
}

function rng(seed) {
  return () => {
    let t = seed += 0x6D2B79F5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(values, random) {
  const result = [...values];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
const key = () => `soccer-study-v4:${pid}`;
const queueKey = () => `soccer-study-queue:${pid}`;
const clone = value => JSON.parse(JSON.stringify(value));
const sceneName = n => s.scene.replace('{n}', n);
const ordinal = n => s.ordinals[n - 1] ?? String(n);
const letterOf = i => String.fromCharCode(65 + i);

function mmss(ms) {
  const total = Math.floor(Math.max(0, ms) / 1000);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

function save() {
  if (!state) return;
  state.saved_at = new Date().toISOString();
  write(key(), state);
  // Send the latest state to the server at most every two seconds.
  if (token && !syncTimer) syncTimer = setTimeout(syncState, 2000);
}

function readSession() {
  try {
    return JSON.parse(sessionStorage.getItem(SESSION));
  } catch {
    return null;
  }
}

function writeSession(value) {
  try {
    if (value) sessionStorage.setItem(SESSION, JSON.stringify(value));
    else sessionStorage.removeItem(SESSION);
  } catch {
    // Without sessionStorage a reload asks for the login again.
  }
}

const statePayload = () => JSON.stringify({pid, token, state});

// A rejected session (403) or a network error is ignored: the local copy still works.
function syncState() {
  clearTimeout(syncTimer);
  syncTimer = 0;
  if (!token || !state) return;
  fetch('./api/state', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: statePayload()
  }).catch(() => {});
}

function beaconState() {
  if (!token || !state) return;
  clearTimeout(syncTimer);
  syncTimer = 0;
  const body = statePayload();
  if (navigator.sendBeacon?.('./api/state', new Blob([body], {type: 'application/json'}))) return;
  syncState();
}

function el(tag, attrs = {}, text = '') {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (name === 'class') node.className = value;
    else node.setAttribute(name, value);
  }
  node.textContent = text;
  return node;
}

function button(text, cls = '', action) {
  const b = el('button', {
    type: 'button',
    class: cls
  }, text);
  if (action) b.addEventListener('click', action);
  return b;
}

const icons = {
  play: '<path d="M5 3 19 12 5 21Z"/>',
  pause: '<path d="M5 3h5v18H5zM14 3h5v18h-5z"/>',
  replay: '<path d="M5 5V1L0 6l5 5V7a7 7 0 1 1-1 9l-2 1A9 9 0 1 0 5 5Z"/>'
};
// Outline icons for the navigation and the item timer.
const lineIcons = {
  select: '<circle cx="6" cy="17" r="3"/><circle cx="18" cy="7" r="3"/><path d="m9 14 6-5"/>',
  success: '<circle cx="12" cy="12" r="9"/><path d="m7 12 3 3 7-7"/>',
  q1: '<path d="M3 20h18M5 20v-6h4.5v6M9.5 20V8h5v12M14.5 20v-9H19v9"/>',
  q2: '<rect x="3" y="5" width="7.5" height="14" rx="1.5"/><rect x="13.5" y="5" width="7.5" height="14" rx="1.5"/>',
  q3: '<path d="M4 20h4L19 9a2.1 2.1 0 0 0-3-3L5 17v3Z"/><path d="m14 8 3 3"/>',
  survey: '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9zM8.5 12h7M8.5 16h5"/>',
  history: '<path d="M3.5 12a8.5 8.5 0 1 0 2.5-6L3.5 8.5"/><path d="M3.5 4v4.5H8M12 7.5V12l3 2"/>',
  timer: '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 1.5M9.5 2.5h5"/>',
  person: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>'
};
// Solid icons inside the login fields.
const solidIcons = {
  person: '<circle cx="12" cy="7.5" r="4.5"/><path d="M3.5 21a8.5 8.5 0 0 1 17 0Z"/>',
  lock: '<path fill-rule="evenodd" d="M7 10V7a5 5 0 0 1 10 0v3h1a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2Zm2.5 0h5V7a2.5 2.5 0 0 0-5 0Z"/>'
};
const solidIcon = name => `<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${solidIcons[name]}</svg>`;
const lineIcon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${lineIcons[name]}</svg>`;

function clear() {
  cleanup.forEach(f => f());
  cleanup = [];
  timerText = null;
  adminView = null;
  app.replaceChildren();
}

/* ---------- Per-item state ---------- */

function itemEntry(task, id) {
  state.items[task][id] ??= {time_ms: 0, visits: 0, revision: 0, draft: null, submitted: null};
  return state.items[task][id];
}
const isSubmitted = task => Boolean(state.submitted_tasks[task]);

function allRanked(order, ranks) {
  const values = order.map(id => ranks?.[id]);
  return values.every(rank => Number.isInteger(rank) && rank >= 1 && rank <= order.length) &&
    new Set(values).size === order.length;
}

// Stored with each ranking. Before 12-10 it was carousel (q1) or grid / tabs (q2); now every clip stands in one column.
function rankLayout() {
  return 'list';
}

function hasAnswers(task, id, draft) {
  if (!draft) return false;
  if (task === 'select') return study.select.find(scene => scene.id === id)?.options.includes(draft.choice);
  if (task === 'success') return typeof draft.success === 'boolean';
  if (task === 'q3') {
    const picks = q3Picks(draft);
    return picks.length === Q3_CHOICES && picks.every(generation => isRated(generation.ratings, Q3_RATINGS));
  }
  return allRanked(state.order.candidates[id], draft.ranks) &&
    Number.isInteger(draft.confidence) && draft.confidence >= 1 && draft.confidence <= 5;
}

function isAnswered(task, id) {
  const entry = state.items[task][id];
  return entry?.revision > 0 || hasAnswers(task, id, entry?.draft);
}

const problemIds = task => isQuiz(task) ? state.order[task].slice(1) : state.order[task];
const answeredCount = task => problemIds(task).filter(id => isAnswered(task, id)).length;
function progressText(task) {
  if (isSubmitted(task)) return s.submitted;
  return task === 'survey' ? '' : `${answeredCount(task)}/${problemIds(task).length}`;
}

function canSubmit(task) {
  if (task === 'survey') {
    return isSubmitted('q3') && !isSubmitted(task) && surveyAnswered(state.task_answers.survey);
  }
  return !isSubmitted(task) && (task !== 'success' || allRanked(problemIds(task), state.task_answers.success.ranks)) &&
    problemIds(task).every(id => isAnswered(task, id) &&
    !receiverJobs.get(state.items[task][id]?.draft)?.stage);
}

const itemNumber = (task, id) => state.order[task].indexOf(id) + (isQuiz(task) ? 0 : 1);
function itemLabel(task, id) {
  const n = itemNumber(task, id);
  return isQuiz(task) ? (n ? s.problem(n) : s.practice) : sceneName(n);
}

function newDraft() {
  return {
    ranks: {},
    rank_events: [],
    confidence: null,
    play_events: [],
    generations: [],
    target: null,
    shown: null,
    confirmed: [],
    pending: null
  };
}

// A review uses a copy so playback never changes the submitted answers.
function answersOf(draft) {
  const {ranks, confidence, target, shown, generations, confirmed, pending} = draft;
  return clone({ranks, confidence, target, shown, generations, confirmed, pending});
}

/* ---------- Item timer ---------- */

// Move the running segment into the stored totals of the open item.
function timerFold() {
  if (timerSince === null || !state?.visit) return;
  const elapsed = Math.max(0, Math.floor(performance.now() - timerSince));
  timerSince += elapsed;
  itemEntry(state.visit.task, state.visit.scene).time_ms += elapsed;
  state.visit.ms += elapsed;
}

function timerPause() {
  timerFold();
  timerSince = null;
}

function timerResume() {
  if (timerSince === null && state?.visit && document.visibilityState !== 'hidden') {
    timerSince = performance.now();
  }
}

// Accumulated time of the open item, used for the display and for event times.
function itemTime() {
  timerFold();
  return state.visit ? itemEntry(state.visit.task, state.visit.scene).time_ms : 0;
}

function showTimer() {
  if (timerText) timerText.textContent = mmss(state.visit ? itemTime() : itemEntry(state.task, state.scene).time_ms);
}

function playEvent(draft, type, extra = {}) {
  draft.play_events.push({
    type,
    t_ms: itemTime(),
    ...extra
  });
  save();
}

/* ---------- Start and navigation ---------- */

function compatibleState(saved) {
  if (saved?.version === study.version && saved.order && saved.items) {
    for (const task of quizTasks) {
      saved.order[task] ??= study[task].map(scene => scene.id);
      saved.items[task] ??= {};
    }
  }
  return saved?.version === study.version && saved.order?.candidates &&
    taskIds.every(task => Array.isArray(saved.order[task]) && saved.items?.[task]);
}

function begin(name = null) {
  const order = {candidates: {}};
  for (const task of taskIds) {
    const random = rng(hash(pid + ':' + task));
    const ids = study[task].map(scene => scene.id);
    order[task] = isQuiz(task) ? ids : shuffle(ids, random);
    for (const scene of study[task]) {
      if (scene.candidates) order.candidates[scene.id] = shuffle(scene.candidates.map(c => c.id), random);
    }
  }
  state = read(key(), null);
  if (!compatibleState(state)) state = {
    version: study.version,
    session_id: crypto.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    order,
    items: Object.fromEntries(taskIds.map(id => [id, {}])),
    intro_seen: {},
    task_order: [],
    item_order: [],
    visit_count: 0,
    visit: null,
    screen: null,
    task: null,
    scene: null
  };
  state.submitted_tasks ??= {};
  state.task_answers ??= {};
  state.task_answers.success ??= {ranks: {}, rank_events: []};
  state.task_answers.survey ??= {ratings: {}, text: {}};
  // Old per-scene submissions are editable until the participant submits the task.
  for (const task of taskIds.filter(task => !isSubmitted(task))) {
    for (const [id, entry] of Object.entries(state.items[task])) {
      if (entry.revision && !hasAnswers(task, id, entry.draft)) {
        entry.draft = {...newDraft(), ...entry.submitted};
      }
    }
  }
  state.name = name;
  if (token && !state.consent) return consentScreen();
  enter();
}

function enter() {
  // A generation request from a previous page load can no longer deliver its result.
  for (const entry of Object.values(state.items.q3)) {
    const pending = entry.draft?.generations?.at(-1);
    if (pending?.ok === null) pending.ok = false;
  }
  // There is no end state any more. States saved by the old End button open like any other.
  delete state.exited;
  // Back to the last page: a category grid, History or the open item. A visit left open by a
  // closed page is recorded by navigate().
  const {screen, task, scene} = state;
  if (screen === 'history') return navigate('history');
  if (screen === 'survey') return navigate('survey', 'survey');
  if (taskIds.includes(task)) {
    if (isQuiz(task) && isSubmitted(task)) return navigate('results', task);
    if (screen === 'ranking' && task === 'success' && answeredCount(task) === problemIds(task).length) return navigate(screen, task);
    if (screen === 'item' && state.order[task].includes(scene)) return navigate('item', task, scene);
    if (['category', 'intro', 'item'].includes(screen)) return navigate('category', task);
  }
  // New participants and old End states start at the first unfinished category, then the survey.
  const first = taskIds.find(id => !isSubmitted(id));
  if (first) navigate('category', first);
  else if (isSubmitted('survey')) navigate('history');
  else navigate('survey', 'survey');
}

// 나가기: close the open item, record the progress, send everything, back to the login.
function leaveStudy() {
  leaveItem();
  const completed = {}, itemTimes = {};
  for (const task of taskIds) {
    completed[task] = isSubmitted(task) ? problemIds(task).length : 0;
    itemTimes[task] = Object.fromEntries(state.order[task].map(id => [id, state.items[task][id]?.time_ms ?? 0]));
  }
  state.logout_count = (state.logout_count ?? 0) + 1;
  queueRecord(`logout:${state.logout_count}`, {type: 'logout', task: 'logout', completed, item_times: itemTimes});
  save();
  void flush();
  beaconState();
  writeSession(null);
  loginScreen();
}

function navigate(screen, task = null, scene = null) {
  leaveItem();
  if (isQuiz(task) && isSubmitted(task)) {
    screen = 'results';
    scene = null;
  }
  Object.assign(state, {screen, task, scene});
  // task_order: the order in which categories were started, i.e. their first thumbnail click.
  if ((screen === 'intro' || screen === 'item') && !state.task_order.includes(task)) state.task_order.push(task);
  if (screen === 'item') openItem(task, scene);
  save();
  globalThis.scrollTo?.(0, 0);
  render();
  void flush();
}

function openItem(task, id) {
  const entry = itemEntry(task, id);
  const name = `${task}:${id}`;
  if (!state.item_order.includes(name)) state.item_order.push(name);
  if (isSubmitted(task)) return;
  entry.visits++;
  entry.draft ??= newDraft();
  state.visit = {task, scene: id, ms: 0};
  timerResume();
}

// Leaving an item page without submitting closes the visit with a visit record.
function leaveItem() {
  if (!state.visit) return;
  timerPause();
  const {task, scene, ms} = state.visit;
  itemEntry(task, scene).last_visit_ms = ms;
  queueRecord(`visit:${++state.visit_count}`, {
    type: 'visit',
    task,
    scene_id: scene,
    item_number: itemNumber(task, scene),
    revision: itemEntry(task, scene).revision,
    t_visit_ms: ms,
    t_item_ms: itemEntry(task, scene).time_ms
  });
  state.visit = null;
}

/* ---------- Shell ---------- */

// Pitch coordinates are in metres. The same drawing is cropped by each brand surface.
const pitch = `<svg class="brand-pitch" viewBox="0 0 105 68" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false"
  fill="none" stroke="#fff" stroke-width="1.5">
  <rect width="105" height="68"/>
  <path d="M52.5 0v68 M0 13.84h16.5v40.32H0 M105 13.84H88.5v40.32H105
    M0 24.84h5.5v18.32H0 M105 24.84h-5.5v18.32h5.5"/>
  <circle cx="52.5" cy="34" r="9.15"/>
  <circle cx="52.5" cy="34" r=".18"/>
  <circle cx="11" cy="34" r=".18"/>
  <circle cx="94" cy="34" r=".18"/>
  <path d="M16.5 26.69a9.15 9.15 0 0 1 0 14.62 M88.5 26.69a9.15 9.15 0 0 0 0 14.62
    M0 1a1 1 0 0 0 1-1 M104 0a1 1 0 0 0 1 1 M105 67a1 1 0 0 0-1 1 M1 68a1 1 0 0 0-1-1"/>
</svg>`;

// Study title in two parts. CSS shows it on one row, stacked, or as the course line only.
function brand() {
  const node = el('div', {class: 'brand'}),
    title = el('span', {class: 'brand-title'});
  node.innerHTML = pitch;
  title.append(el('span', {class: 'brand-course'}, s.titleCourse),
    el('span', {class: 'brand-sep'}, ' : '),
    el('span', {class: 'brand-name'}, s.titleProject));
  node.append(el('img', {src: './kaist.svg', alt: 'KAIST', class: 'brand-logo'}), title);
  return node;
}

function steps(task) {
  const list = el('ol', {class: 'steps'});
  for (const step of tasks[task].steps) list.append(el('li', {}, step));
  for (const note of tasks[task].notes || []) list.append(el('li', {class: 'note'}, note));  // marked * instead of a number
  return list;
}

function shell() {
  const root = el('div', {class: 'shell'}),
    side = el('aside', {class: 'sidebar'}),
    head = el('div', {class: 'side-head'}),
    who = el('div', {class: 'who'});
  if (state.name) who.append(el('strong', {class: 'who-name'}, state.name));
  who.append(button(s.leave, 'end-link', leaveStudy));
  head.append(brand(), who);
  const nav = el('nav', {class: 'nav', 'aria-label': s.menu});
  for (const id of [...navTasks, 'history']) {
    const isHistory = id === 'history';
    const active = isHistory ? state.screen === 'history' : state.screen !== 'history' && state.task === id;
    const item = button('', `nav-item${active ? ' active' : ''}`,
      () => isHistory ? navigate('history') : id === 'survey' ? navigate('survey', id) : navigate('category', id));
    if (active) item.setAttribute('aria-current', 'page');
    const icon = el('span', {class: 'nav-icon'});
    icon.innerHTML = lineIcon(id);
    item.append(icon, el('span', {class: 'nav-label'}, isHistory ? s.history : id === 'survey' ? s.surveyTitle : tasks[id].title));
    if (!isHistory) item.append(el('span', {class: 'nav-count'}, progressText(id)));
    nav.append(item);
  }
  side.append(head, nav);
  // The guide follows the open category, except on its one-time instruction page.
  if (state.screen === 'category' || state.screen === 'item') {
    const guide = el('section', {class: 'side-guide'});
    guide.append(el('h2', {}, s.guide), steps(state.task));
    side.append(guide);
  }
  const main = el('div', {class: 'main'});
  root.append(side, main);
  app.append(root);
  // Keep the active tab visible in the scrolling mobile tab row.
  const current = nav.querySelector('[aria-current]');
  if (current?.offsetWidth && nav.scrollWidth > nav.clientWidth) {
    nav.scrollLeft = current.offsetLeft - (nav.clientWidth - current.offsetWidth) / 2;
  }
  return main;
}

function render() {
  clear();
  const main = shell();
  if (state.screen === 'history') historyPage(main);
  else if (state.screen === 'survey') surveyPage(main);
  else if (state.screen === 'results') quizResults(main);
  else if (state.screen === 'ranking') successRanking(main);
  else if (state.screen === 'item') itemPage(main);
  else if (state.screen === 'intro') introPage(main);
  else categoryPage(main);
}

/* ---------- Pages ---------- */

// Shown once per category, on its first thumbnail click. OK opens the clicked item.
function introPage(main) {
  const task = state.task, id = state.scene;
  const section = el('section', {class: 'intro'});
  section.append(el('h1', {class: 'page-title'}, tasks[task].title), steps(task),
    button(s.confirm, 'primary intro-ok', () => {
      state.intro_seen[task] = true;
      navigate('item', task, id);
    }));
  main.append(section);
}

function openScene(task, id) {
  navigate(state.intro_seen[task] ? 'item' : 'intro', task, id);
}

// The mobile guide, folded behind a button. Wide screens show it in the sidebar instead.
function guideToggle(task) {
  const panel = el('div', {class: 'guide-panel', id: 'guide-panel'});
  panel.append(steps(task));
  panel.hidden = !guideOpen;
  const toggle = button(s.guide, 'guide-toggle', () => {
    guideOpen = !guideOpen;
    panel.hidden = !guideOpen;
    toggle.setAttribute('aria-expanded', String(guideOpen));
  });
  toggle.setAttribute('aria-controls', 'guide-panel');
  toggle.setAttribute('aria-expanded', String(guideOpen));
  return {toggle, panel};
}

function categoryPage(main) {
  const task = state.task, order = state.order[task];
  const section = el('section', {class: 'category'}),
    head = el('div', {class: 'title-row'}),
    {toggle, panel} = guideToggle(task),
    grid = el('div', {class: 'scene-grid', style: `--cols: ${order.length > 4 ? 3 : 2}`});
  head.append(el('h1', {}, tasks[task].title), toggle);
  head.append(el('span', {class: 'grid-progress'}, progressText(task)));
  section.append(head, panel, grid);
  taskSubmitArea(section, task);
  main.append(section);
  order.forEach((id, i) => {
    const scene = study[task].find(x => x.id === id),
      time = state.items[task][id]?.time_ms ?? 0,
      complete = isAnswered(task, id);
    const card = button('', `scene-card${complete ? ' done' : ''}`, () => openScene(task, id));
    const thumb = el('span', {class: 'scene-thumb'}),
      preview = el('img', {src: scene.video.poster, alt: ''}),
      info = el('span', {class: 'scene-info'});
    thumb.append(preview);
    if (!isQuiz(task)) thumb.append(el('span', {class: 'scene-num'}, String(i + 1)));
    // Show accumulated time and whether this scene has an answer.
    const shown = time >= 1000 ? mmss(time) : '';
    const badge = complete ? [s.taskDone, shown].filter(Boolean).join(' · ') : shown;
    if (badge) thumb.append(el('span', {class: 'scene-badge'}, badge));
    if (complete) thumb.append(el('span', {class: 'scene-bar', 'aria-hidden': 'true'}));
    info.append(el('span', {class: 'scene-title'}, itemLabel(task, id)));
    card.append(thumb, info);
    grid.append(card);
  });
  if (task === 'success') grid.append(rankButton());
}

function itemPage(main) {
  const task = state.task, id = state.scene;
  const scene = study[task].find(x => x.id === id),
    entry = itemEntry(task, id),
    draft = isSubmitted(task) ? {...newDraft(), ...clone(entry.submitted)} : entry.draft;
  const section = el('section', {class: `item ${task}${isSubmitted(task) ? ' locked' : ''}`}),
    head = el('div', {class: 'task-head'}),
    crumbs = el('nav', {class: 'crumbs', 'aria-label': s.breadcrumb});
  crumbs.append(button(tasks[task].title, 'crumb-link', () => navigate('category', task)),
    el('span', {class: 'crumb-sep', 'aria-hidden': 'true'}, '›'),
    el('span', {class: 'crumb-current', 'aria-current': 'page'}, itemLabel(task, id)));
  const {toggle, panel} = guideToggle(task);
  const timer = el('div', {class: 'timer', role: 'timer', 'aria-label': s.timeSpent});
  timer.innerHTML = lineIcon('timer');
  timerText = el('span', {class: 'timer-text'});
  timer.append(timerText);
  head.append(crumbs, toggle, timer);
  section.append(head, panel);
  main.append(section);
  showTimer();
  let ticks = 0;
  const handle = setInterval(() => {
    showTimer();
    if (++ticks % 5 === 0) save();
  }, 1000);
  cleanup.push(() => clearInterval(handle));
  if (isQuiz(task)) quizItem(section, scene, draft);
  else if (task === 'q3') q3(section, scene, draft);
  else rankingTask(section, scene, draft);
}

function summary(task, id, answers) {
  if (task === 'select') return [teamPlayer('blue', answers.choice)];
  if (task === 'success') return [outcome(answers.success) + ' · ' + s.myRank + ' ' + ordinal(state.task_answers.success.ranks[id])];
  if (task !== 'q3') {
    const order = state.order.candidates[id], ranks = answers.ranks;
    return [order.filter(c => ranks[c]).sort((a, b) => ranks[a] - ranks[b])
      .map(c => `${ordinal(ranks[c])} ${letterOf(order.indexOf(c))}`).concat(`${s.confidence} ${answers.confidence}`).join(' · ')];
  }
  const picks = q3Picks(answers);
  if (answers.ratings) {  // answers from before 12-13: one set of three ratings per scene
    const scores = ['follow', 'realism', 'useful'].map(k => answers.ratings[k]).join(' · ');
    return [`${s.picks} ${pickedTargets(answers).join(' → ') || '—'} · ${s.ratingsShort} ${scores}`];
  }
  const scores = pick => Q3_RATINGS.map(k => pick.ratings?.[k] ?? '-').join('·');
  const player = pick => pick.target === pick.actor ? `${pick.target} ${s.dribble}` : String(pick.target);
  return [`${s.picks} ` + picks.map(pick => `${player(pick)} (${scores(pick)})`).join(' · ')];
}

const surveySummary = answers => `${s.ratingsShort} ` + SURVEY_RATINGS.map(k => answers.ratings[k]).join(' · ');

function historyPage(main) {
  const section = el('section', {class: 'history'});
  section.append(el('h1', {class: 'page-title'}, s.history));
  if (taskIds.every(isSubmitted) && isSubmitted('survey')) section.append(el('p', {class: 'all-done'}, s.allDone));
  main.append(section);
  const groups = taskIds.filter(isSubmitted).map(task => ({
    title: tasks[task].title,
    rows: problemIds(task).map((id, i) => ({id, number: i + 1, entry: state.items[task][id]}))
      .filter(row => row.entry?.revision)
      .map(({id, number, entry}) => ({
        number: String(number), name: itemLabel(task, id), lines: summary(task, id, entry.submitted),
        time: mmss(entry.time_ms), open: () => navigate('item', task, id)
      }))
  })).filter(group => group.rows.length);
  if (isSubmitted('survey')) {
    groups.push({title: s.surveyTitle, rows: [{number: '-', name: s.surveyTitle,
      lines: [surveySummary(state.task_answers.survey)], time: '-', open: () => navigate('survey', 'survey')}]});
  }
  if (!groups.length) {
    section.append(el('p', {class: 'empty'}, s.historyEmpty));
    return;
  }
  // Wide screens: one table. Narrow screens: the same rows as stacked cards.
  const panel = el('div', {class: 'table-panel'}),
    table = el('table', {class: 'history-table'}),
    thead = el('thead'),
    headRow = el('tr'),
    body = el('tbody');
  for (const label of [s.colTask, s.colScene, s.colAnswer, s.colTime]) headRow.append(el('th', {scope: 'col'}, label));
  const actionHead = el('th', {scope: 'col'});
  actionHead.append(el('span', {class: 'sr-only'}, s.review));
  headRow.append(actionHead);
  thead.append(headRow);
  table.append(thead, body);
  panel.append(table);
  const cards = el('div', {class: 'history-cards'});
  for (const {title, rows} of groups) {
    const group = el('section', {class: 'history-group'});
    group.append(el('h2', {}, title));
    rows.forEach(({number, name, lines, time, open}, i) => {
      const row = el('tr');
      if (i === 0) row.append(el('th', {scope: 'rowgroup', rowspan: String(rows.length), class: 'h-task'}, title));
      const answer = el('td', {class: 'h-answer'});
      for (const line of lines) answer.append(el('span', {}, line));
      const action = el('td', {class: 'h-action'});
      action.append(button(s.review, 'secondary review', open));
      row.append(el('td', {class: 'h-scene'}, number), answer, el('td', {class: 'h-time'}, time), action);
      body.append(row);
      const card = el('div', {class: 'history-card'}),
        top = el('div', {class: 'hc-top'}),
        text = el('p', {class: 'hc-answer'});
      top.append(el('strong', {}, name), el('span', {class: 'hc-time'}, time));
      for (const line of lines) text.append(el('span', {}, line));
      card.append(top, text, button(s.review, 'secondary review', open));
      group.append(card);
    });
    cards.append(group);
  }
  section.append(panel, cards);
}

// The final survey after Q5. Its questions show at any time, but it can be submitted only after Q5 (12-14).
// It is read-only after its own submission.
function surveyPage(main) {
  const section = el('section', {class: 'survey'});
  section.append(el('h1', {class: 'page-title'}, s.surveyTitle));
  main.append(section);
  if (!isSubmitted('q3')) {
    section.append(el('p', {class: 'survey-wait'}, s.surveyLocked(tasks.q3.title)),
      button(tasks.q3.title, 'secondary survey-open-q3', () => navigate('category', 'q3')));
  }
  const locked = isSubmitted('survey'), answers = state.task_answers.survey;
  const items = el('div', {class: 'survey-items'});
  for (const name of SURVEY_ITEMS) {
    const question = s.surveyQuestions[name];
    if (SURVEY_RATINGS.includes(name)) {
      const field = ratingField(question, answers.ratings[name], n => {
        answers.ratings[name] = n;
        save();
        refreshProgress();
      }, name === 'waitTime' ? s.waitAnchors : undefined);
      for (const b of field.querySelectorAll('button')) b.disabled = locked;
      items.append(field);
      continue;
    }
    const id = 'survey-' + name, wrap = el('div', {class: 'survey-text'});
    const box = el('textarea', {id, rows: '4', maxlength: '2000'});
    box.value = answers.text[name] ?? '';
    box.disabled = locked;
    box.addEventListener('input', () => {
      answers.text[name] = box.value;
      save();
      refreshProgress();
    });
    wrap.append(el('label', {for: id}, question), box);
    items.append(wrap);
  }
  section.append(items);
  taskSubmitArea(section, 'survey', s.surveySubmit);
}

/* ---------- Task screens ---------- */

// Each clip has its own play button, track and time under it. Starting one pauses the others, so one clip plays at a
// time. Q3/Q4 clips wait for the participant to press play; the single quiz clip (autoplay) starts once loaded.
function clipPlayers(draft, items, error, autoplay = false) {
  const controller = new AbortController();
  const {signal} = controller;
  const urls = [];
  function failed() {
    if (signal.aborted) return;
    error.hidden = false;
    players.forEach(player => player.halt());
  }
  const players = items.map(({video, bar, candidate, label = '', path}) => {
    const named = text => label ? `${label} ${text}` : text;
    const tag = candidate ? {candidate} : {};
    const toggle = button('', 'transport');
    const track = el('input', {class: 'rank-track', type: 'range', min: '0', max: '8',
      step: '0.01', 'aria-label': named(s.progress)});
    const time = el('span', {class: 'play-time'});
    bar.append(toggle, track, time);
    let ready = false, playing = false, duration = 8, at = 0, playRequest = 0, icon;
    function display() {
      const kind = playing ? 'pause' : at >= duration ? 'replay' : 'play';
      if (kind !== icon) {
        icon = kind;
        toggle.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[kind]}</svg>`;
        toggle.setAttribute('aria-label', named(s[kind]));
      }
      toggle.disabled = track.disabled = !ready || !error.hidden;
      track.value = String(at);
      time.textContent = mmss(at * 1000) + ' / ' + mmss(duration * 1000);
    }
    function seek(value) {
      at = Math.max(0, Math.min(duration, value));
      video.currentTime = at;
      display();
    }
    function read() {
      if (playing) at = Math.min(duration, video.currentTime);
    }
    function pause() {
      playRequest++;
      playing = false;
      video.pause();
      display();
    }
    function play(automatic = false) {
      const request = ++playRequest;
      const ended = at >= duration;
      if (ended) seek(0);
      for (const other of players) if (other !== player) other.interrupt();
      playing = true;
      playEvent(draft, ended ? 'replay' : 'play', {...tag, time: at, ...(automatic ? {automatic} : {})});
      display();
      video.play().catch(() => {
        if (!signal.aborted && playRequest === request) pause();
      });
    }
    const player = {
      tick() { if (playing) { read(); display(); } },
      halt: pause,
      // Another clip started: stop this one and say why in the events.
      interrupt() {
        if (!playing) return;
        read();
        pause();
        playEvent(draft, 'pause', {...tag, time: at, automatic: true});
      }
    };
    toggle.onclick = () => {
      if (!playing) return play();
      read();
      pause();
      playEvent(draft, 'pause', {...tag, time: at});
    };
    video.addEventListener('click', () => toggle.click());
    track.oninput = () => seek(Number(track.value));
    track.onchange = () => playEvent(draft, 'seek', {...tag, time: at});
    video.addEventListener('ended', () => {
      if (signal.aborted || !playing) return;
      pause();
      seek(duration);
      save();
    });
    video.addEventListener('error', failed);
    video.addEventListener('loadedmetadata', () => {
      if (signal.aborted) return;
      if (Number.isFinite(video.duration) && video.duration > 0) duration = video.duration;
      track.max = String(duration);
      ready = true;
      display();
      if (autoplay && error.hidden) play(true);
    }, {once: true});
    (async () => {
      try {
        const blob = await videoBlob('./' + path, signal);
        if (signal.aborted) return;
        const url = URL.createObjectURL(blob);
        urls.push(url);
        video.src = url;
      } catch {
        failed();
      }
    })();
    display();
    return player;
  });
  const tick = setInterval(() => players.forEach(player => player.tick()), 100);
  cleanup.push(() => {
    controller.abort();
    clearInterval(tick);
    items.forEach(({video}) => video.pause());
    urls.forEach(url => URL.revokeObjectURL(url));
  });
}

// Playback controls and Next. Wide screens keep it stuck to the bottom of the window.
function makeDock(section) {
  const bar = el('div', {class: 'dock'}),
    slot = el('div', {class: 'dock-controls'});
  bar.append(slot);
  section.append(bar);
  return {bar, slot};
}

function refreshProgress() {
  app.querySelectorAll('.nav-count').forEach((node, i) => { node.textContent = progressText(navTasks[i]); });
  const submit = app.querySelector('.submit');
  if (submit) submit.disabled = !canSubmit(state.task);
  const confirm = app.querySelector('.confirm-submit');
  if (confirm && !canSubmit(state.task)) app.querySelector('.cancel-submit').click();
}

function taskSubmitArea(parent, task, label = s.submitTask) {
  if (isSubmitted(task)) return;
  const area = el('div', {class: 'task-submit-area'});
  const submit = button(label, 'primary submit', () => {
    if (!canSubmit(task)) return;
    const message = el('span', {id: 'submit-warning'}, s.submitWarning);
    const cancel = button(s.cancel, 'secondary cancel-submit', () => {
      area.replaceChildren(submit);
      submit.disabled = !canSubmit(task);
      submit.focus?.();
    });
    const confirm = button(s.submit, 'primary confirm-submit', () => submitTask(task));
    cancel.setAttribute('aria-describedby', 'submit-warning');
    confirm.setAttribute('aria-describedby', 'submit-warning');
    area.replaceChildren(message, cancel, confirm);
    cancel.focus?.();
  });
  submit.disabled = !canSubmit(task);
  area.append(submit);
  parent.append(area);
}

function sceneNavigation(section) {
  const footer = el('div', {class: 'bottom'}),
    steps = el('div', {class: 'step-nav'}),
    order = state.order[state.task],
    index = order.indexOf(state.scene),
    move = offset => () => navigate('item', state.task, order[index + offset]),
    prev = button(s.prevScene, 'secondary step-prev', move(-1)),
    next = button(s.nextScene, 'secondary step-next', move(1));
  prev.disabled = index <= 0;
  next.disabled = index >= order.length - 1;
  steps.append(prev, state.task === 'success' && index === order.length - 1 ? rankButton() : next);
  footer.append(steps);
  taskSubmitArea(footer, state.task);
  section.append(footer);
}

const teamPlayer = (team, number) => `${s[team]} ${number}`;
const outcome = success => success ? s.won : s.lost;
const percent = p => (100 * p).toFixed(1) + '%';
const quizResponse = (task, draft) => task === 'select' ? {choice: draft.choice} : {success: draft.success};

function actualAnswer(task, answer) {
  if (task === 'select') {
    return `${s.correctAnswer}: ${teamPlayer('blue', answer.receiver)} · ${s.modelChance} ${percent(answer.probs[answer.receiver])}`;
  }
  const receiver = answer.success ? '' : ` (${s.received}: ${teamPlayer(answer.receiver.team, answer.receiver.number)})`;
  return `${s.outcome}: ${outcome(answer.success)}${receiver} · ${s.successChance} ${percent(answer.prob)}`;
}

function answerImage(answer, label) {
  return el('img', {class: 'quiz-image', src: answer.image, alt: label});
}

function rankButton() {
  const b = button(s.rankTitle, 'secondary quiz-rank-link', () => navigate('ranking', 'success'));
  b.disabled = answeredCount('success') !== problemIds('success').length;
  return b;
}

function quizItem(section, scene, draft) {
  const task = state.task, key = task === 'select' ? 'choice' : 'success';
  const video = el('video', {class: 'quiz-image', playsinline: '', poster: scene.video.poster});
  video.muted = true;
  const bar = el('div', {class: 'controls'});
  const error = el('div', {role: 'alert'});
  error.append(el('span', {}, s.loadError), button(s.retry, 'secondary', render));
  error.hidden = true;
  section.append(video, bar, error);
  clipPlayers(draft, [{video, bar, path: scene.video.src}], error, true);
  const options = task === 'select' ? scene.options : [true, false];
  const group = el('div', {class: 'quiz-options'});
  const feedback = el('div', {'aria-live': 'polite'});
  section.append(el('h2', {}, s[task + 'Question']), group, feedback);
  sceneNavigation(section);
  // Once every problem has an answer, each one links back to the ranking (the last one always does).
  if (task === 'success' && answeredCount(task) === problemIds(task).length && !section.querySelector('.quiz-rank-link')) {
    section.querySelector('.bottom').append(rankButton());
  }

  function update() {
    const revealed = scene.tutorial && draft[key] !== undefined;
    options.forEach((value, index) => {
      const b = group.children[index];
      b.setAttribute('aria-pressed', String(draft[key] === value));
      b.disabled = revealed;
    });
    if (revealed) {
      const answer = actualAnswer(task, scene.answer);
      feedback.replaceChildren(el('p', {}, answer), answerImage(scene.answer, answer));
    }
    const rank = section.querySelector('.quiz-rank-link');
    if (rank) rank.disabled = answeredCount(task) !== problemIds(task).length;
    refreshProgress();
  }
  for (const value of options) {
    group.append(button(task === 'select' ? String(value) : outcome(value), 'secondary', () => {
      draft[key] = value;
      if (scene.tutorial) {
        queueRecord(`tutorial:${task}:${scene.id}`, {type: 'tutorial', task, scene_id: scene.id, answer: quizResponse(task, draft)});
        void flush();
      }
      save();
      update();
    }));
  }
  update();
}

function successRanking(main) {
  const task = 'success', ranking = state.task_answers.success;
  const section = el('section', {class: 'category'});
  const grid = el('div', {class: 'scene-grid', style: '--cols: 3'});
  section.append(button(tasks[task].title, 'crumb-link', () => navigate('category', task)),
    el('h1', {}, s.rankTitle), el('p', {}, s.rankGuide), grid);
  for (const scene of study.success.filter(scene => !scene.tutorial)) {
    const label = itemLabel(task, scene.id);
    const card = el('div', {class: 'quiz-rank-card'});
    const replay = button('', 'scene-card', () => openScene(task, scene.id));
    replay.setAttribute('aria-label', `${label} · ${s.replayVideo}`);
    replay.append(el('img', {class: 'quiz-image', src: scene.video.poster, alt: ''}), el('strong', {}, label));
    const select = el('select', {class: 'rank-select', 'aria-label': s.rankOf.replace('{letter}', label)});
    select.append(el('option', {value: ''}, s.rankPlaceholder));
    for (let rank = 1; rank <= problemIds(task).length; rank++) select.append(el('option', {value: rank}, ordinal(rank)));
    select.value = String(ranking.ranks[scene.id] ?? '');
    select.addEventListener('change', () => {
      const rank = Number(select.value) || null;
      ranking.ranks[scene.id] = rank;
      ranking.rank_events.push({scene_id: scene.id, rank, t_client: new Date().toISOString()});
      save();
      refreshProgress();
    });
    card.append(replay, select);
    grid.append(card);
  }
  taskSubmitArea(section, task);
  main.append(section);
}

function quizScore(task, ids, answers, responses, ranks) {
  let total = 0, weight = 0, concordant = 0;
  const points = {}, modelRanks = {};
  for (const [i, id] of ids.entries()) {
    const answer = answers[id], response = responses[id];
    if (task === 'select') {
      const chosen = answer.probs[response.choice] ?? 0;
      const actual = answer.probs[answer.receiver];
      const ratio = actual > 0 ? chosen / actual : Number(chosen > 0);
      points[id] = response.choice === answer.receiver ? 20 : 20 * Math.min(1, ratio);
    } else {
      points[id] = response.success === answer.success ? 10 : 0;
      modelRanks[id] = 1 + ids.filter(other => answers[other].prob > answer.prob).length;
      for (const other of ids.slice(i + 1)) {
        const diff = answer.prob - answers[other].prob;
        weight += Math.abs(diff);
        if (diff * (ranks[other] - ranks[id]) > 0) concordant += Math.abs(diff);
      }
    }
    total += points[id];
  }
  const rankScore = weight ? concordant / weight : 1;
  if (task === 'success') total += rankScore * 50;
  return {points, modelRanks, total, rankScore};
}

// Keep the reveal images out of localStorage and the participant state sync payload.
const quizKeys = new WeakMap();
async function quizResults(main) {
  const task = state.task, owner = state, ids = problemIds(task);
  const section = el('section', {class: 'quiz-results'});
  const status = el('p', {role: 'status', class: 'quiz-total'}, s.loadingAnswers);
  section.append(el('h1', {class: 'page-title'}, tasks[task].title), status);
  main.append(section);
  let active = true;
  cleanup.push(() => { active = false; });
  if (!quizKeys.has(owner)) quizKeys.set(owner, {});
  const cache = quizKeys.get(owner);
  for (let attempt = 0; !cache[task]; attempt++) {
    try {
      await flush();
      if (!active) return;
      const response = await fetch('./api/quiz/answers', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({pid, task}), signal: AbortSignal.timeout(10000)});
      if (!response.ok) throw new Error();
      const {answers} = await response.json();
      if (!ids.every(id => answers?.[id]?.image)) throw new Error();
      cache[task] = answers;
    } catch {
      if (!active) return;
      if (attempt >= 3) {
        status.textContent = s.loadError;
        section.append(button(s.retry, 'secondary', render));
        return;
      }
      await new Promise(resolve => setTimeout(resolve, 400 * (attempt + 1)));
      if (!active) return;
    }
  }
  if (!active) return;
  const answers = cache[task], ranks = owner.task_answers.success.ranks;
  const responses = Object.fromEntries(ids.map(id => [id, owner.items[task][id].submitted]));
  const score = quizScore(task, ids, answers, responses, ranks);
  status.textContent = `${s.totalScore} ${score.total.toFixed(1)}/100${s.points}`;
  if (task === 'success') {
    const correct = ids.reduce((sum, id) => sum + score.points[id], 0);
    section.append(el('p', {}, `${s.outcomePoints} ${correct.toFixed(0)}/50${s.points} · ` +
      `${s.rankPoints} ${(50 * score.rankScore).toFixed(1)}/50${s.points}`));
  }
  section.append(el('p', {}, s[task + 'Scoring']));
  for (const id of ids) {
    const answer = answers[id], response = responses[id];
    const mine = task === 'select'
      ? `${teamPlayer('blue', response.choice)} · ${s.modelChance} ${percent(answer.probs[response.choice] ?? 0)}`
      : outcome(response.success);
    const actual = actualAnswer(task, answer);
    const points = `${score.points[id].toFixed(1)}/${task === 'select' ? 20 : 10}${s.points}`;
    const article = el('article');
    article.append(el('h2', {}, `${itemLabel(task, id)} · ${points}`), el('p', {}, `${s.myAnswer}: ${mine}`), el('p', {}, actual));
    if (task === 'success') article.append(el('p', {}, `${s.myRank} ${ordinal(ranks[id])} · ${s.modelRank} ${ordinal(score.modelRanks[id])}`));
    article.append(answerImage(answer, actual));
    section.append(article);
  }
  section.append(button(taskIds.some(id => !isSubmitted(id)) ? s.nextTask : s.history, 'primary', () => openNextTask(task)));
}

// The clips stand in one column, each with its own player and rank under it (12-10 meeting: larger clips, one
// play button per clip). Phones and wide screens use the same layout.
function rankingTask(section, scene, draft) {
  const order = state.order.candidates[scene.id], count = order.length;
  const locked = isSubmitted(state.task);
  const list = el('div', {class: 'candidate-grid'});
  const error = el('div', {role: 'alert'});
  error.append(el('span', {}, s.loadError), button(s.retry, 'secondary', render));
  error.hidden = true;
  const selects = [], items = [];
  order.forEach((id, i) => {
    const letter = letterOf(i);
    const card = el('div', {class: 'candidate'});
    const video = el('video', {class: 'rank-video', muted: '', playsinline: '', preload: 'auto',
      'aria-label': s.candidate.replace('{letter}', letter)});
    video.muted = true;
    const bar = el('div', {class: 'controls'});
    const select = el('select', {class: 'rank-select', 'aria-label': s.rankOf.replace('{letter}', letter)});
    select.disabled = locked;
    select.append(el('option', {value: ''}, s.rankPlaceholder));
    for (let rank = 1; rank <= count; rank++) select.append(el('option', {value: String(rank)}, ordinal(rank)));
    select.addEventListener('change', () => setRank(id, select.value ? Number(select.value) : null));
    const footer = el('div', {class: 'candidate-footer'});
    footer.append(el('span', {class: 'candidate-letter'}, letter), bar, select);
    card.append(video, footer);
    list.append(card);
    selects.push(select);
    items.push({video, bar, candidate: id, label: letter, path: scene.candidates.find(c => c.id === id).video});
  });
  section.append(list, error);
  // Each score carries its meaning, so participants share one yardstick for it.
  const confidence = el('fieldset', {class: 'rating confidence'});
  const scores = el('div', {class: 'rating-buttons'});
  s.confidenceLevels.forEach((meaning, i) => {
    const choice = button('', '', () => {
      draft.layout = rankLayout();
      draft.confidence = i + 1;
      save();
      refresh();
    });
    choice.append(el('span', {class: 'scale-number'}, String(i + 1)), el('span', {}, meaning));
    scores.append(choice);
  });
  confidence.append(el('legend', {}, s.confidenceQuestion), scores);
  section.append(confidence);
  const dock = makeDock(section);
  clipPlayers(draft, items, error);
  sceneNavigation(dock.bar);

  // Picking a rank another candidate holds swaps the two: it gets the previous rank, or none.
  function setRank(id, rank) {
    const prev = draft.ranks[id] ?? null;
    if (locked || prev === rank) return;
    itemEntry(state.task, scene.id).revision = 0;
    draft.layout = rankLayout();
    const t = itemTime();
    const other = rank === null ? null : order.find(o => o !== id && draft.ranks[o] === rank);
    if (rank === null) delete draft.ranks[id];
    else draft.ranks[id] = rank;
    draft.rank_events.push({candidate: id, rank, prev, t});
    if (other) {
      if (prev === null) delete draft.ranks[other];
      else draft.ranks[other] = prev;
      draft.rank_events.push({candidate: other, rank: prev, prev: rank, t});
    }
    save();
    refresh();
  }

  function refresh() {
    order.forEach((id, i) => {
      const rank = draft.ranks[id] ?? null;
      selects[i].value = rank ? String(rank) : '';
      selects[i].classList.toggle('has-rank', Boolean(rank));
    });
    const ranked = allRanked(order, draft.ranks);
    Array.from(scores.children).forEach((choice, index) => {
      choice.disabled = locked || !ranked;
      const selected = draft.confidence === index + 1;
      choice.classList.toggle('selected', selected);
      choice.setAttribute('aria-pressed', String(selected));
    });
    refreshProgress();
  }
  refresh();
}

const receiverJobs = new WeakMap();
const jobVideo = id => './api/cond/video/' + encodeURIComponent(id);
const pickedTargets = answers => (answers.generations || []).map(g => g.target).filter(Number.isInteger);
const validRating = value => Number.isInteger(value) && value >= 1 && value <= RATING_SCALE;
const isRated = (ratings, names) => names.every(name => validRating(ratings?.[name]));
const playerLabel = (scene, slot) => scene.options.find(option => option.slot === slot)?.self ? `${slot} ${s.dribble}` : String(slot);

// Drafts before 12-14 had no Next pick button. Their picks were up to three different targets in the order their
// first video arrived, each with its latest video, and a pick counted once that video was answered.
function q3Choices(generations = []) {
  const picks = [];
  for (const generation of generations) {
    if (generation.ok !== true) continue;
    const pick = picks.find(p => p.target === generation.target);
    if (pick) pick.generation = generation;
    else if (picks.length < Q3_CHOICES) picks.push({target: generation.target, generation});
  }
  return picks;
}

// The picks of a Q5 scene, in order. Picks 1 and 2 are confirmed with Next pick. The third has no Next pick:
// it counts once both questions are answered, until Redo pick takes it back.
function q3Picks(draft) {
  const generations = draft?.generations || [];
  if (!Array.isArray(draft?.confirmed)) {
    return q3Choices(generations).map(pick => pick.generation).filter(g => isRated(g.ratings, Q3_RATINGS));
  }
  const byId = id => generations.find(g => g.ok === true && g.generation_id === id);
  const picks = draft.confirmed.map(byId).filter(Boolean), pending = byId(draft.pending);
  if (pending && picks.length === Q3_CHOICES - 1 && isRated(pending.ratings, Q3_RATINGS)) picks.push(pending);
  return picks;
}

const q3Record = draft => q3Picks(draft).map((generation, i) => ({
  choice: i + 1, target: generation.target, dribble: generation.target === generation.actor,
  generation_id: generation.generation_id, ratings: generation.ratings
}));

// One 1-5 question with the end labels under the buttons (or three labels: 1, 3 and 5).
function ratingField(question, value, onPick, anchors = [s.disagree, s.agree]) {
  const field = el('fieldset', {class: 'rating'}), choices = el('div', {class: 'rating-buttons'}), buttons = [];
  const mark = chosen => buttons.forEach((b, i) => {
    b.classList.toggle('selected', i + 1 === chosen);
    b.setAttribute('aria-pressed', String(i + 1 === chosen));
  });
  for (let n = 1; n <= RATING_SCALE; n++) {
    const b = button(String(n), '', () => {
      mark(n);
      onPick(n);
    });
    buttons.push(b);
    choices.append(b);
  }
  mark(value);
  const ends = el('div', {class: anchors.length === 3 ? 'anchors three' : 'anchors'});
  ends.append(...anchors.map(label => el('span', {}, label)));
  field.append(el('legend', {}, question), choices, ends);
  return field;
}

async function videoBlob(path, signal) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw new Error(s.generateError);
  return response.blob();
}

async function generate(scene, generation, onStage) {
  const signal = AbortSignal.timeout(120000);
  const response = await fetch('./api/cond/generate', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, signal,
    body: JSON.stringify({pid, scene_id: scene.id, target: generation.target})
  });
  if (!response.ok) throw new Error(s.generateError);
  const {job_id} = await response.json();
  if (!job_id) throw new Error(s.generateError);
  generation.generation_id = job_id;
  for (;;) {
    const status = await fetch('./api/cond/job?id=' + encodeURIComponent(job_id), {signal, cache: 'no-store'});
    if (!status.ok) throw new Error(s.generateError);
    const {stage, generator, stage_ms, followed} = await status.json();
    generation.generator = generator;
    if (typeof followed === 'boolean') generation.followed = followed;
    Object.assign(generation.stage_ms, stage_ms);
    if (stage === 'done') return videoBlob(jobVideo(job_id), signal);
    if (!Object.hasOwn(s.stages, stage)) throw new Error(s.generateError);
    onStage(stage);
    await new Promise(resolve => setTimeout(resolve, 400));
  }
}

function receiverOverlay(scene, pick) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const {width, height} = scene.video;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'receiver-overlay');
  svg.setAttribute('aria-hidden', 'true');
  const rings = scene.options.map(option => {
    const circle = document.createElementNS(ns, 'circle');
    circle.setAttribute('cx', option.x);
    circle.setAttribute('cy', option.y);
    circle.setAttribute('r', 16);
    svg.append(circle);
    return circle;
  });
  let usable = () => true;
  function nearest(event) {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) * width / box.width;
    const y = (event.clientY - box.top) * height / box.height;
    let nearestSlot = null, distance = 32;
    for (const option of scene.options) {
      if (!usable(option.slot)) continue;
      const d = Math.hypot(option.x - x, option.y - y);
      if (d <= distance) {
        nearestSlot = option.slot;
        distance = d;
      }
    }
    return nearestSlot;
  }
  function highlight(slot, name) {
    rings.forEach((ring, i) => ring.classList.toggle(name, scene.options[i].slot === slot));
  }
  svg.addEventListener('pointermove', e => highlight(nearest(e), 'hovered'));
  svg.addEventListener('pointerleave', () => highlight(null, 'hovered'));
  svg.addEventListener('click', e => {
    const slot = nearest(e);
    if (slot !== null) pick(slot);
  });
  function limit(test) {
    usable = test;
    rings.forEach((ring, i) => ring.classList.toggle('off', !test(scene.options[i].slot)));
  }
  return {svg, limit, select: slot => highlight(slot, 'chosen')};
}

function q3(section, scene, draft) {
  const entry = itemEntry('q3', scene.id), owner = state, locked = isSubmitted('q3');
  draft.generations = (draft.generations || []).filter(g => Number.isInteger(g.target));
  draft.shown ??= draft.lastJobId ?? null;  // drafts before 12-13 named the shown result lastJobId
  const byId = id => draft.generations.find(g => g.ok === true && g.generation_id === id) ?? null;
  if (!Array.isArray(draft.confirmed)) {  // drafts before 12-14: their answered picks count as confirmed
    draft.confirmed = q3Picks(draft).map(g => g.generation_id);
    draft.pending = draft.confirmed.includes(draft.shown) ? null : byId(draft.shown)?.generation_id ?? null;
    if (!locked) save();
  }
  const job = receiverJobs.get(draft) || {stage: null};
  receiverJobs.set(draft, job);
  // showing: the clip on screen, 'obs', 'decision' (the paused last observed frame) or 'result'.
  let mode = 'loading', showing = null, video, objectUrl, loadController;
  const layout = el('div', {class: 'q3-layout'}), media = el('div', {class: 'q3-media'});
  const panel = el('div', {class: 'q3-panel'}), frame = el('div', {class: 'receiver-frame'});
  const overlay = receiverOverlay(scene, pick);
  const stage = el('span', {class: 'generation-stage', role: 'status'});
  const row = el('div', {class: 'receiver-buttons'});
  const error = el('p', {class: 'error', role: 'alert'}, s.generateError);
  const picksRow = el('div', {class: 'choice-row'});
  const ratings = el('div', {class: 'ratings'});
  const actions = el('div', {class: 'pick-actions'});
  const doneNote = el('p', {class: 'choice-done'}, s.sceneDone);
  const buttons = scene.options.map(option => {
    const choice = button(playerLabel(scene, option.slot), '', () => pick(option.slot));
    row.append(choice);
    return choice;
  });
  media.append(frame, row);
  panel.append(error, picksRow, ratings, actions, doneNote);
  const shownGeneration = () => byId(draft.shown);
  // Confirmed picks come from Next pick. The pending pick is the result on screen before it is confirmed.
  const confirmed = () => draft.confirmed.map(byId).filter(Boolean);
  const pending = () => byId(draft.pending);
  const finished = () => confirmed().length >= Q3_CHOICES;  // drafts before 12-14 can hold three confirmed picks
  const complete = () => q3Picks(draft).length === Q3_CHOICES;
  // A confirmed player cannot be picked again. The pending player can, after Redo pick.
  const allowed = slot => !finished() && !confirmed().some(g => g.target === slot);
  layout.append(media, panel);
  section.append(layout);
  const dock = makeDock(section);
  const replay = button(s.replayVideo, 'secondary replay-video', () => {
    playEvent(draft, 'replay', {clip: mode === 'result' ? 'generated' : 'obs'});
    if (!objectUrl) return showVideo(locked && shownGeneration() ? 'result' : 'obs');
    if (mode !== 'result') mode = 'obs';
    video.currentTime = 0;
    play();
    refresh();
  });
  // Redo pick drops the pending result: it stays in the generation log but is not one of the scene's picks.
  const redo = button(s.pickRedo, 'secondary pick-redo', () => {
    const current = pending();
    if (locked || job.stage || !current) return;
    playEvent(draft, 'redo', {generation_id: current.generation_id});
    draft.pending = draft.shown = draft.target = null;
    save();
    drawRatings();
    void showVideo('decision');
  });
  // Next pick confirms the answered pending result of pick 1 or 2 and opens the next pick. Pick 3 never has it.
  const canConfirm = current => Boolean(current) && confirmed().length < Q3_CHOICES - 1 &&
    draft.shown === current.generation_id && isRated(current.ratings, Q3_RATINGS);
  const next = button(s.pickNext, 'primary pick-next', () => {
    const current = pending();
    if (locked || job.stage || !canConfirm(current)) return;
    draft.confirmed.push(current.generation_id);
    draft.pending = draft.shown = draft.target = null;
    playEvent(draft, 'confirm', {generation_id: current.generation_id});
    drawRatings();
    void showVideo('decision');
  });
  actions.append(redo, next);
  dock.slot.append(replay);
  sceneNavigation(dock.bar);

  function refresh() {
    const current = pending();
    const choosing = !locked && mode === 'decision' && !job.stage && !current;
    // SVG elements do not implement HTMLElement.hidden.
    overlay.svg.style.display = choosing ? '' : 'none';
    overlay.limit(allowed);
    overlay.select(draft.target);
    stage.hidden = !job.stage;
    stage.textContent = s.stages[job.stage] || '';
    buttons.forEach((b, i) => {
      b.disabled = !choosing || !allowed(scene.options[i].slot);
      const selected = scene.options[i].slot === draft.target;
      b.classList.toggle('selected', selected);
      b.setAttribute('aria-pressed', String(selected));
    });
    replay.disabled = Boolean(job.stage) || mode === 'loading';
    actions.hidden = locked;
    redo.disabled = Boolean(job.stage) || !current || draft.shown !== current.generation_id;
    next.disabled = Boolean(job.stage) || mode === 'loading' || !canConfirm(current);
    doneNote.hidden = locked || !complete();
    ratings.hidden = !shownGeneration() || showing !== 'result';
    const fixed = locked || Boolean(job.stage) || draft.confirmed.includes(draft.shown);
    for (const b of ratings.querySelectorAll('button')) b.disabled = fixed;
    drawPicks();
    refreshProgress();
  }

  // Pick 1-3: the confirmed picks, then the pending one. Once the scene is complete each opens its result again.
  function drawPicks() {
    const current = pending(), picks = current ? [...confirmed(), current] : confirmed();
    picksRow.replaceChildren();
    for (let i = 0; i < Q3_CHOICES; i++) {
      const generation = picks[i];
      const on = Boolean(generation) && showing === 'result' && generation.generation_id === draft.shown;
      const chip = button('', on ? 'selected' : '', () => {
        draft.shown = generation.generation_id;
        draft.target = generation.target;
        save();
        drawRatings();
        void showVideo('result');
      });
      chip.append(el('span', {class: 'choice-number'}, s.choiceN(i + 1)),
        el('span', {class: 'choice-player'}, generation ? playerLabel(scene, generation.target) : '-'));
      chip.setAttribute('aria-pressed', String(on));
      chip.disabled = !generation || Boolean(job.stage) || !(locked || complete() || generation === current);
      picksRow.append(chip);
    }
  }

  function drawRatings() {
    ratings.replaceChildren();
    const current = shownGeneration();
    if (!current) return;
    for (const name of Q3_RATINGS) {
      const question = name === 'follow' && current.target === current.actor ? s.followDribble : s[name];
      ratings.append(ratingField(question, current.ratings?.[name], n => {
        current.ratings = {...current.ratings, [name]: n};
        save();
        refresh();
      }));
    }
  }

  function releaseVideo() {
    loadController?.abort();
    video?.pause();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    video = null;
  }
  function play() {
    // If autoplay is blocked, the dock's replay button supplies a user gesture.
    video.play().catch(() => {});
  }
  async function showVideo(kind, blob) {
    releaseVideo();
    mode = 'loading';
    showing = kind;
    const player = el('video', {playsinline: '', muted: '', preload: 'auto', 'aria-label': s.q3Title});
    player.muted = true;
    video = player;
    loadController = new AbortController();
    frame.replaceChildren(player, overlay.svg, stage);
    refresh();
    function failed() {
      if (player !== video) return;
      error.hidden = false;
      if (kind === 'result' && !locked) return showVideo('decision');
      releaseVideo();
      mode = 'error';
      refresh();
    }
    player.addEventListener('error', failed);
    player.addEventListener('ended', () => {
      if (player === video && kind !== 'result') {
        mode = 'decision';
        refresh();
      }
    });
    if (kind === 'decision') {
      player.addEventListener('loadedmetadata', () => {
        if (player === video) player.currentTime = (scene.obs_frames - 0.5) / scene.fps;
      });
      player.addEventListener('seeked', () => {
        if (player === video && mode === 'loading') {
          mode = 'decision';
          refresh();
        }
      });
    }
    try {
      blob ??= await videoBlob(kind === 'result' ? jobVideo(draft.shown) : './' + scene.video.obs,
        loadController.signal);
      if (player !== video) return;
      objectUrl = URL.createObjectURL(blob);
      player.src = objectUrl;
      if (kind !== 'decision') {
        mode = kind;
        play();
        refresh();
      }
    } catch {
      failed();
    }
  }

  async function pick(target) {
    if (locked || mode !== 'decision' || job.stage || pending() || !allowed(target)) return;
    const generation = {target, actor: scene.actor, t_submit_ms: itemTime(), latency_ms: null,
      generator: null, generation_id: null, stage_ms: {}, ok: null};
    draft.target = target;
    draft.generations.push(generation);
    job.stage = 'queued';
    error.hidden = true;
    refresh();
    save();
    const start = performance.now();
    let blob;
    try {
      blob = await generate(scene, generation, stage => {
        job.stage = stage;
        job.refresh?.();
      });
    } catch {
      // A failed attempt stays in pick order alongside successful attempts.
    }
    if (state !== owner || isSubmitted('q3') || entry.draft !== draft) return;
    generation.ok = Boolean(blob);
    generation.latency_ms = Math.round(performance.now() - start);
    if (blob) {
      entry.revision = 0;
      draft.shown = draft.pending = generation.generation_id;
    }
    job.stage = null;
    save();
    if (job.finish) job.finish(blob);
    else if (state.screen === 'category' && state.task === 'q3') render();
    else refreshProgress();
  }
  job.refresh = refresh;
  job.finish = blob => {
    error.hidden = Boolean(blob);
    drawRatings();
    if (blob) void showVideo('result', blob);
    else refresh();
  };
  cleanup.push(() => {
    releaseVideo();
    delete job.refresh;
    delete job.finish;
  });
  drawRatings();
  error.hidden = draft.generations.at(-1)?.ok !== false;
  void showVideo(job.stage ? 'decision' : shownGeneration() ? 'result' : 'obs');
}

/* ---------- Records ---------- */

let sending = Promise.resolve();

function flush() {
  const queueName = queueKey();
  sending = sending.then(async () => {
    const queue = read(queueName, []);
    for (const record of queue) {
      try {
        const response = await fetch('./api/log', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(record),
          signal: AbortSignal.timeout(10000)
        });
        const result = await response.json();
        if (!response.ok || result.ok !== true) break;
        const latest = read(queueName, []);
        write(queueName, latest.filter(r => r.record_id !== record.record_id));
      } catch {
        break;
      }
    }
  });
  return sending;
}

function makeRecord(id, fields) {
  return {
    pid,
    name: state.name,
    session_id: state.session_id,
    record_id: `${state.session_id}:${id}`,
    lang,
    task_order: [...state.task_order],
    item_order: [...state.item_order],
    ua: navigator.userAgent,
    viewport: [innerWidth, innerHeight],
    t_client: new Date().toISOString(),
    ...fields
  };
}

function queueRecord(id, fields) {
  const record = makeRecord(id, fields);
  const queue = read(queueKey(), []);
  if (!queue.some(r => r.record_id === record.record_id)) queue.push(record);
  write(queueKey(), queue);
  return record;
}

function submitTask(task) {
  if (!canSubmit(task)) return;
  if (task === 'survey') return submitSurvey();
  timerPause();
  const ids = problemIds(task), records = [];
  if (state.visit && !ids.includes(state.visit.scene)) leaveItem();
  let total = 0;
  ids.forEach((id, index) => {
    const entry = itemEntry(task, id), draft = entry.draft;
    const order = state.order.candidates[id];
    const extra = isQuiz(task) ? quizResponse(task, draft) : task === 'q3'
      ? {choices: q3Record(draft), targets: pickedTargets(draft), generations: draft.generations, rating_scale: RATING_SCALE}
      : {display_order: order, ranking: [...order].sort((a, b) => draft.ranks[a] - draft.ranks[b]),
        ranks: draft.ranks, rank_events: draft.rank_events, confidence: draft.confidence,
        layout: draft.layout ?? rankLayout()};
    records.push(makeRecord(`task_submit:${task}:${id}`, {
      type: 'submit', task, scene_id: id, item_index: index, item_number: index + 1, revision: 1,
      t_item_ms: entry.time_ms, t_visit_ms: state.visit?.scene === id ? state.visit.ms : entry.last_visit_ms ?? 0,
      visits: entry.visits, play_events: draft.play_events, study_order: state.order, ...extra
    }));
    total += entry.time_ms;
    entry.revision = 1;
    entry.submitted = isQuiz(task) ? extra : answersOf(draft);
    entry.draft = null;
  });
  const marker = {type: 'task_submit', task, scene_ids: ids, t_task_ms: total};
  if (task === 'success') {
    Object.assign(marker, state.task_answers.success);
    marker.ranking = [...ids].sort((a, b) => marker.ranks[a] - marker.ranks[b]);
  }
  records.push(makeRecord(`task_submit:${task}`, marker));
  const queue = read(queueKey(), []);
  const existing = new Set(queue.map(record => record.record_id));
  write(queueKey(), queue.concat(records.filter(record => !existing.has(record.record_id))));
  state.visit = null;
  state.submitted_tasks[task] = new Date().toISOString();
  if (isQuiz(task)) navigate('results', task);
  else openNextTask(task);
  syncState();
}

function openNextTask(task) {
  const index = taskIds.indexOf(task);
  const next = [...taskIds.slice(index + 1), ...taskIds.slice(0, index)].find(id => !isSubmitted(id));
  if (next) navigate('category', next);
  else if (isSubmitted('survey')) navigate('history');
  else navigate('survey', 'survey');
}

// One record with the three ratings and the four free-text answers, trimmed.
function submitSurvey() {
  const {ratings, text} = state.task_answers.survey;
  queueRecord('task_submit:survey', {
    type: 'submit', task: 'survey', ratings: clone(ratings), rating_scale: RATING_SCALE,
    text: Object.fromEntries(SURVEY_TEXTS.map(name => [name, (text[name] ?? '').trim()]))
  });
  state.submitted_tasks.survey = new Date().toISOString();
  navigate('history');
  syncState();
}

/* ---------- Login and consent ---------- */

function field(input, icon) {
  const wrap = el('label', {class: 'field'}),
    mark = el('span', {class: 'field-icon'});
  mark.innerHTML = solidIcon(icon);
  wrap.append(mark, input);
  return wrap;
}

// A plain login form on the white page: no card, underline fields, one flat button.
function loginScreen() {
  clear();
  state = null;
  token = null;
  const wrap = el('section', {class: 'plain-page'}),
    form = el('form', {class: 'login-form', novalidate: ''}),
    icon = el('span', {class: 'login-icon', 'aria-hidden': 'true'}),
    idInput = el('input', {id: 'login-id', autocomplete: 'username', maxlength: '40', required: '',
      placeholder: s.loginId, 'aria-label': s.loginId}),
    password = el('input', {
      id: 'login-password',
      type: 'password',
      inputmode: 'numeric',
      autocomplete: 'current-password',
      maxlength: '4',
      pattern: '[0-9]{4}',
      required: '',
      placeholder: s.loginPassword,
      'aria-label': s.loginPassword
    }),
    submit = button(s.loginButton, 'primary flat'),
    error = el('p', {class: 'form-error', role: 'alert'});
  icon.innerHTML = lineIcon('person');
  submit.type = 'submit';
  error.hidden = true;
  idInput.oninput = () => {
    const admin = idInput.value.trim() === ADMIN_ID;
    password.setAttribute('inputmode', admin ? 'text' : 'numeric');
    password.setAttribute('maxlength', admin ? '64' : '4');
    password.setAttribute('pattern', admin ? '.{1,64}' : '[0-9]{4}');
  };
  wrap.append(brand());
  form.append(icon, el('h1', {}, s.login), field(idInput, 'person'), field(password, 'lock'), submit, error);
  const fail = message => {
    error.textContent = message;
    error.hidden = false;
    submit.disabled = false;
  };
  form.onsubmit = async e => {
    e.preventDefault();
    if (submit.disabled) return;
    const id = idInput.value.trim();
    if (!id) {
      idInput.value = '';
      idInput.reportValidity?.();
      return;
    }
    if (id === ADMIN_ID ? !password.value : !/^[0-9]{4}$/.test(password.value)) return fail(s.errInvalid);
    submit.disabled = true;
    error.hidden = true;
    let response, data;
    try {
      response = await fetch('./api/login', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id, password: password.value}),
        signal: AbortSignal.timeout(15000)
      });
      data = await response.json();
    } catch {
      return fail(s.errNetwork);
    }
    if (response.status === 401) return fail(s.errWrong);
    if (response.status === 429) return fail(s.errLocked);
    if (response.status === 400) return fail(s.errInvalid);
    if (!response.ok) return fail(s.errNetwork);
    if (data.role === 'admin' && data.token) {
      writeSession({role: 'admin', token: data.token});
      return adminPage(data.token);
    }
    if (data.role !== 'participant' || !validPid(data.pid) || !data.token) return fail(s.errNetwork);
    pid = data.pid;
    token = data.token;
    writeSession({role: 'participant', pid, token, id});
    adopt(data.state);
    begin(id);
  };
  wrap.append(form);
  app.append(wrap);
}

// Drafts follow saved_at. A submitted task survives newer edits to other tasks.
function mergeSubmissions(target, source) {
  let changed = false;
  for (const task of taskIds) {
    if (!source?.submitted_tasks?.[task] || target.submitted_tasks?.[task]) continue;
    target.submitted_tasks ??= {};
    target.submitted_tasks[task] = source.submitted_tasks[task];
    target.items[task] = source.items[task];
    if (source.task_answers?.[task]) {
      target.task_answers ??= {};
      target.task_answers[task] = source.task_answers[task];
    }
    if (target.visit?.task === task) target.visit = null;
    changed = true;
  }
  return changed;
}

function adopt(server) {
  const remote = server?.state;
  if (!compatibleState(remote)) return;
  const time = value => Date.parse(value?.saved_at ?? '') || 0;
  const local = read(key(), null);
  if (!compatibleState(local)) return write(key(), remote);
  const remoteNewer = (time(remote) || time(server)) > time(local);
  const latest = remoteNewer ? remote : local;
  mergeSubmissions(latest, remoteNewer ? local : remote);
  write(key(), latest);
}

function consentScreen() {
  clear();
  const wrap = el('section', {class: 'plain-page'}),
    form = el('form', {class: 'start-form'}),
    consentText = el('div', {class: 'consent-text', tabindex: '0'}),
    agree = el('label', {class: 'agree'}),
    check = el('input', {type: 'checkbox', class: 'agree-check', required: ''}),
    start = button(s.consentButton, 'primary flat');
  start.type = 'submit';
  for (const [heading, body] of s.consentSections) consentText.append(el('h2', {}, heading), el('p', {}, body));
  agree.append(check, el('span', {}, s.consentAgree));
  wrap.append(brand());
  form.append(el('h1', {}, s.consentTitle), consentText, agree, start);
  form.onsubmit = e => {
    e.preventDefault();
    if (!check.checked) {
      check.reportValidity?.();
      return;
    }
    state.consent = {version: CONSENT_VERSION, agreed_at: new Date().toISOString()};
    queueRecord('consent', {type: 'consent', task: 'consent', consent_version: CONSENT_VERSION,
      agreed_at: state.consent.agreed_at});
    void flush();
    enter();
  };
  wrap.append(form);
  app.append(wrap);
}

/* ---------- Admin ---------- */

function adminLogout() {
  writeSession(null);
  adminToken = null;
  loginScreen();
}

function localTime(iso) {
  const date = new Date(iso ?? '');
  if (!iso || Number.isNaN(date.getTime())) return '-';
  const two = n => String(n).padStart(2, '0');
  return `${two(date.getMonth() + 1)}-${two(date.getDate())} ${two(date.getHours())}:${two(date.getMinutes())}`;
}

const shownValue = value => value === null || value === undefined || value === '' ? '-' : String(value);

function filenameOf(header) {
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(header || '');
  if (encoded) {
    try {
      return decodeURIComponent(encoded[1]);
    } catch {
      // Fall through to the plain filename.
    }
  }
  return /filename="?([^";]+)"?/i.exec(header || '')?.[1] || 'soccer_study.xlsx';
}

function adminPage(value) {
  clear();
  state = null;
  adminToken = value;
  const root = el('div', {class: 'shell'}),
    side = el('aside', {class: 'sidebar'}),
    head = el('div', {class: 'side-head'}),
    who = el('div', {class: 'who'});
  who.append(el('strong', {class: 'who-name'}, s.admin), button(s.logout, 'end-link', adminLogout));
  head.append(brand(), who);
  side.append(head);
  const main = el('div', {class: 'main'}),
    section = el('section', {class: 'admin'}),
    titleRow = el('div', {class: 'title-row'}),
    actions = el('div', {class: 'title-actions'}),
    refresh = button(s.refresh, 'secondary'),
    exporter = button(s.exportExcel, 'primary'),
    error = el('p', {class: 'form-error', role: 'alert'}),
    body = el('div', {class: 'admin-body'});
  error.hidden = true;
  actions.append(refresh, exporter);
  titleRow.append(el('h1', {}, s.admin), actions);
  section.append(titleRow, error, body);
  main.append(section);
  root.append(side, main);
  app.append(root);
  const view = {refresh, exporter, error, body};
  adminView = view;
  refresh.addEventListener('click', () => loadSummary(view));
  exporter.addEventListener('click', () => exportExcel(view));
  return loadSummary(view);
}

const adminHeaders = () => ({Authorization: `Bearer ${adminToken}`});

async function loadSummary(view) {
  view.refresh.disabled = true;
  let data;
  try {
    const response = await fetch('./api/admin/summary', {headers: adminHeaders()});
    if (response.status === 401) return adminLogout();
    if (!response.ok) throw new Error();
    data = await response.json();
  } catch {
    if (adminView !== view) return;
    view.error.textContent = s.errNetwork;
    view.error.hidden = false;
    view.refresh.disabled = false;
    return;
  }
  if (adminView !== view) return;
  view.error.hidden = true;
  view.refresh.disabled = false;
  summaryView(view.body, data);
}

async function exportExcel(view) {
  view.exporter.disabled = true;
  view.exporter.textContent = s.exporting;
  try {
    const response = await fetch('./api/admin/export', {headers: adminHeaders()});
    if (response.status === 401) return adminLogout();
    if (!response.ok) throw new Error();
    const blob = await response.blob();
    const url = URL.createObjectURL(blob),
      link = el('a', {href: url, download: filenameOf(response.headers.get('content-disposition'))});
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    if (adminView === view) view.error.hidden = true;
  } catch {
    if (adminView !== view) return;
    view.error.textContent = s.errNetwork;
    view.error.hidden = false;
  } finally {
    if (adminView === view) {
      view.exporter.disabled = false;
      view.exporter.textContent = s.exportExcel;
    }
  }
}

// Wide screens get tables, narrow screens the same rows as cards.
function dataTable(columns, rows) {
  const panel = el('div', {class: 'table-panel'}),
    table = el('table', {class: 'history-table admin-table'}),
    head = el('tr'),
    thead = el('thead'),
    body = el('tbody');
  for (const column of columns) head.append(el('th', {scope: 'col'}, column));
  thead.append(head);
  for (const cells of rows) {
    const row = el('tr');
    for (const cell of cells) row.append(cell);
    body.append(row);
  }
  table.append(thead, body);
  panel.append(table);
  return panel;
}

function pairs(entries) {
  const list = el('dl', {class: 'pairs'});
  for (const [label, value] of entries) list.append(el('dt', {}, label), el('dd', {}, value));
  return list;
}

function summaryView(body, data) {
  body.replaceChildren();
  const people = data.participants || [], sizes = data.sizes || {};
  const reportedTasks = navTasks.filter(task => task in sizes);
  const totals = people.map(p => p.total_s).filter(Number.isFinite);
  // complete: every scored item across all tasks submitted. Older servers only send the counts.
  const isComplete = p => p.complete ?? reportedTasks.every(task => (p.done?.[task] ?? 0) >= (sizes[task] ?? Infinity));
  const allDone = people.filter(isComplete);
  const tiles = el('div', {class: 'tiles'});
  for (const [label, value] of [
      [s.statParticipants, String(people.length)],
      [s.statAllDone, String(allDone.length)],
      [s.statAverage, totals.length ? mmss(1000 * totals.reduce((a, b) => a + b, 0) / totals.length) : '-']
    ]) {
    const tile = el('div', {class: 'tile'});
    tile.append(el('span', {class: 'tile-label'}, label), el('strong', {class: 'tile-value'}, value));
    tiles.append(tile);
  }
  body.append(tiles);

  const peopleSection = el('section', {class: 'admin-section'});
  peopleSection.append(el('h2', {}, s.participantsHeading));
  if (!people.length) peopleSection.append(el('p', {class: 'empty'}, s.noParticipants));
  else {
    const progress = p => reportedTasks.map(task => `${p.done?.[task] ?? 0}/${sizes[task] ?? '-'}`);
    const rows = people.map(p => [
      el('th', {scope: 'row', class: 'h-name'}, p.id),
      el('td', {}, localTime(p.consent)),
      ...progress(p).map(text => el('td', {class: 'h-time'}, text)),
      el('td', {class: 'h-time'}, Number.isFinite(p.total_s) ? mmss(p.total_s * 1000) : '-'),
      el('td', {}, isComplete(p) ? s.yes : s.no),
      el('td', {class: 'h-time'}, localTime(p.last))
    ]);
    peopleSection.append(dataTable([s.colParticipant, s.colConsent, ...reportedTasks.map(task => s.shortTask[task]),
      s.colTotal, s.colComplete, s.colLast], rows));
    const cards = el('div', {class: 'history-cards'});
    for (const p of people) {
      const card = el('div', {class: 'history-card'});
      card.append(el('strong', {class: 'card-title'}, p.id), pairs([
        ...reportedTasks.map((task, i) => [s.shortTask[task], progress(p)[i]]),
        [s.colTotal, Number.isFinite(p.total_s) ? mmss(p.total_s * 1000) : '-'],
        [s.colComplete, isComplete(p) ? s.yes : s.no],
        [s.colConsent, localTime(p.consent)],
        [s.colLast, localTime(p.last)]
      ]));
      cards.append(card);
    }
    peopleSection.append(cards);
  }
  body.append(peopleSection);

  const statsSection = el('section', {class: 'admin-section'});
  statsSection.append(el('h2', {}, s.statsHeading));
  const rows = [], cards = el('div', {class: 'history-cards'});
  for (const task of navTasks) {
    const scenes = data.stats?.[task] || [];
    const taskRows = scenes.reduce((n, scene) => n + Math.max(1, Object.keys(scene.metrics || {}).length), 0);
    const group = el('section', {class: 'history-group'});
    group.append(el('h3', {}, s.shortTask[task]));
    scenes.forEach((scene, i) => {
      const metrics = Object.entries(scene.metrics || {});
      if (!metrics.length) metrics.push(['-', null]);
      metrics.forEach(([name, value], j) => {
        const cells = [];
        if (i === 0 && j === 0) cells.push(el('th', {scope: 'rowgroup', rowspan: String(taskRows), class: 'h-task'}, s.shortTask[task]));
        if (j === 0) {
          cells.push(el('td', {rowspan: String(metrics.length), class: 'h-scene'}, scene.scene_id),
            el('td', {rowspan: String(metrics.length), class: 'h-time'}, String(scene.n ?? 0)));
        }
        cells.push(el('td', {}, name), el('td', {class: 'h-time'}, shownValue(value)));
        rows.push(cells);
      });
      const card = el('div', {class: 'history-card'}),
        top = el('div', {class: 'hc-top'});
      top.append(el('strong', {}, scene.scene_id), el('span', {}, `${s.colResponses} ${scene.n ?? 0}`));
      card.append(top, pairs(metrics.map(([name, value]) => [name, shownValue(value)])));
      group.append(card);
    });
    if (scenes.length) cards.append(group);
  }
  statsSection.append(dataTable([s.colTask, s.colScene, s.colResponses, s.colMetric, s.colValue], rows), cards);
  body.append(statsSection);
  for (const [name, [columns, ...records]] of Object.entries(data.quiz_sheets ?? {})) {
    const section = el('section', {class: 'admin-section quiz-sheet'});
    const rows = records.map(row => row.map(value => el('td', {}, shownValue(value))));
    section.append(el('h2', {}, name), dataTable(columns, rows));
    body.append(section);
  }
}

function boot() {
  // ?pid= is a test-only bypass: no login, no consent, no server state.
  if (validPid(pid)) return begin(null);
  const session = readSession();
  if (session?.role === 'admin' && session.token) return adminPage(session.token);
  if (session?.role === 'participant' && validPid(session.pid) && session.token) {
    pid = session.pid;
    // Without a local copy, log in again so the server copy is used instead of a blank state
    // that would overwrite it on the next sync.
    if (read(key(), null)) {
      token = session.token;
      return begin(session.id ?? null);
    }
    pid = '';
  }
  loginScreen();
}
// The item timer runs only while its page is on screen and visible.
document.addEventListener('visibilitychange', () => {
  if (!state) return;
  if (document.visibilityState === 'hidden') {
    timerPause();
    save();
    beaconState();
  } else {
    timerResume();
    showTimer();
  }
});
addEventListener('pagehide', () => {
  if (!state) return;
  timerPause();
  save();
  beaconState();
});
addEventListener('pageshow', event => {
  if (!state || !event.persisted) return;
  timerResume();
  showTimer();
});
addEventListener('storage', event => {
  if (!state || event.key !== key() || !event.newValue) return;
  const other = read(key(), null);
  if (!compatibleState(other)) return;
  if (mergeSubmissions(other, state)) write(key(), other);
  if (!mergeSubmissions(state, other)) return;
  if (!state.visit) timerSince = null;
  if (isQuiz(state.task) && isSubmitted(state.task)) return navigate('results', state.task);
  if (state.screen && (!token || state.consent)) render();
});
addEventListener('online', () => {
  if (state) void flush();
});
try {
  const response = await fetch('./data/study.json');
  if (!response.ok) throw new Error();
  study = await response.json();
  boot();
} catch {
  clear();
  const wrap = el('section', {
    class: 'center plain'
  });
  wrap.append(el('p', {}, s.loadError), button(s.retry, 'primary', () => location.reload()));
  app.append(wrap);
}
