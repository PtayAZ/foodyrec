'use strict';
const $ = id => document.getElementById(id);
const KINDS = { food: 'Quán ăn', cafe: 'Cà phê', both: 'Quán ăn & cà phê' };
const BUDGETS = [[0, 'Mọi mức giá'], [30000, 'Từ 30.000 ₫ trở xuống'], [50000, 'Từ 50.000 ₫ trở xuống'], [100000, 'Từ 100.000 ₫ trở xuống']];
const SORTS = { rank: 'Thứ hạng gợi ý', rating: 'Điểm cao trước', price: 'Giá thấp trước' };
const GUEST = -1, HISTORY_ROW = 6;
const state = { who: 0, liked: [], districts: new Set(), kinds: new Set(), show: 10, allHistory: false };
let D, G;

const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k !== null && k !== undefined)); return e; };
const num = (v, d = 1) => v.toFixed(d).replace('.', ',');
const vnd = v => v.toLocaleString('vi-VN') + ' ₫';
const fold = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd');
const img = (k, n, alt) => { const i = el('img'); i.src = `img/${k}-${n}.webp`; i.alt = alt; i.loading = 'lazy'; return i; };
const button = (text, pressed, act) => { const b = el('button', '', text); b.type = 'button'; if (pressed !== null) b.setAttribute('aria-pressed', pressed); b.onclick = act; return b; };

function readGraph(buf, n, pairs) {
  const count = new Uint32Array(buf, 0, n), w = new Float32Array(buf, 4 * n, pairs);
  const col = new Uint16Array(buf, 4 * (n + pairs), pairs), people = new Uint16Array(buf, 4 * (n + pairs) + 2 * pairs, pairs);
  const near = Array.from({ length: n }, () => []);
  for (let i = 0, p = 0; i < n; i++) for (let e = p + count[i]; p < e; p++) {
    near[i].push([col[p], w[p], people[p]]);
    if (col[p] !== i) near[col[p]].push([i, w[p], people[p]]);
  }
  return near;
}

// Giống Recommender.guest_scores: từ quán đã chọn tới người cùng đánh giá, rồi tới các quán khác của họ.
function guestRanking(liked) {
  const n = D.venues.length, score = new Float64Array(n), out = [];
  for (const i of liked) for (const [j, w] of G[i]) score[j] += w / Math.sqrt(D.degree[i] * D.degree[j]);
  for (let i = 0; i < n; i++) if (!liked.includes(i)) out.push(i);
  if (!liked.length) for (let i = 0; i < n; i++) score[i] = D.degree[i];
  return out.sort((a, b) => Math.abs(score[b] - score[a]) > 1e-7 * Math.abs(score[a]) ? score[b] - score[a] : a - b);
}

function reason(item, known) {  // quán đã biết có nhiều người đánh giá chung nhất, từ 2 người
  let best = null;
  for (const [j, , c] of G[item]) if (c >= 2 && j !== item && known.has(j) && (!best || c > best[1] || (c === best[1] && j < best[0]))) best = [j, c];
  return best;
}

function price([low, high]) {
  if (low == null && high == null) return 'Chưa có giá';
  if (high == null) return 'Từ ' + vnd(low);
  if (low == null) return 'Đến ' + vnd(high);
  return low === high ? vnd(low) : `${vnd(low)} – ${vnd(high)}`;
}

function photos(k) {
  const v = D.venues[k];
  if (!v.i) return el('div', 'photos', el('div', 'nophoto', 'Chưa có ảnh'));
  const strip = el('div', 'strip');
  for (let n = 1; n < v.i; n++) strip.append(img(k, n, ''));
  return el('div', 'photos', img(k, 0, 'Ảnh người đánh giá chụp tại ' + v.n), v.i > 1 ? strip : null);
}

function rating([count, average, liked, disliked]) {
  if (!count) return el('div', 'values', 'Chưa có đánh giá');
  const good = Math.round(100 * liked / count), bad = Math.min(Math.round(100 * disliked / count), 100 - good);
  const bar = el('div', 'bar', el('i'), el('i'));
  bar.setAttribute('aria-hidden', 'true'); bar.children[0].style.width = good + '%'; bar.children[1].style.width = bad + '%';
  return el('div', 'values', el('p', 'score', el('strong', '', num(average)), '/10 ', el('span', '', `từ ${count} đánh giá`)), bar,
    el('p', 'meta', `${good}% chấm từ 7 điểm · ${bad}% chấm dưới 5 điểm`));
}

const quote = (q, cls, title) => q && el('figure', cls, el('figcaption', '', `${title} · ${num(q[0])}${q[1] ? ' · ' + q[1] : ''}`), el('blockquote', '', q[2]));

function card(k, rank, known) {
  const v = D.venues[k], near = reason(k, known), h = el('h3');
  if (/^https?:\/\/([\w-]+\.)*foody\.vn\//.test(v.u)) { const a = el('a', '', v.n); a.href = v.u; a.target = '_blank'; a.rel = 'noopener noreferrer'; h.append(a); } else h.append(v.n);
  const where = [KINDS[v.c] || 'Chưa phân loại', v.d.map(d => D.districts[d]).join(', ')].filter(Boolean).join(' · ');
  return el('li', 'venue', photos(k), el('div', 'place', el('p', 'meta', el('b', '', `#${rank} `), where), h, el('p', 'address', v.a), el('p', 'price', price(v.p)),
    near && el('p', 'why', `${near[1]} người đánh giá `, el('b', '', D.venues[near[0]].n), ' cũng đánh giá quán này')),
  rating(v.r), el('div', 'quotes', quote(v.h, 'good', 'Chấm cao nhất'), quote(v.l, 'bad', 'Chấm thấp nhất')));
}

function renderWho() {
  $('profiles').replaceChildren(...D.profiles.map((p, i) => button(p.label, state.who === i, () => { state.who = i; reset(); })),
    button('Khách mới', state.who === GUEST, () => { state.who = GUEST; reset(); }));
  const guest = state.who === GUEST, list = guest ? state.liked : D.profiles[state.who].history;
  $('guest').hidden = !guest; $('model-box').hidden = guest;
  $('history-title').textContent = guest ? (list.length ? 'Quán bạn đã chọn' : '') : `Những quán người này đã đánh giá (${list.length})`;
  const rows = guest || state.allHistory ? list : list.slice(0, HISTORY_ROW);
  $('history').replaceChildren(...rows.map(k => {
    const li = el('li', '', D.venues[k].i ? img(k, 0, '') : el('div', 'nophoto', 'Chưa có ảnh'), el('span', '', D.venues[k].n));
    if (guest) { const b = button('Bỏ chọn', null, () => { state.liked = state.liked.filter(x => x !== k); reset(); }); b.className = 'link'; b.setAttribute('aria-label', 'Bỏ chọn ' + D.venues[k].n); li.append(el('br'), b); }
    return li;
  }));
  $('more-history').hidden = guest || state.allHistory || list.length <= HISTORY_ROW;
  $('more-history').textContent = `Xem thêm ${list.length - HISTORY_ROW} quán`;
}

function renderFound() {
  const q = fold($('find').value.trim()), hits = [];
  if (q.length >= 2) for (let k = 0; k < D.venues.length && hits.length < 8; k++) if (!state.liked.includes(k) && D.venues[k].key.includes(q)) hits.push(k);
  $('found').replaceChildren(...hits.map(k => el('li', '', button(`${D.venues[k].n} — ${D.venues[k].a}`, null, () => { state.liked.push(k); $('find').value = ''; reset(); $('find').focus(); }))),
    ...(q.length >= 2 && !hits.length ? [el('li', 'hint', 'Không tìm thấy quán nào.')] : []));
}

function renderVenues() {
  const guest = state.who === GUEST, p = D.profiles[state.who], model = $('model').value, budget = +$('budget').value;
  const known = new Set(guest ? state.liked : p.history);
  const pass = v => (!state.districts.size || v.d.some(d => state.districts.has(d))) && (!state.kinds.size || v.c === 'both' || state.kinds.has(v.c))
    && (!budget || (v.p[0] != null && v.p[0] <= budget));
  const all = (guest ? guestRanking(state.liked) : p.ranks[model]).filter(k => pass(D.venues[k]));
  let rows = all.slice(0, state.show).map((k, i) => [k, i + 1]);
  const sort = $('sort').value, V = k => D.venues[k];
  if (sort === 'rating') rows.sort((a, b) => (V(b[0]).r[1] || 0) - (V(a[0]).r[1] || 0));
  if (sort === 'price') rows.sort((a, b) => (V(a[0]).p[0] ?? Infinity) - (V(b[0]).p[0] ?? Infinity) || 0);
  const by = !guest ? D.models[model] : state.liked.length ? 'Người cùng đánh giá quán bạn thích' : D.models.popularity;
  $('hint').textContent = `Thứ hạng đoán quán ${guest ? 'bạn' : 'người này'} dễ ghé tiếp theo, không xếp theo điểm đánh giá.`;
  $('summary').textContent = `${rows.length} quán trong ${all.length} quán đủ điều kiện · Xếp hạng theo ${by}`;
  $('venues').replaceChildren(...rows.length ? rows.map(([k, r]) => card(k, r, known)) : [el('li', 'empty', 'Không có quán phù hợp. Hãy bỏ bớt bộ lọc.')]);
  $('more').hidden = state.show >= Math.min(all.length, 30);
}

function reset() { state.show = 10; state.allHistory = false; renderWho(); renderFound(); renderVenues(); }

function toggles(box, entries, set) {
  $(box).replaceChildren(...entries.map(([key, name]) => button(name, set.has(key), () => { set.has(key) ? set.delete(key) : set.add(key); toggles(box, entries, set); state.show = 10; renderVenues(); })));
}

async function start() {
  const get = async f => { const r = await fetch(f); if (!r.ok) throw new Error(f + ' ' + r.status); return r; };
  const [data, graph] = await Promise.all([get('data.json').then(r => r.json()), get('graph.bin').then(r => r.arrayBuffer())]);
  D = data; G = readGraph(graph, D.venues.length, D.pairs);
  for (const v of D.venues) v.key = fold(v.n + ' ' + v.a);
  $('budget').replaceChildren(...BUDGETS.map(([v, t]) => new Option(t, v)));
  $('sort').replaceChildren(...Object.entries(SORTS).map(([v, t]) => new Option(t, v)));
  $('model').replaceChildren(...Object.entries(D.models).map(([v, t]) => new Option(t, v)));
  for (const id of ['budget', 'sort', 'model']) $(id).onchange = () => { state.show = 10; renderVenues(); };
  toggles('districts', Object.entries(D.districts).map(([k, v]) => [+k, v]), state.districts);
  toggles('kinds', [['food', KINDS.food], ['cafe', KINDS.cafe]], state.kinds);
  $('filters').onsubmit = e => e.preventDefault();
  $('find').oninput = renderFound;
  $('more').onclick = () => { state.show += 10; renderVenues(); };
  $('more-history').onclick = () => { state.allHistory = true; renderWho(); };
  reset();
}
start().catch(() => { $('summary').textContent = 'Không tải được dữ liệu. Hãy tải lại trang.'; });
