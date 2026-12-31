"""Streamlit demo: Top-K venue recommendations from locked datasets and trained checkpoints.

Start with:  run.cmd demo      (needs `pip install -r requirements/demo.txt` in .venv-models)
No crawling, no test labels, no stored interactions. Scores are ranking scores, not probabilities.
"""
from html import escape
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from foodyrec.paths import ROOT  # noqa: E402
from foodyrec.registry import load_registry  # noqa: E402
from foodyrec.scope import Scope  # noqa: E402
from foodyrec.serving.recommender import Recommender  # noqa: E402
from foodyrec.serving.sample_profiles import sample_profiles  # noqa: E402
from foodyrec.serving.venue_details import thumbnail, venue_details  # noqa: E402

st.set_page_config(page_title='Gợi ý quán ăn & cà phê — Foody', layout='wide')
st.html(Path(__file__).with_name('foody.css'))
st.html('<header class="foody-intro"><h1>Gợi ý quán ăn &amp; cà phê</h1>'
        '<p>Quận 1, 3 và 10 · dữ liệu Foody</p></header>')

DEMO_DISTRICTS = (1, 5, 12, 17)  # the locked dataset behind the demo (Foody IDs)
HIDDEN_DISTRICTS = {17}  # Phú Nhuận is a 12-venue sample (9 after filtering): in training, not shown
CATEGORIES = {'food': 'Quán ăn', 'cafe': 'Cà phê', 'both': 'Quán ăn & cà phê'}
CATEGORY_FILTER = {'food': 'Quán ăn', 'cafe': 'Cà phê'}
BUDGETS = {None: 'Mọi mức giá', 30_000: 'Có món từ 30.000 ₫ trở xuống', 50_000: 'Có món từ 50.000 ₫ trở xuống',
           100_000: 'Có món từ 100.000 ₫ trở xuống'}
SORTS = {'rank': 'Thứ hạng gợi ý', 'rating': 'Điểm đánh giá cao trước', 'price': 'Giá thấp trước'}
MODEL_NAMES = {'tmlp': 'TMLP', 'bm3': 'BM3', 'bpr': 'BPR-MF', 'graph': 'Graph 3 bước',
               'embedding': 'Cosine nội dung', 'popularity': 'Độ phổ biến'}
OTHER_PROFILE = 'Hồ sơ khác…'
HISTORY_ROW = 6
KNOWN_USER = 'Hồ sơ có sẵn'
NEW_USER = 'Khách mới'


def price_label(low, high):
    def amount(value):
        return f'{value:,.0f}'.replace(',', '.') + ' ₫'

    if low is None and high is None:
        return 'Chưa có giá'
    if high is None:
        return f'Từ {amount(low)}'
    if low is None:
        return f'Đến {amount(high)}'
    return amount(low) if low == high else f'{amount(low)} – {amount(high)}'


def foody_link(url):
    try:
        parts = urlsplit(url or '')
        host = parts.hostname or ''
    except ValueError:
        return ''
    if parts.scheme in ('https', 'http') and (host == 'foody.vn' or host.endswith('.foody.vn')):
        return escape(url, quote=True)
    return ''


def number(value, digits=1):
    return f'{value:.{digits}f}'.replace('.', ',')


def shorten(text, limit=170):
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(' ', 1)[0].rstrip(' ,.;:') + '…'


@st.cache_data(show_spinner=False, max_entries=2000)
def photo(path, width, height):
    return thumbnail(path, width, height)


@st.cache_data(show_spinner=False, max_entries=200)
def details_for(databases, venue_ids):
    return venue_details([Path(p) for p in databases], venue_ids)


def photo_html(paths, name):
    shots = [uri for uri in (photo(p, 480, 360) for p in paths[:1]) if uri]
    small = [uri for uri in (photo(p, 160, 120) for p in paths[1:4]) if uri]
    if not shots:
        return '<div class="foody-photos"><div class="foody-nophoto">Chưa có ảnh</div></div>'
    strip = ''.join(f'<img src="{uri}" alt="">' for uri in small)
    return (f'<div class="foody-photos"><img src="{shots[0]}" alt="Ảnh người đánh giá chụp tại {name}">'
            + (f'<div class="foody-strip">{strip}</div>' if strip else '') + '</div>')


def rating_html(info):
    if not info['count']:
        return '<p class="foody-rating">Chưa có đánh giá</p>'
    liked = round(100 * info['liked'] / info['count'])
    disliked = min(round(100 * info['disliked'] / info['count']), 100 - liked)
    return (f'<p class="foody-rating"><strong>{number(info["average"])}</strong>/10 '
            f'<span>từ {info["count"]} đánh giá</span></p>'
            '<div class="foody-bar" aria-hidden="true">'
            f'<i class="good" style="width:{liked}%"></i><i class="bad" style="width:{disliked}%"></i></div>'
            f'<p class="foody-meta">{liked}% chấm từ 7 điểm · {disliked}% chấm dưới 5 điểm</p>')


def quote_html(review, kind, title, full=False):
    when = f' · {review["date"][5:7]}/{review["date"][:4]}' if len(review['date']) >= 7 else ''
    text = escape(review['text']).replace('\n', '<br>') if full else escape(shorten(review['text']))
    return (f'<figure class="foody-quote {kind}"><figcaption>{title} · '
            f'<strong>{number(review["rating"])}</strong>{when}</figcaption><blockquote>{text}</blockquote></figure>')


def quotes_html(info):
    pairs = [(info['highest'], 'good', 'Chấm cao nhất'), (info['lowest'], 'bad', 'Chấm thấp nhất')]
    pairs = [p for p in pairs if p[0]]
    if not pairs:
        return ''
    html = '<div class="foody-quotes">' + ''.join(quote_html(*p) for p in pairs) + '</div>'
    if any(shorten(p[0]['text']) != ' '.join(p[0]['text'].split()) for p in pairs):
        html += ('<details class="foody-more"><summary>Đọc đầy đủ bình luận</summary>'
                 + ''.join(quote_html(*p, full=True) for p in pairs) + '</details>')
    return html


def render_venues(items, district_names, details, shared):
    rows = []
    for venue in items:
        name = escape(venue['name'] or 'Quán chưa có tên')
        address = escape(venue['address'] or 'Chưa có địa chỉ')
        category = escape(CATEGORIES.get(venue['category'], venue['category'] or 'Chưa phân loại'))
        districts = ', '.join(district_names[d] for d in venue['districts'] if d in district_names)
        location = f'{category} · {escape(districts)}' if districts else category
        price = price_label(venue['price_min_vnd'], venue['price_max_vnd'])
        url = foody_link(venue['source_url'])
        title = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{name}</a>' if url else name
        info = details[str(venue['venue_id'])]
        near = shared.get(venue['item_id'])
        reason = (f'<p class="foody-why">{near[1]} người đánh giá <strong>{escape(near[0])}</strong> '
                  'cũng đánh giá quán này</p>') if near else ''
        rows.append(
            '<li class="foody-venue">'
            + photo_html(info['photos'], name)
            + f'<div class="foody-place"><p class="foody-meta">'
            f'<span class="foody-rank">#{venue["rank"]}</span> {location}</p><h3>{title}</h3>'
            f'<p class="foody-address">{address}</p><p class="foody-price">{price}</p>{reason}</div>'
            f'<div class="foody-values">{rating_html(info)}</div>'
            f'<div class="foody-reviews">{quotes_html(info)}</div></li>'
        )
    st.html('<ol class="foody-results" role="list" aria-label="Quán được gợi ý">'
            + ''.join(rows) + '</ol>')


def render_history(rows, details):
    cells = []
    for row in rows:
        name = escape(row['name'] or 'Quán chưa có tên')
        paths = details[str(row['venue_id'])]['photos']
        uri = photo(paths[0], 240, 160) if paths else None
        cells.append('<li>' + (f'<img src="{uri}" alt="">' if uri else '<div class="foody-nophoto"></div>')
                     + f'<span>{name}</span></li>')
    st.html('<ul class="foody-history" role="list">' + ''.join(cells) + '</ul>')


@st.cache_resource(show_spinner='Đang nạp dataset…')
def load(scope, protocol, dataset):
    return Recommender(scope, protocol, dataset)


def demo_scope():
    """The demo shows one dataset. Workspaces without it (tests) use their widest prepared scope."""
    scopes = [Scope(DEMO_DISTRICTS, 'multi')]
    folders = (ROOT / 'reports' / 'scopes').glob('multi-*')
    found = [tuple(map(int, f.name.split('-')[1:])) for f in folders if f.name[6:].replace('-', '').isdecimal()]
    scopes += [Scope(ids, 'multi') for ids in sorted(found, key=lambda ids: (-len(ids), ids)) if len(ids) > 1]
    scopes += [Scope((d.district_id,), 'single') for d in registry.all()]
    return next((s for s in scopes if s.pointer('static').is_file()), None)


registry = load_registry()
scope = demo_scope()
if scope is None:
    st.error('Chưa có dataset đã chuẩn bị. Chạy `run.cmd prepare --district-ids 1,5,12,17` trước.')
    st.stop()
try:
    rec = load(scope, 'static', scope.dataset_folder('static'))
except (FileNotFoundError, KeyError, ValueError) as exc:
    st.error('Không mở được bộ dữ liệu của demo.')
    with st.expander('Chi tiết lỗi'):
        st.code(str(exc), language=None)
    st.stop()
shown = [i for i, ids in enumerate(rec.item_districts) if not ids or set(ids) - HIDDEN_DISTRICTS]
shown_venues = {str(rec.items[i]['venue_id']) for i in shown}

with st.sidebar:
    st.header('Bộ lọc gợi ý')
    options = rec.models()
    labels = {o['key']: o['label'] for o in options}
    for option in options:
        if 'artifact_dir' in option:
            artifact_name = Path(option['artifact_dir']).name
            run_suffix = artifact_name.split(rec.folder.name + '_', 1)[-1]
            labels[option['key']] += f' · {run_suffix}'
    names = {}  # one entry per method; the exact run is named at the bottom of the page
    for kind, name in MODEL_NAMES.items():
        keys = [o['key'] for o in options if o['model'] == kind and (kind != 'tmlp' or '[full]' in o['label'])]
        if keys:
            names[keys[0]] = name
    mode = st.radio('Hồ sơ gợi ý', [KNOWN_USER, NEW_USER])
    model = st.selectbox('Mô hình', list(names), format_func=names.__getitem__, disabled=mode == NEW_USER)
    if mode == NEW_USER:
        st.caption('Khách mới nhận gợi ý theo quán đã chọn hoặc theo độ phổ biến.')
    k = st.slider('Số quán muốn xem', 5, 30, 10)
    district_names = {d: registry.get(d).name for d in rec.districts() if d not in HIDDEN_DISTRICTS}
    picked = st.multiselect('Lọc quán theo quận', list(district_names),
                            format_func=district_names.__getitem__, placeholder='Tất cả các quận')
    kinds = st.multiselect('Loại quán', list(CATEGORY_FILTER), format_func=CATEGORY_FILTER.__getitem__,
                           placeholder='Quán ăn và cà phê')
    budget = st.selectbox('Giá', list(BUDGETS), format_func=BUDGETS.__getitem__)

databases = tuple(str(registry.get(d).path('database')) for d in rec.districts())


def keep(venue):
    if str(venue['venue_id']) not in shown_venues:
        return False
    if kinds and venue.get('category') not in (*kinds, 'both'):
        return False
    low = venue.get('price_min_vnd')
    return budget is None or (low is not None and low <= budget)


liked = None
user = None
if mode == KNOWN_USER and rec.n_users:
    samples = {s['label']: s for s in sample_profiles([v.get('name') for v in rec.items], rec.train_history)}
    choice = OTHER_PROFILE
    if samples:
        choice = st.selectbox('Gợi ý cho ai?', [*samples, OTHER_PROFILE],
                              format_func=lambda s: s if s == OTHER_PROFILE
                              else f"{s} · đã đánh giá {len(rec.history[samples[s]['user']] & set(shown))} quán")
    if choice == OTHER_PROFILE:
        user = st.number_input('Số hồ sơ', 0, rec.n_users - 1, 0,
                               help=f'Chọn một số từ 0 đến {rec.n_users - 1} trong bộ dữ liệu.')
    else:
        user = samples[choice]['user']
    visible = set(shown)
    first = samples[choice]['matches'] if choice in samples else []
    past = [i for i in dict.fromkeys([*first, *sorted(rec.history.get(int(user), ()))]) if i in visible]
    if past:
        rows = [{'name': rec.items[i].get('name'), 'venue_id': rec.items[i]['venue_id']} for i in past]
        st.markdown('**Những quán người này đã đánh giá**')
        render_history(rows[:HISTORY_ROW], details_for(databases, tuple(str(r['venue_id']) for r in rows[:HISTORY_ROW])))
        if len(rows) > HISTORY_ROW:
            with st.expander(f'Xem thêm {len(rows) - HISTORY_ROW} quán'):
                more = rows[HISTORY_ROW:HISTORY_ROW + 30]
                render_history(more, details_for(databases, tuple(str(r['venue_id']) for r in more)))
    else:
        st.caption('Hồ sơ này chưa có lịch sử.')
elif mode == KNOWN_USER:
    st.info('Bộ dữ liệu này chưa có hồ sơ. Bạn có thể chọn chế độ Khách mới trong bộ lọc.')
else:
    venue_names = [f"{item.get('name') or 'Quán chưa có tên'} — {item.get('address') or 'Chưa có địa chỉ'}"
             for item in rec.items]
    liked = st.multiselect('Quán bạn thích (tuỳ chọn)', shown,
                           format_func=venue_names.__getitem__, placeholder='Tìm theo tên quán hoặc địa chỉ')

st.header('Quán được gợi ý')
fallback = None
try:
    with st.spinner('Đang xếp hạng quán…'):
        try:
            result = rec.recommend(user, model, k, picked or None, liked or None, keep)
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            fallback = exc
            result = rec.recommend(user, 'popularity', k, picked or None, keep=keep)
except (FileNotFoundError, ModuleNotFoundError, KeyError, ValueError) as exc:
    st.error('Chưa tạo được gợi ý. Hãy thử chọn mô hình Popularity.')
    with st.expander('Chi tiết lỗi'):
        st.code(str(exc), language=None)
    st.stop()

if fallback is not None:
    reason = ('Thiếu tệp dữ liệu hoặc checkpoint' if isinstance(fallback, FileNotFoundError)
              else f'Thiếu thư viện {fallback.name}')
    st.warning(f'{reason}. Kết quả bên dưới dùng độ phổ biến. '
               'Bạn có thể đổi mô hình trong bộ lọc.')

technical = labels.get(result['model'], result['model'])
if result['mode'] == 'personalized':
    ranked_by = names.get(result['model'], technical)
else:
    ranked_by = {'cold_start_popularity': 'Độ phổ biến',
                 'cold_start_graph': 'Người cùng đánh giá quán bạn thích'}[result['mode']]
items = result['items']
if items:
    details = details_for(databases, tuple(str(v['venue_id']) for v in items))
    basis = liked if mode == NEW_USER else rec.history.get(int(user), ()) if user is not None else ()
    shared = {i: (rec.items[j].get('name') or 'quán trong lịch sử', count)
              for i, (j, count) in rec.shared_reviewers([v['item_id'] for v in items],
                                                              set(basis or ()) & set(shown)).items()}
    summary, order = st.columns([3, 2], vertical_alignment='bottom')
    summary.markdown(f"**{len(items)} quán** trong {result['candidates_after_filter']} quán đủ điều kiện  \n"
                     f"Xếp hạng theo {ranked_by}")
    sort = order.selectbox('Sắp xếp danh sách này', list(SORTS), format_func=SORTS.__getitem__)
    if sort == 'rating':
        items = sorted(items, key=lambda v: -(details[str(v['venue_id'])]['average'] or 0))
    elif sort == 'price':
        items = sorted(items, key=lambda v: (v['price_min_vnd'] is None, v['price_min_vnd'] or 0))
    st.caption('Thứ hạng đoán quán người này dễ ghé tiếp theo, không xếp theo điểm đánh giá.')
    render_venues(items, district_names, details, shared)
else:
    st.info('Không có quán phù hợp với lựa chọn hiện tại. '
            'Hãy thử bỏ bớt bộ lọc quận, loại quán, giá hoặc chọn hồ sơ khác.')

with st.expander('Cách xếp hạng và nguồn thông tin'):
    st.markdown(f'**Mô hình:** {technical if result["mode"] == "personalized" else ranked_by}')
    st.markdown(f"**Điểm xếp hạng:** {result['score_meaning']}")
    if items:
        st.dataframe([{'Hạng': v['rank'], 'Quán': v['name'], 'Điểm xếp hạng': round(v['score'], 4)}
                      for v in sorted(items, key=lambda v: v['rank'])], hide_index=True)
    if result['mode'] == 'personalized':
        st.write(f"Kết quả đã loại {result['excluded_history_items']} quán trong lịch sử hồ sơ.")
    elif result['mode'] == 'cold_start_graph':
        st.write('Kết quả đã loại các quán bạn chọn làm mẫu.')
    elif user is not None:
        st.write('Hồ sơ chưa có tương tác trong tập huấn luyện nên dùng độ phổ biến.')
    st.write(f'Bộ dữ liệu: {len(shown)} quán và {rec.n_users} hồ sơ tại {", ".join(district_names.values())}.')
    st.write('Ảnh, bình luận và điểm trung bình lấy từ toàn bộ đánh giá Foody đã thu thập, chỉ để xem, '
             'không làm thay đổi thứ hạng. Bình luận 0 điểm được coi là chưa chấm và không tính. '
             'Dòng "cũng đánh giá quán này" đếm người dùng chung trong tập huấn luyện, '
             'không phải lời giải thích của mô hình.')
