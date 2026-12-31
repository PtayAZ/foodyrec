"""Recommendation service used by the CLI and the Streamlit demo.

Reads a prepared dataset (never test labels), lists users by index (no hashes shown),
and ranks the warm catalog with Popularity, the graph baseline, or any trained run
rebuilt from its checkpoint. Observed train+validation history is excluded.

Cold start: a user index outside the dataset, or a user with no train history, gets
Popularity (optionally district-filtered). If the visitor picks venues they like, the graph
baseline runs from those venues instead (venue -> its train users -> their other venues); on
validation it beats content similarity. Picked venues
are used only for that request and never stored as interactions.

Scores are ranking scores. They are not calibrated probabilities and must not be
shown as such (BPR/BM3/TMLP: unbounded dot products; graph: propagated mass;
popularity: number of train users; content: cosine similarity).
"""
from collections import defaultdict
import json
import math
from pathlib import Path

from foodyrec.artifacts import relative
from foodyrec.data.locked import item_district_ids, load_locked, read_jsonl
from foodyrec.experiments.runs import scan_runs

SCORE_MEANING = {
    'popularity': 'số người dùng train đã đánh giá tích cực quán (không phải xác suất)',
    'graph': 'khối lượng lan truyền 3 bước trên đồ thị train (không phải xác suất)',
    'embedding': 'cosine giữa hồ sơ người dùng và quán, trong [-1, 1] (không phải xác suất)',
    'guest_graph': 'khối lượng lan truyền từ các quán bạn chọn trên đồ thị train (không phải xác suất)',
    'bpr': 'điểm xếp hạng tích vô hướng, không giới hạn, chưa hiệu chuẩn (không phải xác suất)',
    'bm3': 'điểm xếp hạng tích vô hướng sau predictor, chưa hiệu chuẩn (không phải xác suất)',
    'tmlp': 'điểm xếp hạng tích vô hướng, chưa hiệu chuẩn (không phải xác suất)',
}


class Recommender:
    def __init__(self, scope, protocol='static', dataset=None):
        required = ['id_maps.json', 'train.jsonl', 'seen_history.jsonl', 'catalog.jsonl', 'eval_users.json']
        self.folder, self.manifest, self.manifest_hash, self.tables = load_locked(scope, protocol, required, dataset)
        self.scope = scope
        maps = self.tables['id_maps.json']
        self.n_users, self.n_items = len(maps['users']), len(maps['items'])
        catalog = {str(v['venue_id']): v for v in self.tables['catalog.jsonl']}
        self.items = [catalog.get(str(v), {'venue_id': v, 'name': f'venue {v}'}) for v in maps['items']]
        self.item_districts = item_district_ids(self.folder, self.manifest)
        self.history = defaultdict(set)
        for r in self.tables['seen_history.jsonl']:
            self.history[r['user_id']].add(r['item_id'])
        self.train_degree = defaultdict(int)
        self.train_history = defaultdict(list)
        self.train_users = defaultdict(set)
        for r in self.tables['train.jsonl']:
            self.train_degree[r['user_id']] += 1
            self.train_history[r['user_id']].append(r['item_id'])
            self.train_users[r['item_id']].add(r['user_id'])
        self._scores = {}

    # ------------------------------------------------------------------ catalogue
    def districts(self):
        return sorted({d for ds in self.item_districts for d in ds})

    def users(self):
        return [{'user_index': u, 'train_items': self.train_degree[u], 'observed_items': len(self.history[u])}
                for u in range(self.n_users)]

    def models(self):
        options = [{'key': 'popularity', 'label': 'Popularity (baseline)', 'model': 'popularity'},
                   {'key': 'graph', 'label': 'Graph 3 bước (baseline)', 'model': 'graph'}]
        for row in scan_runs(self.manifest_hash):
            artifact = Path(row['artifact_dir'])
            needed = artifact / ('user_profile.npy' if row['model'] == 'embedding' else 'model.pt')
            if not needed.is_file():
                continue
            label = f"{row['model'].upper()}[{row['variant']}] seed={row['seed']} ảnh={row['images_per_item']} " \
                    f"epochs={row['epochs']}{' fixed' if row['early_stopping'] is False else ''} " \
                    f"val nDCG@10={row['metrics']['ndcg@10']:.4f}"
            options.append({'key': relative(artifact), 'label': label, 'model': row['model'], 'run': row['run'],
                            'artifact_dir': str(artifact)})
        return options

    # ------------------------------------------------------------------ scoring
    def _model_scores(self, option):
        key = option['key']
        if key in self._scores:
            return self._scores[key]
        train = self.tables['train.jsonl']
        if option['model'] == 'popularity':
            from foodyrec.models.popularity import popularity_scores
            scores = popularity_scores(train, self.n_items)
            matrix = None
            self._scores[key] = ('shared', scores)
            return self._scores[key]
        if option['model'] == 'graph':
            from foodyrec.graph.user_item import graph_score_rows
            self._scores[key] = ('lazy_graph', {})
            return self._scores[key]
        from foodyrec.models.factory import restore_scores
        matrix = restore_scores(option['run'] | {'_artifact_dir': option['artifact_dir']}, self.folder, self.manifest_hash,
                                train, self.n_users, self.n_items)
        self._scores[key] = ('matrix', matrix)
        return self._scores[key]

    def _user_scores(self, option, user):
        kind, value = self._model_scores(option)
        if kind == 'shared':
            return list(value)
        if kind == 'lazy_graph':
            if user not in value:
                from foodyrec.graph.user_item import graph_score_rows
                value.update(graph_score_rows(self.tables['train.jsonl'], self.n_users, self.n_items, [user]))
            return value[user]
        return [float(x) for x in value[user]]

    def guest_scores(self, liked_items):
        """Graph baseline for a visitor known only by a few liked venues; same normalization as graph_score_rows."""
        scores = [0.0] * self.n_items
        for i in liked_items:
            for user in self.train_users[i]:
                for j in self.train_history[user]:
                    scores[j] += 1 / (self.train_degree[user] * math.sqrt(len(self.train_users[i]) * len(self.train_users[j])))
        return scores

    def shared_reviewers(self, item_ids, known_items):
        """{item: (known venue, people)} for the known venue sharing the most train users with the item.

        A fact about the train data, not the model's reason. Pairs sharing one person are left out.
        """
        people = defaultdict(set)
        for r in self.tables['train.jsonl']:
            people[r['item_id']].add(r['user_id'])
        best = {}
        for item in item_ids:
            count, known = max(((len(people[item] & people[j]), -j) for j in known_items), default=(0, 0))
            if count >= 2:
                best[item] = (-known, count)
        return best

    # ------------------------------------------------------------------ public
    def recommend(self, user=None, model_key='popularity', k=10, districts=None, liked_items=None, keep=None):
        """keep: optional predicate on a catalogue row (category, price...). It filters, never rescores."""
        options = {o['key']: o for o in self.models()}
        if model_key not in options:
            raise KeyError(f'Unknown model {model_key}; available: {list(options)}')
        option = options[model_key]
        known = user is not None and 0 <= user < self.n_users and self.train_degree[user] > 0
        exclude = set(self.history[user]) if known else set(liked_items or [])
        if known:
            mode, scores, score_kind = 'personalized', self._user_scores(option, user), option['model']
        elif liked_items:
            mode, scores, score_kind = 'cold_start_graph', self.guest_scores(liked_items), 'guest_graph'
        else:
            option = options['popularity']
            mode, scores, score_kind = 'cold_start_popularity', self._user_scores(option, None), 'popularity'
        allowed = set(districts) if districts else None
        order = sorted((i for i in range(self.n_items) if i not in exclude
                        and (allowed is None or allowed & set(self.item_districts[i]))
                        and (keep is None or keep(self.items[i]))),
                       key=lambda i: (-scores[i], i))
        rows = []
        for rank, i in enumerate(order[:k], 1):
            v = self.items[i]
            rows.append({'rank': rank, 'item_id': i, 'venue_id': v.get('venue_id'), 'name': v.get('name'),
                         'address': v.get('address'), 'category': v.get('category'),
                         'price_min_vnd': v.get('price_min_vnd'), 'price_max_vnd': v.get('price_max_vnd'),
                         'source_url': v.get('source_url'), 'districts': self.item_districts[i], 'score': scores[i]})
        return {'mode': mode, 'model': option['key'] if mode == 'personalized' else score_kind,
                'score_meaning': SCORE_MEANING.get(score_kind, 'điểm xếp hạng, không phải xác suất'),
                'excluded_history_items': len(exclude), 'district_filter': sorted(allowed) if allowed else None,
                'candidates_after_filter': len(order), 'items': rows}


def to_json(result):
    return json.dumps(result, ensure_ascii=False, indent=2)
