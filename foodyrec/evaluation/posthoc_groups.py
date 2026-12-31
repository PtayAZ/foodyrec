"""Exploratory post-hoc subgroup analysis of a completed final test.

  run.cmd posthoc-groups --lock <lock.json> --plan             # 1. freeze group rules (train only)
  run.cmd posthoc-groups --lock <lock.json> --confirm-posthoc  # 2. per-user test metrics by group

Descriptive only, run after the one-time final test. It never selects, tunes or
retrains a model and never edits the final-test result or its ledger.

Step 1 reads train data only. Groups are assigned per test user and written to a
content-addressed plan file before any test label is opened:
  * history: number of positive train interactions (train.jsonl rows), split into
    tertile-based bins whose integer cut points are computed from those train counts;
  * district (multi-district scopes): district holding most of the user's train
    interactions (item_district_ids; ties go to the smaller district ID).
Step 2 requires a completed final test for the same lock, re-checks the lock, the
checkpoints and validation reproduction exactly as final-test does, rebuilds the plan
and refuses if it differs from the frozen file. It then re-scores test with the
final-test code path, refuses unless every per-run aggregate equals the stored
final-test metrics, and writes per-user metrics, group tables and its own ledger.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from foodyrec.analysis.stats import compare_paired, interpret, seed_averaged, seed_summary
from foodyrec.artifacts import relative
from foodyrec.data.locked import item_district_ids, load_locked
from foodyrec.data.prepare import digest
from foodyrec.evaluation.final_test import (AlreadyEvaluated, append_ledger, entry_scores, flatten, ledger_entries,
                                            macro, rank_metrics, reproduce_validation, verify_lock)
from foodyrec.evaluation.lock import lock_content_hash
from foodyrec.paths import ROOT
from foodyrec.scope import Scope, add_scope_arguments, scope_from_args

PLAN_VERSION = 1
RECONCILE_TOL = 1e-12
SMALL_GROUP = 30
REPORT_METRICS = ('recall@10', 'ndcg@10', 'recall@20', 'ndcg@20')
HISTORY_RULE = ('history = number of positive train interactions (train.jsonl rows) of the user; '
                'c1 = floor(q(1/3)), c2 = floor(q(2/3)) of these counts over test users (numpy linear quantile); '
                'low: n <= c1, mid: c1 < n <= c2, high: n > c2; an empty bin is dropped')
DISTRICT_RULE = ('district = district holding most of the user\'s train interactions; an item listed under k districts '
                 'adds 1/k to each; ties go to the smaller district ID; single-district scopes have one group')


def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()[:16]


def history_groups(counts):
    values = np.asarray(sorted(counts.values()), dtype=float)
    c1, c2 = int(np.floor(np.quantile(values, 1 / 3))), int(np.floor(np.quantile(values, 2 / 3)))
    labels = {'low': f'n <= {c1}', 'mid': f'{c1} < n <= {c2}', 'high': f'n > {c2}'}

    def assign(n):
        return 'low' if n <= c1 else ('mid' if n <= c2 else 'high')
    groups = {u: assign(n) for u, n in counts.items()}
    used = [g for g in ('low', 'mid', 'high') if g in set(groups.values())]
    return groups, {'cut_points': [c1, c2], 'bins': {g: labels[g] for g in used}}


def district_groups(train, users, item_districts):
    weight = defaultdict(Counter)
    for r in train:
        ds = item_districts[r['item_id']]
        for d in ds:
            weight[r['user_id']][int(d)] += 1 / len(ds)
    groups, spans = {}, 0
    for u in users:
        w = weight[u]
        top = max(w.values())
        groups[u] = f'district_{min(d for d, v in w.items() if abs(v - top) < 1e-12)}'
        spans += len(w) > 1
    return groups, {'users_with_train_history_in_several_districts': spans}


def build_plan(lock, tables, folder, manifest, identity):
    """Group assignment from train data only. Never touches test.jsonl."""
    users = sorted(tables['eval_users.json']['test'])
    train = tables['train.jsonl']
    counts = Counter(r['user_id'] for r in train)
    missing = [u for u in users if counts[u] == 0]
    if missing:
        raise ValueError(f'{len(missing)} test users have no train interactions; cannot assign history groups')
    counts = {u: counts[u] for u in users}
    hist, hist_meta = history_groups(counts)
    district, district_meta = district_groups(train, users, item_district_ids(folder, manifest))
    body = {'plan_version': PLAN_VERSION, 'lock_id': lock['lock_id'], 'lock_name': lock['name'],
            'dataset': lock['dataset'], 'dataset_manifest_sha256': identity,
            'data_used': ['train.jsonl', 'eval_users.json', 'id_maps.json', 'item_districts (or scope)'],
            'test_labels_read': False,
            'rules': {'history': HISTORY_RULE, 'district': DISTRICT_RULE},
            'history': hist_meta, 'district': district_meta,
            'group_sizes': {'history': dict(sorted(Counter(hist.values()).items())),
                            'district': dict(sorted(Counter(district.values()).items()))},
            'users': [{'user_id': u, 'train_positives': counts[u], 'history_group': hist[u], 'district_group': district[u]}
                      for u in users]}
    return body | {'plan_id': canonical_hash(body)}


def paths(lock, scope):
    out = scope.report_dir(ROOT) / 'posthoc_groups'
    base = f"{lock['name']}_{lock['lock_id']}"
    return out, {'plan': out / f'{base}_plan.json', 'per_user': out / f'{base}_per_user.jsonl',
                 'result': out / f'{base}_groups.json', 'md': out / f'{base}_groups.md', 'ledger': out / 'LEDGER.jsonl'}


def final_test_record(lock, scope):
    folder = scope.report_dir(ROOT) / 'final_test'
    result = folder / f"{lock['name']}_{lock['lock_id']}.json"
    ledger = folder / 'LEDGER.jsonl'
    done = [e for e in ledger_entries(ledger) if e['lock_id'] == lock['lock_id'] and e['status'] == 'completed']
    if not done or not result.is_file():
        raise ValueError(f"No completed final test for lock {lock['lock_id']}; post-hoc analysis runs only after it")
    return result, ledger


def load_lock(args):
    lock_path = Path(args.lock).resolve()
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock_content_hash(lock) != lock['lock_id']:
        raise ValueError('Lock file content does not match its lock_id; it was edited after locking')
    scope = Scope(tuple(lock['scope']['district_ids']), lock['scope']['requested_mode'])
    if args.district_id is not None or args.district_ids or args.all_districts:
        if scope_from_args(args).district_ids != scope.district_ids:
            raise ValueError('Requested scope does not match the model-selection lock')
    return lock_path, lock, scope


BASE_TABLES = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']


def write_plan(args, lock, scope):
    final_test_record(lock, scope)
    folder, manifest, identity, tables = load_locked(scope, lock['protocol'], BASE_TABLES, args.dataset or ROOT / lock['dataset'])
    if identity != lock['dataset_manifest_sha256']:
        raise ValueError('Lock refers to a different dataset version')
    plan = build_plan(lock, tables, folder, manifest, identity)
    out, p = paths(lock, scope)
    out.mkdir(parents=True, exist_ok=True)
    if p['plan'].exists():
        frozen = json.loads(p['plan'].read_text(encoding='utf-8'))
        if frozen['plan_id'] != plan['plan_id']:
            raise ValueError('A different group plan is already frozen for this lock: ' + relative(p['plan']))
        print(f"Plan already frozen (plan_id {plan['plan_id']}): {relative(p['plan'])}")
        return p['plan']
    with p['plan'].open('x', encoding='utf-8') as f:
        f.write(json.dumps(plan | {'created_at': datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2) + '\n')
    append_ledger(p['ledger'], {'lock_id': lock['lock_id'], 'status': 'plan_frozen', 'plan_id': plan['plan_id'],
                                'plan': relative(p['plan']), 'at': datetime.now(timezone.utc).isoformat()})
    print(f"Froze group plan {plan['plan_id']} (train data only): {relative(p['plan'])}")
    print(json.dumps({'history': plan['history'], 'group_sizes': plan['group_sizes'], 'district': plan['district']},
                     ensure_ascii=False, indent=2))
    return p['plan']


def group_summary(label_runs, per_user_by_label, members, paired_spec, metrics, resamples, seed):
    rows = {}
    for label, per_seed in label_runs.items():
        seed_macros = [{m: float(np.mean([s[u][m] for u in members])) for m in metrics} for s in per_seed]
        rows[label] = {m: seed_summary([x[m] for x in seed_macros]) for m in metrics}
    paired = []
    for a, b in paired_spec['pairs']:
        for metric in paired_spec['metrics']:
            t = compare_paired({u: per_user_by_label[a][u] for u in members}, {u: per_user_by_label[b][u] for u in members},
                               metric, resamples, seed) | {'a': a, 'b': b}
            t['interpretation'] = interpret(t)
            paired.append(t)
    return rows, paired


def evaluate(args, lock_path, lock, scope):
    out, p = paths(lock, scope)
    if not p['plan'].is_file():
        raise SystemExit('Refusing: freeze the group plan first with --plan (train data only).')
    previous = [e for e in ledger_entries(p['ledger']) if e['lock_id'] == lock['lock_id'] and e['status'] == 'completed']
    if previous or p['result'].exists():
        raise AlreadyEvaluated(f"Post-hoc group analysis already completed for lock {lock['lock_id']}: {relative(p['result'])}")
    final_path, final_ledger = final_test_record(lock, scope)
    before = {relative(final_path): digest(final_path), relative(final_ledger): digest(final_ledger)}
    final = json.loads(final_path.read_text(encoding='utf-8'))
    frozen = json.loads(p['plan'].read_text(encoding='utf-8'))
    frozen_body = {k: v for k, v in frozen.items() if k not in ('plan_id', 'created_at')}
    if canonical_hash(frozen_body) != frozen['plan_id']:
        raise ValueError('Group plan file was edited after it was frozen')

    folder, manifest, identity, tables = load_locked(scope, lock['protocol'], BASE_TABLES, args.dataset or ROOT / lock['dataset'])
    verify_lock(lock, identity)
    if build_plan(lock, tables, folder, manifest, identity)['plan_id'] != frozen['plan_id']:
        raise ValueError('Group plan rebuilt from train data differs from the frozen plan')
    reproduce_validation(lock, folder, identity, tables)
    append_ledger(p['ledger'], {'lock_id': lock['lock_id'], 'status': 'started', 'plan_id': frozen['plan_id'],
                                'at': datetime.now(timezone.utc).isoformat()})
    # Test labels: permitted for this descriptive post-hoc step.
    _, _, test_identity, test_tables = load_locked(scope, lock['protocol'], ['test.jsonl'], folder, allow_test=True)
    if test_identity != identity:
        raise ValueError('Dataset manifest changed after validation verification')
    targets, seen = defaultdict(set), defaultdict(set)
    for r in test_tables['test.jsonl']:
        targets[r['user_id']].add(r['item_id'])
    seen_splits = lock['spec'].get('test_seen_splits', ['train', 'validation'])
    for r in tables['seen_history.jsonl']:
        if r['observed_in'] in seen_splits:
            seen[r['user_id']].add(r['item_id'])
    users = tables['eval_users.json']['test']
    if not users or set(users) != set(targets) or set(users) != {r['user_id'] for r in frozen['users']}:
        raise ValueError('Test users do not match eval_users.json / the frozen plan')
    n_items = len(tables['id_maps.json']['items'])

    label_runs, per_user_by_label, reconcile, per_user_rows = {}, {}, [], []
    stored = {r['label']: r for r in final['results']}
    for entry in lock['entries']:
        per_seed = []
        for i, run in enumerate(entry['runs'] or [None]):
            scores = entry_scores(entry, run, folder, identity, tables, users)
            per_user = {u: rank_metrics(scores[u], targets[u], seen[u], n_items) for u in users}
            agg = macro(per_user)
            saved = stored[entry['label']]['runs'][i]
            if (run['seed'] if run else None) != saved['seed']:
                raise ValueError('Run order differs from the stored final-test result')
            diff = max(abs(agg[m] - saved['test_metrics'][m]) for m in agg)
            reconcile.append({'label': entry['label'], 'seed': saved['seed'], 'max_abs_diff': diff})
            if diff > RECONCILE_TOL:
                append_ledger(p['ledger'], {'lock_id': lock['lock_id'], 'status': 'aborted_reconciliation',
                                            'label': entry['label'], 'seed': saved['seed'], 'max_abs_diff': diff,
                                            'at': datetime.now(timezone.utc).isoformat()})
                raise ValueError(f"Recomputed test metrics differ from the stored final test ({entry['label']}, "
                                 f"seed {saved['seed']}, max |diff| {diff:.3e}); no group results written")
            flat = flatten(per_user)
            per_seed.append(flat)
            for u in users:
                per_user_rows.append({'label': entry['label'], 'seed': saved['seed'], 'user_id': u} | flat[u])
        label_runs[entry['label']] = per_seed
        per_user_by_label[entry['label']] = seed_averaged(per_seed)

    paired_spec = {'pairs': lock['spec'].get('paired_tests', []),
                   'metrics': lock['spec'].get('paired_metrics', ['ndcg@10', 'recall@20'])}
    # Overall paired tests must also match the stored ones.
    for t in final['paired_tests']:
        again = compare_paired(per_user_by_label[t['a']], per_user_by_label[t['b']], t['metric'], args.resamples, args.seed)
        if (abs(again['bootstrap']['mean_difference'] - t['bootstrap']['mean_difference']) > RECONCILE_TOL
                or again['permutation']['p_value'] != t['permutation']['p_value']):
            raise ValueError(f"Overall paired test {t['a']} vs {t['b']} ({t['metric']}) does not match the final test")

    info = {r['user_id']: r for r in frozen['users']}
    metrics = list(next(iter(label_runs.values()))[0][users[0]])
    groupings = {}
    for kind in ('history', 'district'):
        members = defaultdict(list)
        for u in users:
            members[info[u][f'{kind}_group']].append(u)
        if kind == 'district' and len(members) < 2:
            groupings[kind] = {'skipped': 'single district: identical to the overall final test'}
            continue
        order = list(frozen['history']['bins']) if kind == 'history' else sorted(members)
        groups = []
        for g in order:
            m = sorted(members[g])
            rows, paired = group_summary(label_runs, per_user_by_label, m, paired_spec, metrics, args.resamples, args.seed)
            groups.append({'group': g, 'definition': frozen['history']['bins'].get(g) if kind == 'history' else g,
                           'users': len(m), 'test_targets': sum(len(targets[u]) for u in m),
                           'train_positives_median': float(np.median([info[u]['train_positives'] for u in m])),
                           'small_sample': len(m) < SMALL_GROUP, 'models': rows, 'paired_tests': paired})
        groupings[kind] = {'groups': groups}

    with p['per_user'].open('x', encoding='utf-8') as f:
        for r in per_user_rows:
            g = info[r['user_id']]
            f.write(json.dumps(r | {'history_group': g['history_group'], 'district_group': g['district_group'],
                                    'train_positives': g['train_positives'], 'test_targets': len(targets[r['user_id']])},
                               ensure_ascii=False, sort_keys=True) + '\n')
    after = {k: digest(ROOT / k) for k in before}
    if after != before:
        raise RuntimeError('Final-test result or ledger changed during post-hoc analysis')
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'analysis': 'exploratory post-hoc subgroup analysis after the final test',
              'not_for_model_selection': True, 'lock_id': lock['lock_id'], 'lock': relative(lock_path),
              'plan': relative(p['plan']), 'plan_id': frozen['plan_id'], 'scope': scope.describe(),
              'dataset': relative(folder), 'dataset_manifest_sha256': identity, 'test_users': len(users),
              'candidate_rule': final['candidate_rule'], 'resamples': args.resamples, 'seed': args.seed,
              'reconciliation': {'tolerance': RECONCILE_TOL, 'runs': reconcile,
                                 'max_abs_diff': max(r['max_abs_diff'] for r in reconcile),
                                 'overall_paired_tests_match': True},
              'final_test_files_sha256_unchanged': before, 'per_user_file': relative(p['per_user']),
              'per_user_file_sha256': digest(p['per_user']), 'groupings': groupings}
    with p['result'].open('x', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    p['md'].write_text(render(result, frozen, lock), encoding='utf-8')
    append_ledger(p['ledger'], {'lock_id': lock['lock_id'], 'status': 'completed', 'plan_id': frozen['plan_id'],
                                'result': relative(p['result']), 'at': datetime.now(timezone.utc).isoformat()})
    print(p['md'].read_text(encoding='utf-8'))
    return p['result']


def fmt(s):
    return f"{s['mean']:.4f}" + (f" ± {s['sample_std']:.4f}" if s['sample_std'] is not None else '')


def render(result, plan, lock):
    rec = result['reconciliation']
    lines = [f"# Phân tích hậu kiểm theo nhóm — {lock['name']} (lock `{lock['lock_id']}`)", '',
             '**Phân tích thăm dò sau final test.** Không dùng để chọn, tinh chỉnh hay huấn luyện lại mô hình. '
             'Mô hình, checkpoint, seed, tập ứng viên và cách tính metric giữ nguyên như final test.', '',
             f"{result['test_users']} test user. Quy tắc nhóm chốt trước khi mở nhãn test (plan `{plan['plan_id']}`, chỉ dùng train): "
             f"`{relative(ROOT / result['plan'])}`.", '',
             f"Đối chiếu: metric gộp tính lại của {len(rec['runs'])} run khớp final test đã lưu (|sai lệch| lớn nhất "
             f"{rec['max_abs_diff']:.1e}, ngưỡng {rec['tolerance']:.0e}); kiểm định cặp tổng thể khớp. "
             'File kết quả và ledger final test không đổi (SHA256 trước/sau).', '',
             '## Quy tắc nhóm', '', f"- Lịch sử: {plan['rules']['history']}. Ngưỡng: {plan['history']['cut_points']}.",
             f"- Quận: {plan['rules']['district']}."]
    if 'users_with_train_history_in_several_districts' in plan['district']:
        lines.append(f"- User có lịch sử train ở nhiều quận: {plan['district']['users_with_train_history_in_several_districts']}.")
    names = {'history': 'Theo mức độ lịch sử train', 'district': 'Theo quận chính (train)'}
    for kind, data in result['groupings'].items():
        lines += ['', f'## {names[kind]}', '']
        if 'skipped' in data:
            lines.append('Bỏ qua: chỉ có một quận, trùng với kết quả final test tổng thể.')
            continue
        labels = list(data['groups'][0]['models'])
        lines += ['| Nhóm | Định nghĩa | User | Mục tiêu test | Trung vị train | Mô hình | ' + ' | '.join(REPORT_METRICS) + ' |',
                  '|---|---|---:|---:|---:|---|' + '---:|' * len(REPORT_METRICS)]
        for g in data['groups']:
            for j, label in enumerate(labels):
                head = (f"| {g['group']}{' ⚠' if g['small_sample'] else ''} | {g['definition']} | {g['users']} | {g['test_targets']} | "
                        f"{g['train_positives_median']:g} | ") if j == 0 else '| | | | | | '
                lines.append(head + f'{label} | ' + ' | '.join(fmt(g['models'][label][m]) for m in REPORT_METRICS) + ' |')
        tests = [(g, t) for g in data['groups'] for t in g['paired_tests']]
        if tests:
            lines += ['', '| Nhóm | A vs B | Metric | Δ (A−B) | Bootstrap 95% CI | p | A>B / A<B / = | Diễn giải |',
                      '|---|---|---|---:|---|---:|---|---|']
            for g, t in tests:
                b = t['bootstrap']
                lines.append(f"| {g['group']} | {t['a']} vs {t['b']} | {t['metric']} | {b['mean_difference']:+.4f} | "
                             f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {t['permutation']['p_value']:.3f} | "
                             f"{t['wins_a']}/{t['wins_b']}/{t['ties']} | {t['interpretation']} |")
    lines += ['', '## Giới hạn', '',
              f'- ⚠ = nhóm dưới {SMALL_GROUP} user; trung bình nhóm rất không ổn định.',
              '- ± là độ lệch chuẩn giữa các seed trên metric gộp của nhóm, không phải khoảng tin cậy.',
              '- Kiểm định cặp trong từng nhóm không hiệu chỉnh so sánh bội; một nhóm có p < 0.05 không đủ để kết luận.',
              '- Nhóm lịch sử chia theo phân vị trên cùng tập user, không phải ngưỡng có ý nghĩa nghiệp vụ.',
              '- Một split cố định; kết quả không thay thế final test tổng thể.', '',
              f"Metric từng user: `{result['per_user_file']}`."]
    return '\n'.join(lines) + '\n'


def run(args):
    if args.resamples < 1:
        raise ValueError('At least one resample is required')
    lock_path, lock, scope = load_lock(args)
    if args.plan:
        return write_plan(args, lock, scope)
    if not args.confirm_posthoc:
        raise SystemExit('Choose --plan (freeze group rules from train) or --confirm-posthoc (evaluate after the plan).')
    out, _ = paths(lock, scope)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(out / '.posthoc.lock', timeout=0):
            return evaluate(args, lock_path, lock, scope)
    except Timeout as exc:
        raise AlreadyEvaluated(f'Another post-hoc analysis is in progress for scope {scope.key}') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--dataset', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Freeze group rules and assignments from train data only.')
    mode.add_argument('--confirm-posthoc', action='store_true', help='Compute per-user test metrics by frozen group.')
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261120, help='Same default as final-test.')
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
