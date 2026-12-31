"""Compare all specified seeds under default stopping and a fixed-epoch diagnostic."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args


def summarize(runs):
    return {metric:{'mean':statistics.mean(r['metrics'][metric] for r in runs),
                    'sample_std':statistics.stdev(r['metrics'][metric] for r in runs)}
            for metric in ['recall@10','ndcg@10','recall@20','ndcg@20']}


def run(args):
    scope=scope_from_args(args)
    from foodyrec.data.locked import load_locked
    _,_,identity,_=load_locked(scope,args.protocol,['id_maps.json'])
    out=scope.report_dir(ROOT)/'comparisons'
    out.mkdir(parents=True,exist_ok=True)
    groups={'early_stopping':{},'fixed_budget':{}}
    for path in sorted((ROOT/'artifacts').glob('trained_bm3_*/run.json')):
        r=json.loads(path.read_text(encoding='utf-8'));cfg=r['config'];seed=cfg.get('seed')
        if seed not in args.seeds or r.get('dataset_manifest_sha256')!=identity:
            continue
        if (r.get('features')or{}).get('images_per_item_requested')!=args.images_per_item or cfg['epochs']!=args.epochs:
            continue
        group='early_stopping' if cfg.get('early_stopping_enabled',True) else 'fixed_budget'
        if seed in groups[group]:
            raise ValueError(f'Multiple configurations for {group}, seed {seed}; select a matched experiment rather than the best score')
        groups[group][seed]=r
    if any(set(group)!=set(args.seeds) for group in groups.values()):
        raise ValueError('Missing seeds in one policy. Run every requested seed under both policies first.')
    signatures=set()
    for group in groups.values():
        for r in group.values():
            config=dict(r['config']);config.pop('seed');config.pop('early_stopping_enabled',None)
            signatures.add(json.dumps(config,sort_keys=True))
    if len(signatures)!=1:
        raise ValueError('Seeds or policies differ in more than initialization/stopping; comparison is confounded')
    rows=[]
    for seed in args.seeds:
        old,new=groups['early_stopping'][seed],groups['fixed_budget'][seed]
        new_history={h['epoch']:h for h in new['history']}
        prefix_matches=True
        for h in old['history']:
            other=new_history.get(h['epoch'])
            if other is None or abs(h['train_loss']-other['train_loss'])>1e-6:
                prefix_matches=False;break
            if any(abs(v-other['validation'][key])>1e-10 for key,v in h['validation'].items()):
                prefix_matches=False;break
        if new['history'][-1]['epoch']!=args.epochs or not prefix_matches:
            raise ValueError(f'Seed {seed}: fixed budget not completed or original trajectory not reproduced')
        row={'seed':seed,'original_last_epoch':old['history'][-1]['epoch'],'original_best_epoch':old['best_epoch'],
             'fixed_last_epoch':new['history'][-1]['epoch'],'fixed_best_epoch':new['best_epoch'],
             'original_metrics':old['metrics'],'fixed_metrics':new['metrics'],
             'original_prefix_reproduced':prefix_matches,'original_artifact':old['artifact'],'fixed_artifact':new['artifact']}
        rows.append(row)
        # train.py already wrote each run's own report; this command never rewrites them.
    result={'created_at':datetime.now(timezone.utc).isoformat(),'dataset_manifest_sha256':identity,
            'images_per_item':args.images_per_item,'seeds':args.seeds,'epochs_budget':args.epochs,'rows':rows,
            'early_stopping_summary':summarize(list(groups['early_stopping'].values())),
            'fixed_budget_summary':summarize(list(groups['fixed_budget'].values())),
            'test_metrics_computed':False,'interpretation':
            'Controlled validation-only stopping-policy diagnostic; original low seed retained, all seeds receive the same extended budget. No statistical superiority or test claim.'}
    import hashlib
    tag=hashlib.sha256(json.dumps([r['original_artifact'] for r in rows]+[r['fixed_artifact'] for r in rows]).encode()).hexdigest()[:12]
    stem=out/f'seed_stability_i{args.images_per_item}_{tag}'
    if stem.with_suffix('.json').exists():
        print('Unchanged inputs; existing report kept: '+str(stem.with_suffix('.json')));return
    stem.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# Kiểm tra độ ổn định seed BM3','',f'Scope {scope.key}; cùng split, feature {args.images_per_item} ảnh/quán và cấu hình; chỉ khác seed và chính sách dừng. Không dùng test.','',f'| Seed | Dừng cũ | Best epoch cũ | nDCG@10 cũ | Best epoch trong {args.epochs} | nDCG@10 trong {args.epochs} |','|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['seed']} | {r['original_last_epoch']} | {r['original_best_epoch']} | {r['original_metrics']['ndcg@10']:.6f} | {r['fixed_best_epoch']} | {r['fixed_metrics']['ndcg@10']:.6f} |")
    lines += ['',f'## Trung bình ± độ lệch chuẩn mẫu ({len(args.seeds)} seed: {args.seeds})','','| Metric | Early stopping cũ | Ngân sách cố định, best validation checkpoint |','|---|---:|---:|']
    for metric in result['fixed_budget_summary']:
        a=result['early_stopping_summary'][metric];b=result['fixed_budget_summary'][metric]
        lines.append(f"| {metric} | {a['mean']:.6f} ± {a['sample_std']:.6f} | {b['mean']:.6f} ± {b['sample_std']:.6f} |")
    lines += ['','Mọi đường loss/metric trước điểm dừng cũ được tái hiện, nên đây là đối chứng kéo dài cùng trajectory, không thay split/feature hoặc chọn lại seed.',
              'Nếu một seed có checkpoint tốt hơn sau điểm dừng cũ, đó là bằng chứng early stopping đã cắt quá sớm trong lần chạy đó. Không suy ra mọi dao động giữa seed đều do nguyên nhân đó.',
              f'Best validation checkpoint được chọn trong ngân sách {args.epochs} epoch, không phải metric tại đúng epoch cuối. Giữ lại đầy đủ kết quả cũ; không thay riêng seed thấp rồi gộp với các seed dùng chính sách khác.',
              'Đây là lựa chọn chính sách theo validation. Cần khóa chính sách trước test và ghi trung bình/độ lệch chuẩn; không so sánh bảng model cũ với một seed mới tốt nhất.',
              '', 'Chạy lại: commands/check_seed_stability.cmd. Tổng hợp các run có sẵn: run.cmd seed-report --images-per-item 5.']
    stem.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    add_scope_arguments(parser)
    parser.add_argument('--protocol',choices=['static','temporal'],default='static')
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    parser.add_argument('--images-per-item',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=300)
    args=parser.parse_args()
    if len(set(args.seeds))<2 or len(set(args.seeds))!=len(args.seeds):
        parser.error('At least two distinct seeds required')
    run(args)
