"""Train BPR, content cosine, pinned BM3 or TMLP on the locked validation protocol.

Works for any dataset scope (--district-id / --district-ids / --all-districts / --dataset).
Never reads test labels. Never overwrites: a finished run with the same configuration
is reported as already completed; --force-new-run writes a separate artifact.
Each run gets an experiment ID (dataset, scope, model, variant, features, seed,
training config, checkpoint selection) and an immutable report under
reports/<scope>/runs/.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

from foodyrec.artifacts import artifacts_root, feature_dir, relative, trained_dir
from foodyrec.data.locked import load_locked
from foodyrec.data.prepare import digest, write_jsonl
from foodyrec.evaluation.metrics import user_metrics
from foodyrec.experiments.identity import experiment_block, experiment_identity
from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args

TMLP_VARIANTS = ('full', 'no_tps', 'no_topology_loss', 'text_only', 'image_only')


def should_stop(epoch, best_epoch, enabled=True, patience=20):
    return enabled and epoch-best_epoch >= patience


def evaluate(scores, targets, seen, users, ks):
    import numpy as np
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite prediction scores')
    items = np.arange(scores.shape[1])
    max_k = max(ks)
    sums = {k: Counter() for k in ks}; top = []
    for user in users:
        if not targets[user] or targets[user] & seen[user]:
            raise ValueError('Invalid validation targets/seen mask')
        if min(targets[user]) < 0 or max(targets[user]) >= len(items):
            raise ValueError('Target outside warm catalog')
        candidate_mask = np.ones(len(items), dtype=bool)
        candidate_mask[[i for i in seen[user] if 0 <= i < len(items)]] = False
        candidates = items[candidate_mask]
        order = np.lexsort((candidates, -scores[user, candidates]))
        ranked = candidates[order[:max_k]].tolist()
        for k in ks: sums[k].update(user_metrics(ranked, targets[user], k))
        top.append({'user_id': user, 'items': ranked})
    return {f'{metric}@{k}': sums[k][metric]/len(users) for k in ks for metric in ['recall', 'ndcg']}, top


def validation_inputs(tables):
    targets, seen = defaultdict(set), defaultdict(set)
    for r in tables['validation.jsonl']: targets[r['user_id']].add(r['item_id'])
    for r in tables['seen_history.jsonl']:
        if r['observed_in'] == 'train': seen[r['user_id']].add(r['item_id'])
    return targets, seen


def write_exclusive(path, text):
    """Create a new report file; refuse to replace an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(text)


def completed_run(artifact):
    path = artifact / 'run.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def claim_artifact(artifact, force_new_run):
    """Return the folder to write. Existing complete runs are never overwritten."""
    if completed_run(artifact):
        if not force_new_run:
            return None
        n = 2
        while (artifact.parent / f'{artifact.name}_rerun{n}').exists():
            n += 1
        artifact = artifact.parent / f'{artifact.name}_rerun{n}'
    elif artifact.exists() and any(artifact.iterdir()):
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        incomplete = artifact.parent / f'{artifact.name}_incomplete_{stamp}'
        artifact.rename(incomplete)
        print(f'Previous attempt had no run.json; kept as {incomplete.name}', flush=True)
    artifact.mkdir(parents=True, exist_ok=True)
    return artifact


def resolve_resume_checkpoint(planned, resume, resume_from):
    from foodyrec.models.checkpoint import latest_checkpoint
    local = latest_checkpoint(planned) if (resume or resume_from is not None) else None
    explicit = None
    if resume_from is not None:
        explicit = latest_checkpoint(resume_from)
        if explicit is None:
            raise FileNotFoundError('No epoch checkpoint found at --resume-from: ' + str(resume_from))
    if local is None:
        return explicit, False
    if explicit is None:
        return local, True
    local_ep = int(local.stem[len('epoch_'):])
    explicit_ep = int(explicit.stem[len('epoch_'):])
    if explicit_ep > local_ep:
        return explicit, False
    return local, True


def run(args):
    import numpy as np
    import torch
    from foodyrec.models.checkpoint import (
        capture_rng, cpu_tree, load_checkpoint, load_state, prune_checkpoints, restore_rng, save_epoch, stable_config,
    )
    from foodyrec.models.factory import resolve_device
    torch.set_num_threads(args.threads)
    device = resolve_device(getattr(args, 'device', 'cpu')) if args.model != 'embedding' else torch.device('cpu')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    scope = scope_from_args(args)
    required = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    dataset, manifest, manifest_hash, tables = load_locked(scope, args.protocol, required, args.dataset)
    maps, train = tables['id_maps.json'], tables['train.jsonl']
    U, I = len(maps['users']), len(maps['items'])
    users = tables['eval_users.json']['validation']
    if not users: raise ValueError('No eligible validation users')
    targets, seen = validation_inputs(tables)
    variant = args.variant if args.model == 'tmlp' else 'full'
    paper_selection = getattr(args, 'paper_selection', False)
    selection_metric = 'recall@20' if paper_selection else 'ndcg@10'
    features = None; feature_manifest = None; feature_hash = None; text = image = mask = None
    if args.model != 'bpr':
        from foodyrec.models.factory import load_features
        features = args.features.resolve() if args.features else feature_dir(dataset, args.images_per_item, root=args.artifacts_dir)
        allow_missing = ((args.model == 'tmlp' and getattr(args, 'allow_missing_tmlp_images', False)) or
                         (args.model == 'bm3' and getattr(args, 'allow_missing_bm3_images', False)))
        text, image, mask, feature_manifest, feature_hash = load_features(
            features, dataset, manifest_hash, I, require_complete=args.model != 'embedding' and not allow_missing)
    config = {'model': args.model, 'seed': args.seed, 'embedding_dim': args.dim, 'epochs': args.epochs,
              'batch_size': args.batch_size, 'learning_rate': .001, 'patience_epochs': 20, 'evaluation_every': 5,
              'dataset_manifest_sha256': manifest_hash, 'feature_manifest_sha256': feature_hash, 'threads': args.threads}
    if paper_selection:
        config.update({'selection_metric': selection_metric, 'evaluation_every': 1})
    if args.model == 'tmlp' and not mask.all():
        config['missing_image_handling'] = 'mask image MLP output; omit missing items from image kNN'
    bm3_image_mask = None
    if args.model == 'bm3' and not mask.all():  # reached only with --allow-missing-bm3-images
        from foodyrec.models.bm3_adapter import MISSING_IMAGE_HANDLING
        config['missing_image_handling'] = MISSING_IMAGE_HANDLING
        bm3_image_mask = mask
    topology = None; topology_manifest = None
    if args.model == 'tmlp':
        from foodyrec.models.tmlp_adapter import prepare_topology, upstream as tmlp_upstream, variant_topology
        image_weight, prune = variant_topology(variant)
        topology, topology_manifest = prepare_topology(features, feature_hash, image_weight=image_weight, prune=prune)
        config.update({'learning_rate': .0001, 'tmlp_upstream_commit': tmlp_upstream()[2]['commit'],
                       'topology_sha256': digest(topology), 'tmlp_preset': 'released_yaml_4layers512_alpha1.2_v1'})
        if variant != 'full':
            config['tmlp_variant'] = variant  # absent for 'full' so historical config hashes stay valid
    if args.disable_early_stopping and args.model != 'embedding':
        config['early_stopping_enabled'] = False
    if args.model == 'embedding':
        config = {'model': 'embedding', 'trainable': False, 'profile_dimension': int(text.shape[1]+image.shape[1]),
                  'modality_weights': [.5, .5], 'user_profile': 'mean positive train items, L2 normalized',
                  'dataset_manifest_sha256': manifest_hash, 'feature_manifest_sha256': feature_hash, 'threads': args.threads}
        if not mask.all():
            config['missing_image_handling'] = 'image block zeroed by image_mask; text-only profile for those items'
    run_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]

    def identify(final_config):
        # Always computed from the final stored config so new and historical runs share one ID function.
        return experiment_identity(manifest=manifest, dataset_folder=dataset, manifest_hash=manifest_hash,
                                   model=args.model, protocol=manifest['config']['protocol'], config=final_config,
                                   feature_manifest=feature_manifest, variant=variant)

    planned = trained_dir(args.model, dataset, run_hash, args.artifacts_dir)
    if completed_run(planned) and not args.force_new_run:
        existing = completed_run(planned)
        print(json.dumps({'status': 'already_completed', 'artifact': relative(planned),
                          'experiment_id': (existing.get('experiment') or {}).get('experiment_id') or identify(existing['config'])[1],
                          'metrics': existing['metrics']}, ensure_ascii=False, indent=2), flush=True)
        return planned
    resume_path = None; use_planned = False
    if args.model != 'embedding':
        resume_path, use_planned = resolve_resume_checkpoint(planned, getattr(args, 'resume', False), getattr(args, 'resume_from', None))
    if use_planned:
        planned.mkdir(parents=True, exist_ok=True)
        artifact = planned
    else:
        artifact = claim_artifact(planned, args.force_new_run)
        if artifact is None:
            existing = completed_run(planned)
            print(json.dumps({'status': 'already_completed', 'artifact': relative(planned),
                              'experiment_id': (existing.get('experiment') or {}).get('experiment_id') or identify(existing['config'])[1],
                              'metrics': existing['metrics']}, ensure_ascii=False, indent=2), flush=True)
            return planned
    start = time.perf_counter(); prior_elapsed = 0.0; history = []; gradient_check = {}; upstream_info = None
    if args.model == 'embedding':
        from foodyrec.models.factory import embedding_scores
        scores, profile = embedding_scores(text, image, mask, train, U)
        best, best_top = evaluate(scores, targets, seen, users, args.k); best_epoch = 0
        np.save(artifact/'user_profile.npy', profile, allow_pickle=False)
    else:
        from foodyrec.models.bm3_adapter import upstream
        from foodyrec.models.factory import build, predict
        _, provenance = upstream()
        upstream_info = {'repository': provenance['repository'], 'commit': provenance['commit']}
        model, model_config, provenance = build(args.model, train, U, I, features=features, topology=topology,
                                                batch_size=args.batch_size, dim=args.dim, variant=variant, device=device,
                                                image_mask=bm3_image_mask)
        if args.model == 'bpr':
            from common.loss import BPRLoss
            bpr_loss = BPRLoss()
        elif args.model == 'bm3':
            config['bm3_config'] = model_config
        else:
            config['tmlp_config'] = model_config
            upstream_info = {'repository': provenance['repository'], 'commit': provenance['commit']}
        opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        edge_users = torch.tensor([r['user_id'] for r in train], dtype=torch.long)
        edge_items = torch.tensor([r['item_id'] for r in train], dtype=torch.long)
        rng = np.random.default_rng(args.seed)
        best_value = -float('inf'); best = None; best_top = None; best_state = None; best_epoch = 0
        start_epoch = 1; stopped_early = False
        if resume_path is not None:
            ckpt = load_checkpoint(resume_path)
            if stable_config(ckpt['config']) != stable_config(config):
                raise ValueError('Resume checkpoint config does not match current run configuration: ' + str(resume_path))
            load_state(model, ckpt['model_state_dict'])
            opt.load_state_dict(ckpt['optimizer_state_dict'])
            best_value = ckpt['best_value']
            best = ckpt['best_metrics']
            best_top = ckpt['best_top']
            best_epoch = ckpt['best_epoch']
            best_state = ckpt['best_state_dict']
            history = list(ckpt.get('history') or [])
            gradient_check = dict(ckpt.get('gradient_check') or {})
            prior_elapsed = float(ckpt.get('elapsed_seconds', 0.0))
            stopped_early = bool((ckpt.get('early_stopping') or {}).get('stopped', False))
            restore_rng(ckpt['rng_state'], rng, device)
            start_epoch = int(ckpt['epoch']) + 1
            print(f"Resumed {args.model}[{variant}] from {resume_path} (epoch={ckpt['epoch']}, best_epoch={best_epoch}, next_epoch={start_epoch})", flush=True)
        for epoch in range(start_epoch, args.epochs+1):
            if stopped_early:
                break
            model.train(); loss_sum = 0.; order = torch.randperm(len(train))
            for batch in order.split(args.batch_size):
                u, i = edge_users[batch], edge_items[batch]
                u_dev, i_dev = u.to(device), i.to(device)
                opt.zero_grad(set_to_none=True)
                if args.model in ('bpr', 'tmlp'):
                    n = rng.integers(0, I, size=len(batch))
                    for j, user in enumerate(u.tolist()):
                        if len(seen[user]) >= I: raise ValueError('No unseen training negatives')
                        while int(n[j]) in seen[user]: n[j] = rng.integers(0, I)
                    n_dev = torch.tensor(n, dtype=torch.long, device=device)
                    if args.model == 'bpr':
                        ue, ie, ne = model.user(u_dev), model.item(i_dev), model.item(n_dev)
                        loss = bpr_loss((ue*ie).sum(1), (ue*ne).sum(1)) + 1e-4*(ue.square().sum()+ie.square().sum()+ne.square().sum())/(2*len(u))
                    else: loss = model.calculate_loss((u_dev, i_dev, n_dev)).mean()
                else: loss = model.calculate_loss((u_dev, i_dev)).mean()
                if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                loss.backward()
                if not gradient_check:
                    if args.model == 'bpr':
                        watched = {'user': model.user.weight, 'item': model.item.weight}
                    elif args.model == 'tmlp':
                        from foodyrec.models.tmlp_adapter import watched_parameters
                        watched = watched_parameters(model, variant)
                    else:
                        watched = {'user_id': model.user_embedding.weight, 'item_id': model.item_id_embedding.weight,
                                   'image_projection': model.image_trs.weight, 'text_projection': model.text_trs.weight}
                    for name, param in watched.items():
                        norm = float(param.grad.norm()) if param.grad is not None else 0.
                        if not norm > 0 or not np.isfinite(norm): raise ValueError('Missing/nonfinite gradient: '+name)
                        gradient_check[name] = norm
                opt.step(); loss_sum += float(loss.detach())*len(batch)
            if epoch == 1 or epoch % config['evaluation_every'] == 0:
                metrics, top = evaluate(predict(args.model, model, U), targets, seen, users, args.k)
                history.append({'epoch': epoch, 'train_loss': loss_sum/len(train), 'validation': metrics})
                print(f'{args.model}[{variant}] epoch={epoch} loss={loss_sum/len(train):.5f} val_{selection_metric}={metrics[selection_metric]:.5f}', flush=True)
                if metrics[selection_metric] > best_value+1e-10:
                    best_value = metrics[selection_metric]; best = metrics; best_top = top; best_epoch = epoch
                    best_state = cpu_tree(model.state_dict())
            stopped_early = should_stop(epoch, best_epoch, not args.disable_early_stopping, config['patience_epochs'])
            elapsed_total = (time.perf_counter()-start)+prior_elapsed
            ckpt_path = save_epoch(artifact, epoch, {
                'epoch': epoch,
                'model_state_dict': cpu_tree(model.state_dict()),
                'optimizer_state_dict': cpu_tree(opt.state_dict()),
                'best_value': best_value,
                'best_metrics': best,
                'best_top': best_top,
                'best_epoch': best_epoch,
                'best_state_dict': best_state,
                'early_stopping': {
                    'enabled': not args.disable_early_stopping,
                    'patience_epochs': config['patience_epochs'],
                    'best_epoch': best_epoch,
                    'epochs_since_best': epoch - best_epoch,
                    'stopped': stopped_early,
                },
                'rng_state': capture_rng(rng, device),
                'history': history,
                'gradient_check': gradient_check,
                'elapsed_seconds': elapsed_total,
                'config': config,
            })
            prune_checkpoints(artifact, getattr(args, 'keep_checkpoints', 3))
            if stopped_early:
                print(f'Early stopping at epoch {epoch}; best epoch {best_epoch}', flush=True)
                break
            stop_after = getattr(args, 'stop_after_epoch', None)
            max_minutes = getattr(args, 'max_minutes', None)
            hit_epoch_limit = stop_after is not None and epoch >= stop_after and epoch < args.epochs
            hit_time_limit = max_minutes is not None and (time.perf_counter()-start) >= max_minutes*60.0 and epoch < args.epochs
            if hit_epoch_limit or hit_time_limit:
                print(json.dumps({
                    'status': 'paused_for_resume',
                    'reason': 'stop_after_epoch' if hit_epoch_limit else 'max_minutes',
                    'epoch': epoch,
                    'best_epoch': best_epoch,
                    'checkpoint': relative(ckpt_path),
                    'artifact': relative(artifact),
                }, ensure_ascii=False, indent=2), flush=True)
                return artifact
        if best_state is None:
            raise RuntimeError('No validation evaluation completed before finishing')
        load_state(model, best_state)
        temporary = artifact/'model.pt.tmp'
        torch.save({'state_dict': cpu_tree(model.state_dict()), 'config': config, 'best_epoch': best_epoch}, temporary)
        temporary.replace(artifact/'model.pt')
        with torch.inference_mode():
            if args.model == 'bpr': ue, ie = model.user.weight, model.item.weight
            else: ue, ie = model.forward()
            # Pre-predictor embeddings for analysis only. Ranking uses factory.predict (BM3 applies its predictor).
            np.save(artifact/'user_embeddings.npy', ue.detach().cpu().numpy(), allow_pickle=False)
            np.save(artifact/'item_embeddings.npy', ie.detach().cpu().numpy(), allow_pickle=False)
    identity, experiment_id = identify(config)
    experiment = experiment_block(identity, experiment_id, run_hash)
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'model': args.model, 'split': 'validation',
              'protocol': manifest['config']['protocol'], 'config': config, 'best_epoch': best_epoch, 'metrics': best,
              'evaluated_users': len(users), 'users': U, 'items': I, 'train_edges': len(train),
              'runtime_seconds': (time.perf_counter()-start)+prior_elapsed, 'gradient_check': gradient_check, 'upstream': upstream_info,
              'features': feature_manifest, 'history': history, 'artifact': relative(artifact),
              'dataset': relative(dataset), 'dataset_manifest_sha256': manifest_hash, 'test_metrics_computed': False,
              'experiment': experiment,
              'notes': ['Exploratory validation; no test labels loaded.',
                        'BPR negatives, when used, sample unseen train items only and are never stored as fabricated reviews.',
                        'BM3 retains upstream loss/forward/predict; only sparse adjacency construction is replaced for modern APIs.',
                        'Frozen pretrained encoders; BM3 feature embedding tables remain trainable as upstream.',
                        'Foody labels, snapshot features and pooling differ from the original Amazon experiments.']}
    if args.model == 'tmlp':
        result['topology'] = topology_manifest
        result['notes'] = ['Pinned TMLP original forward, calculate_loss and scoring; shared generic loader from BM3.',
                           'Pretrained encoder arrays frozen. Released TMLP forward reads v_feat/t_feat directly; its registered modality embedding tables are not used by forward.',
                           'TPS is feature-only, precomputed using released tools with SciPy .A compatibility. No held-out interaction labels read.',
                           'BPR negatives use train-only seen mask and are not stored as fabricated observations.',
                           'Released YAML preset, lr0.0001, 4 MLP layers hidden512, alpha1.2; Foody encoder/labels differ from paper.',
                           f'Variant: {variant}. Validation exploratory only; no test metrics.']
    write_jsonl(artifact/'validation_topk.jsonl', best_top)
    write_exclusive(artifact/'run.json', json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    reports = scope.report_dir(ROOT) if not args.dataset else ROOT/'reports'/'datasets'/relative(dataset).replace('/', '_')
    report = reports/'runs'/f"{args.model}_{variant}_{result['protocol']}_{experiment_id}_{artifact.name.rsplit('_', 1)[-1]}.json"
    write_exclusive(report, json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    with (reports/'runs'/'index.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'experiment_id': experiment_id, 'artifact': result['artifact'], 'report': relative(report),
                            'model': args.model, 'variant': variant, 'seed': config.get('seed'),
                            'images_per_item': (feature_manifest or {}).get('images_per_item_requested'),
                            'epochs': config.get('epochs'), 'early_stopping': config.get('early_stopping_enabled', True),
                            'dataset_manifest_sha256': manifest_hash, 'run_json_sha256': digest(artifact/'run.json'),
                            'created_at': result['created_at']}, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['features', 'history', 'experiment']} |
                     {'experiment_id': experiment_id, 'report': relative(report)}, ensure_ascii=False, indent=2), flush=True)
    return artifact


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=['bpr', 'embedding', 'bm3', 'tmlp'], required=True)
    add_scope_arguments(parser)
    parser.add_argument('--dataset', type=Path, help='Explicit prepared dataset folder (older version); overrides the scope pointer.')
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--features', type=Path)
    parser.add_argument('--images-per-item', type=int, default=1)
    parser.add_argument('--variant', choices=TMLP_VARIANTS, default='full', help='TMLP ablation variant (TMLP only).')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--disable-early-stopping', action='store_true', help='Diagnostic fixed-epoch budget; still select best checkpoint by validation. Apply the same policy to all compared seeds.')
    parser.add_argument('--paper-selection', action='store_true', help='Evaluate every epoch and select by validation Recall@20.')
    parser.add_argument('--allow-missing-tmlp-images', action='store_true', help='Use explicit image masks with full TMLP.')
    parser.add_argument('--allow-missing-bm3-images', action='store_true',
                        help='BM3 only: zero image vector for items without an image (kept zero, excluded from image losses). '
                             'Default: BM3 refuses features with missing images.')
    parser.add_argument('--k', nargs='+', type=int, default=[5, 10, 20])
    parser.add_argument('--artifacts-dir', type=Path, help='Output root for features/trained artifacts (default: artifacts/).')
    parser.add_argument('--device', default='cpu', help='Training device: cpu (default), cuda, cuda:<idx>, or auto.')
    parser.add_argument('--resume', action='store_true', help='Resume an unfinished run from checkpoints/ in the planned artifact folder.')
    parser.add_argument('--resume-from', type=Path, help='Explicit checkpoint file (.pt) or artifact folder to resume from.')
    parser.add_argument('--keep-checkpoints', type=int, default=3, help='Number of recent epoch checkpoints to keep (0 keeps all).')
    parser.add_argument('--stop-after-epoch', type=int, help='Stop gracefully after completing this epoch (keeps checkpoint for resume).')
    parser.add_argument('--max-minutes', type=float, help='Stop gracefully after an epoch once runtime reaches this limit (keeps checkpoint).')
    parser.add_argument('--force-new-run', action='store_true', help='Train again although an identical completed run exists; writes a new artifact.')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.epochs, args.dim, args.batch_size, args.threads, *args.k) < 1 or 10 not in args.k:
        parser.error('Positive numeric arguments; K must include 10 for validation selection')
    if args.keep_checkpoints < 0:
        parser.error('--keep-checkpoints must be >= 0')
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error('--stop-after-epoch must be >= 1')
    if args.max_minutes is not None and args.max_minutes <= 0:
        parser.error('--max-minutes must be > 0')
    if args.force_new_run and (args.resume or args.resume_from is not None):
        parser.error('--force-new-run cannot be combined with --resume or --resume-from')
    if args.paper_selection and 20 not in args.k:
        parser.error('--paper-selection requires K=20')
    if args.allow_missing_tmlp_images and (args.model != 'tmlp' or args.variant != 'full'):
        parser.error('--allow-missing-tmlp-images requires full TMLP')
    if args.allow_missing_bm3_images and args.model != 'bm3':
        parser.error('--allow-missing-bm3-images requires --model bm3')
    if args.variant != 'full' and args.model != 'tmlp':
        parser.error('--variant applies to TMLP only')
    run(args)


if __name__ == '__main__':
    main()
