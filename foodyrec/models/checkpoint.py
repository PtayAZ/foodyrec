"""Immutable epoch snapshots, portable tensor storage and full RNG restoration."""
import copy
import os
from pathlib import Path
import random


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def capture_rng(generator, device):
    import numpy as np
    import torch
    state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': (state[0], state[1].tolist(), state[2], state[3], state[4]),
            'numpy_generator': copy.deepcopy(generator.bit_generator.state),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else []}


def restore_rng(state, generator, device):
    import numpy as np
    import torch
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    generator.bit_generator.state = state['numpy_generator']
    torch.set_rng_state(state['torch_cpu'].cpu())
    if str(device).startswith('cuda') and state.get('torch_cuda'):
        if len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from resume checkpoint')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['torch_cuda']])


def stable_config(config):
    """Only filesystem locations, device and thread count may change when moving a run to another session."""
    result = copy.deepcopy(config)
    result.pop('threads', None)
    for key in ('tmlp_config', 'bm3_config'):
        for name in ('data_path', 'dataset', 'adj_tensor_path', 'device'):
            result.get(key, {}).pop(name, None)
    return result


def _unique_temp(target):
    candidate = target.with_suffix('.pt.tmp')
    index = 2
    while candidate.exists():
        candidate = target.with_name(f'{target.name}.tmp.{index}')
        index += 1
    return candidate


def save_epoch(folder, epoch, payload):
    import torch
    folder = Path(folder) / 'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'epoch_{epoch:06d}.pt'
    if target.exists():
        raise FileExistsError('Refusing to overwrite checkpoint: ' + str(target))
    temporary = _unique_temp(target)
    # A prior interrupted write is preserved; use another temporary filename.
    with temporary.open('xb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.rename(target)
    return target


def epoch_checkpoints(folder):
    root = Path(folder)
    ckpt_dir = root / 'checkpoints' if (root / 'checkpoints').is_dir() else root
    if not ckpt_dir.is_dir():
        return []
    items = []
    for path in ckpt_dir.iterdir():
        if path.is_file() and path.name.startswith('epoch_') and path.name.endswith('.pt'):
            stem = path.stem[len('epoch_'):]
            if stem.isdigit():
                items.append((int(stem), path))
    return [p for _, p in sorted(items, key=lambda pair: pair[0])]


def latest_checkpoint(path_or_dir):
    target = Path(path_or_dir)
    if target.is_file():
        return target
    ckpts = epoch_checkpoints(target)
    return ckpts[-1] if ckpts else None


def prune_checkpoints(folder, keep):
    if not keep or keep < 1:
        return
    for old in epoch_checkpoints(folder)[:-keep]:
        old.unlink(missing_ok=True)


def load_checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def load_state(model, state):
    """Materialize upstream's parameter alias before loading a trained TMLP."""
    import torch
    if 'preference' in state and 'preference' not in dict(model.named_parameters(remove_duplicate=False)):
        model.eval()
        with torch.no_grad():
            model.forward()
    model.load_state_dict(state)
