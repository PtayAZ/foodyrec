"""Download train-linked images and cache frozen Vietnamese text/image features.

Works for any dataset scope. Encoders are resolved offline first (pinned revisions in
config/encoders.json and the local data/pretrained folders); the Hugging Face API is
contacted only when a pinned encoder is missing locally and --offline is not set.

Missing images: --missing-images fail (default, strict, BM3/TMLP-ready) stops; with
--missing-images mask the item keeps a zero image row and image_mask=False. No image
is invented. BM3/TMLP refuse masked features; the content baseline uses text only
for those items.

Text prefix: E5 recommends 'query: ' for symmetric tasks (item-item similarity), which
is how these vectors are used, so 'query: ' remains the default. Another prefix
creates a separate feature folder; cached features are reused only if every
encoder/preprocessing setting matches.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from foodyrec.artifacts import feature_dir, relative
from foodyrec.paths import CODE_ROOT, ROOT
from foodyrec.data.locked import load_locked
from foodyrec.data.prepare import digest
from foodyrec.scope import add_scope_arguments, scope_from_args

TEXT_MODEL = 'intfloat/multilingual-e5-small'
IMAGE_MODEL = 'openai/clip-vit-base-patch32'
DEFAULT_TEXT_PREFIX = 'query: '
ENCODER_FILES = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'sentencepiece.bpe.model', 'vocab.json', 'merges.txt', 'preprocessor_config.json']


def pinned_revisions():
    for base in (ROOT, CODE_ROOT):
        path = base / 'config' / 'encoders.json'
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))['revisions']
    return {}


def local_encoder(model, revision):
    """Existing local snapshot for a pinned revision, or None."""
    folder = ROOT / 'data/pretrained' / (model.replace('/', '--') + '_' + revision[:12])
    has_weights = (folder / 'model.safetensors').is_file() or (folder / 'pytorch_model.bin').is_file()
    return folder if (folder / 'config.json').is_file() and has_weights else None


def encoder_files(model, offline=False):
    """Use ordinary local files: no Windows symlink/admin privilege required. Network only if missing."""
    revision = pinned_revisions().get(model)
    if revision:
        folder = local_encoder(model, revision)
        if folder:
            return folder, revision
    if offline:
        raise FileNotFoundError(f'Encoder {model} (revision {revision}) is not in data/pretrained and --offline was given')
    from huggingface_hub import model_info, snapshot_download
    info = model_info(model, revision=revision) if revision else model_info(model)
    names = {f.rfilename for f in info.siblings}
    weight = 'model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin'
    wanted = [n for n in names if n in ENCODER_FILES + [weight]]
    local = ROOT / 'data/pretrained' / (model.replace('/', '--')+'_'+info.sha[:12])
    snapshot_download(model, revision=info.sha, allow_patterns=wanted, local_dir=local, max_workers=1)
    return local, info.sha


def feature_config(args):
    """Settings that change feature values; cached features must match all of them."""
    return {'text_model': TEXT_MODEL, 'image_model': IMAGE_MODEL, 'text_prefix': args.text_prefix,
            'text_pooling': 'attention-mask mean then L2', 'image_pooling': 'L2 each image, mean per item, L2',
            'max_text_tokens': 256, 'images_per_item_requested': args.images_per_item,
            'missing_image_policy': args.missing_images}


def check_cache_compatible(old, wanted):
    """Historical manifests lack some keys; their documented defaults are filled in."""
    legacy_defaults = {'max_text_tokens': 256, 'missing_image_policy': 'fail'}
    for key, value in wanted.items():
        recorded = old.get(key, legacy_defaults.get(key))
        if recorded != value:
            raise ValueError(f'Cached features differ in {key}: cached={recorded!r}, requested={value!r}. '
                             'Use another --text-prefix/--images-per-item folder; cached features are not reused across settings.')


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    # Windows file watchers may briefly hold the existing checkpoint open.
    for attempt in range(8):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.1 * 2**attempt, .8))


def decode(body):
    from PIL import Image
    with Image.open(BytesIO(body)) as im:
        im.verify()
    with Image.open(BytesIO(body)) as im:
        im.load()
        if min(im.size) < 32:
            raise ValueError('Image too small')
        return list(im.size)


def download_images(folder, maps, candidates, args, manifest_hash):
    cache = ROOT / 'data/model_images'
    cache.mkdir(parents=True, exist_ok=True)
    path = folder / 'download_manifest.json'
    existing = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if existing and existing['dataset_manifest_sha256'] != manifest_hash:
        raise ValueError('Download cache belongs to another split')
    records = existing.get('images', {})
    groups = defaultdict(list)
    for row in candidates:
        groups[row['item_id']].append(row)
    result = {'dataset_manifest_sha256': manifest_hash, 'images_per_item_requested': args.images_per_item,
              'images': records, 'failed_items': []}
    last = 0
    for i, vid in enumerate(maps['items']):
        selected, hashes = [], set()
        for row in groups[i]:
            if len(selected) >= args.images_per_item:
                break
            url = row['source_url']
            if row['venue_id'] != vid:
                raise ValueError('Selected image item order mismatch')
            name = hashlib.sha256(url.encode()).hexdigest()
            stored = cache / (name+'.img')
            try:
                if stored.exists():
                    body = stored.read_bytes()
                    dims = decode(body)
                else:
                    host = urllib.parse.urlparse(url).hostname or ''
                    if not host.endswith('.img.susercontent.com'):
                        raise ValueError('Unverified image source host')
                    time.sleep(max(0, args.delay - (time.monotonic()-last)))
                    last = time.monotonic()
                    request = urllib.request.Request(url, headers={'User-Agent': 'AcademicFoodRec/0.1', 'Referer': 'https://www.foody.vn/'})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        if not (urllib.parse.urlparse(response.url).hostname or '').endswith('.img.susercontent.com'):
                            raise ValueError('Unexpected image redirect host')
                        body = response.read(32*1024*1024+1)
                    if len(body) > 32*1024*1024:
                        raise ValueError('Image exceeds 32 MB')
                    dims = decode(body)
                    temp = stored.with_suffix('.tmp'); temp.write_bytes(body); temp.replace(stored)
                sha = hashlib.sha256(body).hexdigest()
                if sha in hashes:
                    continue
                hashes.add(sha)
                selected.append({'path': str(stored.relative_to(ROOT)), 'sha256': sha, 'dimensions': dims,
                                 'source_url': url, 'review_id': row['review_id'], 'venue_id': vid})
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 429):
                    save(path, result)
                    raise RuntimeError(f'Image source HTTP {exc.code}; stopped, no bypass') from exc
                print(f'Image {i}: HTTP {exc.code}; trying next eligible train image', flush=True)
            except (ValueError, OSError) as exc:
                print(f'Image {i}: {type(exc).__name__}: {exc}', flush=True)
        records[str(i)] = selected
        if not selected:
            result['failed_items'].append(i)
        save(path, result)
        if (i+1) % 25 == 0 or i+1 == len(maps['items']):
            print(f'Images {i+1}/{len(maps["items"])} items; missing={len(result["failed_items"])}', flush=True)
    if result['failed_items'] and getattr(args, 'missing_images', 'fail') == 'fail':
        raise ValueError('Missing valid images; strict BM3 preparation stops without dropping items or inventing features. '
                         'See download_manifest.json, or rerun with --missing-images mask for an explicit modality mask.')
    return records


def feature_suffix(args):
    suffix = ''
    if args.text_prefix != DEFAULT_TEXT_PREFIX:
        suffix += '_prefix' + hashlib.sha256(args.text_prefix.encode()).hexdigest()[:6]
    if args.missing_images != 'fail':
        suffix += '_masked'
    return suffix


def run(args):
    required = ['id_maps.json', 'metadata_text.jsonl', 'image_selection_train.jsonl', 'feature_reviews_train.jsonl']
    scope = scope_from_args(args)
    dataset, _, manifest_hash, tables = load_locked(scope, args.protocol, required, getattr(args, 'dataset', None))
    maps = tables['id_maps.json']
    allowed_reviews = {r['review_id']: r['venue_id'] for r in tables['feature_reviews_train.jsonl']}
    if any(allowed_reviews.get(im['review_id']) != im['venue_id'] for im in tables['image_selection_train.jsonl']):
        raise ValueError('Image selection includes non-train review links')
    folder = feature_dir(dataset, args.images_per_item, feature_suffix(args))
    folder.mkdir(parents=True, exist_ok=True)
    ready = folder / 'feature_manifest.json'
    wanted = feature_config(args)
    if ready.exists() and not args.download_only:
        old = json.loads(ready.read_text(encoding='utf-8'))
        if old['dataset_manifest_sha256'] != manifest_hash:
            raise ValueError('Features from a different dataset')
        if old['item_order_sha256'] != digest(dataset / 'id_maps.json'):
            raise ValueError('Features use a different item order')
        check_cache_compatible(old, wanted)
        revisions = pinned_revisions()
        for model, revision in old.get('pretrained_revisions', {}).items():
            if revisions.get(model) and revisions[model] != revision:
                raise ValueError(f'Cached features used {model}@{revision}, pinned revision is {revisions[model]}')
        for name, sha in old['artifact_sha256'].items():
            if digest(folder/name) != sha:
                raise ValueError('Feature artifact changed: '+name)
        print('Reused frozen features: '+str(folder), flush=True)
        return folder
    records = download_images(folder, maps, tables['image_selection_train.jsonl'], args, manifest_hash)
    if args.download_only:
        print('Downloaded eligible images: '+str(folder), flush=True)
        return folder
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection
    from PIL import Image
    torch.set_num_threads(args.threads)
    text_dir, text_revision = encoder_files(TEXT_MODEL, args.offline)
    image_dir, image_revision = encoder_files(IMAGE_MODEL, args.offline)
    revisions = {TEXT_MODEL:text_revision, IMAGE_MODEL:image_revision}
    texts = sorted(tables['metadata_text.jsonl'], key=lambda r:r['item_id'])
    if [r['venue_id'] for r in texts] != maps['items']:
        raise ValueError('Text item order mismatch')
    tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
    model = AutoModel.from_pretrained(text_dir, local_files_only=True).eval()
    vectors = []
    print('Encoding Vietnamese metadata with '+TEXT_MODEL, flush=True)
    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            inputs = tokenizer([args.text_prefix+r['text'] for r in texts[start:start+args.batch_size]],
                               padding=True, truncation=True, max_length=256, return_tensors='pt')
            hidden = model(**inputs).last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1)
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors.append(F.normalize(pooled, dim=1).cpu().numpy())
    text_features = np.concatenate(vectors).astype('float32')
    del model, tokenizer, vectors
    processor = CLIPImageProcessor.from_pretrained(image_dir, local_files_only=True)
    vision = CLIPVisionModelWithProjection.from_pretrained(image_dir, local_files_only=True).eval()
    image_features = []
    image_mask = np.ones(len(maps['items']), dtype=bool)
    image_dim = int(vision.config.projection_dim)
    print('Encoding images with '+IMAGE_MODEL, flush=True)
    with torch.inference_mode():
        for item in range(len(maps['items'])):
            pictures = []
            for row in records[str(item)]:
                with Image.open(ROOT/row['path']) as im:
                    pictures.append(im.convert('RGB'))
            if not pictures:
                # Explicit missing modality (only reachable with --missing-images mask): zero row + mask, no imputation.
                image_mask[item] = False
                image_features.append(np.zeros(image_dim, dtype='float32'))
                continue
            batch = processor(images=pictures, return_tensors='pt')
            output = vision(**batch).image_embeds
            output = F.normalize(F.normalize(output, dim=1).mean(0), dim=0)
            image_features.append(output.cpu().numpy())
            if (item+1)%50 == 0:
                print(f'Image embeddings {item+1}/{len(maps["items"])}', flush=True)
    image_features = np.stack(image_features).astype('float32')
    if not np.isfinite(text_features).all() or not np.isfinite(image_features).all():
        raise ValueError('Nonfinite feature values')
    np.save(folder/'text.npy', text_features, allow_pickle=False)
    np.save(folder/'image.npy', image_features, allow_pickle=False)
    np.save(folder/'image_mask.npy', image_mask, allow_pickle=False)
    feature_manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'dataset_manifest_sha256': manifest_hash,
        'dataset': relative(dataset), 'item_order_sha256': digest(dataset/'id_maps.json'),
        'pretrained_revisions': revisions, **wanted, 'encoder_frozen': True,
        'downloaded_images': sum(len(x) for x in records.values()),
        'text_shape': list(text_features.shape), 'image_shape': list(image_features.shape),
        'missing_image_items': int((~image_mask).sum()),
        'feature_sources': 'metadata snapshot and train-review-linked image selection only',
        'artifact_sha256': {name:digest(folder/name) for name in ['text.npy','image.npy','image_mask.npy','download_manifest.json']}}
    save(ready, feature_manifest)
    print(json.dumps(feature_manifest, ensure_ascii=False, indent=2), flush=True)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--dataset', type=Path, help='Explicit prepared dataset folder (older version).')
    parser.add_argument('--protocol', choices=['static','temporal'], default='static')
    parser.add_argument('--images-per-item', type=int, default=1, choices=range(1,6))
    parser.add_argument('--text-prefix', default=DEFAULT_TEXT_PREFIX, help="E5 input prefix (default 'query: ' for symmetric item-item use).")
    parser.add_argument('--missing-images', choices=['fail', 'mask'], default='fail',
                        help='fail: stop if an item has no valid image (default). mask: zero row + image_mask=False.')
    parser.add_argument('--offline', action='store_true', help='Never contact Hugging Face; require pinned local encoders.')
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--delay', type=float, default=.5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.delay < .5 or min(args.threads,args.batch_size)<1:
        parser.error('delay >=0.5; threads/batch-size >=1')
    run(args)
