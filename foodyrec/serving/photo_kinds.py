"""Label downloaded photos (dish, place, menu, person) so the demo can lead with the venue, not a reviewer.

Zero-shot with the pinned CLIP already used for features; runs offline and only affects display order.
Run once after downloading images:
  .venv-models\\Scripts\\python.exe -X utf8 -m foodyrec.serving.photo_kinds
"""
import json

from foodyrec.paths import ROOT

PROMPTS = {'dish': ['a photo of food on a table', 'a photo of a drink', 'a close-up photo of a dish'],
           'place': ['a photo of the interior of a restaurant or cafe', 'a photo of a shop front on a street'],
           'menu': ['a photo of a printed menu', 'a photo of a receipt or a poster with text'],
           'person': ['a portrait of a person', 'a selfie', 'a photo of people posing together',
                      'a person sitting at a restaurant table with food', 'a person holding a drink and smiling']}


def index_path(root=None):
    return (root or ROOT) / 'artifacts' / 'photo_kinds.json'


def load_kinds(root=None):
    path = index_path(root)
    return json.loads(path.read_text(encoding='utf-8'))['kinds'] if path.is_file() else {}


def main(batch=32):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from foodyrec.data.features import local_encoder, pinned_revisions
    name = 'openai/clip-vit-base-patch32'
    revision = pinned_revisions()[name]
    folder = local_encoder(name, revision)
    if folder is None:
        raise FileNotFoundError(f'{name} is not in data/pretrained; run.cmd features downloads it')
    model = CLIPModel.from_pretrained(folder, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(folder, local_files_only=True)
    owners = [kind for kind, texts in PROMPTS.items() for _ in texts]
    texts = processor(text=[t for ts in PROMPTS.values() for t in ts], return_tensors='pt', padding=True)
    kinds = {}
    if index_path().is_file():
        saved = json.loads(index_path().read_text(encoding='utf-8'))
        if saved['prompts'] == PROMPTS and saved['revision'] == revision:
            kinds = saved['kinds']  # only new photos need labelling
    files = [p for p in sorted((ROOT / 'data' / 'model_images').glob('*.img')) if p.name not in kinds]
    for start in range(0, len(files), batch):
        names, images = [], []
        for path in files[start:start + batch]:
            try:
                with Image.open(path) as image:
                    images.append(image.convert('RGB'))
                names.append(path.name)
            except (OSError, ValueError):
                continue
        if images:
            with torch.no_grad():
                logits = model(**texts, **processor(images=images, return_tensors='pt')).logits_per_image
            kinds.update({n: owners[int(i)] for n, i in zip(names, logits.argmax(1))})
    target = index_path()
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'model': name, 'revision': revision, 'prompts': PROMPTS, 'kinds': kinds},
                                    ensure_ascii=False, indent=1), encoding='utf-8')
    temporary.replace(target)
    print({kind: sum(k == kind for k in kinds.values()) for kind in PROMPTS}, 'new:', len(files))


if __name__ == '__main__':
    main()
