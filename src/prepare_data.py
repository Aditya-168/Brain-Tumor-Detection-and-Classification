"""Merge explicitly supplied class folders, deduplicate and split without modifying sources."""
import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path
from PIL import Image

CLASSES = ('glioma', 'meningioma', 'notumor', 'pituitary')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def prepare(sources, output, seed=42):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing data is never overwritten.')
    groups = {c: [] for c in CLASSES}
    seen = {}
    duplicate_count = 0
    for source, roots in sources.items():
        if source not in {'kaggle', 'brisc', 'mendeley'}:
            raise ValueError('Unrecognized source label.')
        if not roots:
            raise ValueError('Provide at least one input directory for each source.')
        for root in roots:
            root = Path(root).resolve()
            if not root.is_dir():
                raise FileNotFoundError(root)
            if root == output or root in output.parents:
                raise ValueError('Output must be outside the input folders.')
            found = set()
            for folder in sorted(root.iterdir()):
                cls = folder.name.lower().replace('_', '').replace(' ', '').replace('-', '')
                if folder.is_symlink() or not folder.is_dir() or cls not in CLASSES:
                    continue
                found.add(cls)
                for path in sorted(folder.rglob('*')):
                    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                        continue
                    with Image.open(path) as image:
                        image.verify()
                    digest = hashlib.md5(path.read_bytes()).hexdigest()
                    if digest in seen:
                        if seen[digest] != cls:
                            raise ValueError('Byte-identical images have conflicting labels; resolve before training.')
                        duplicate_count += 1
                        continue
                    seen[digest] = cls
                    groups[cls].append((source, path, digest))
            if not found:
                raise ValueError('No recognized class folders in the supplied source root.')
    if any(len(items) < 10 for items in groups.values()):
        raise ValueError('At least 10 distinct images per class are required for this split.')
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    rows = []
    for cls, items in groups.items():
        rng.shuffle(items)
        n = len(items)
        for split, subset in [('train', items[:int(.8*n)]), ('val', items[int(.8*n):int(.9*n)]), ('test', items[int(.9*n):])]:
            dst = output / split / cls
            dst.mkdir(parents=True)
            for source, path, digest in subset:
                name = f'{source}_{digest}{path.suffix.lower()}'
                shutil.copyfile(path, dst / name)
                rows.append((split, cls, source, name))
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle); writer.writerow(['split','class','source','filename']); writer.writerows(rows)
    print(f'Prepared {len(rows)} unique images; {duplicate_count} byte-identical duplicates skipped.')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('kaggle','brisc','mendeley'):
        p.add_argument('--'+name, nargs='+', required=True, help='Class-folder roots (e.g. source train and test folders)')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    prepare({name:getattr(args,name) for name in ('kaggle','brisc','mendeley')}, args.output)


if __name__ == '__main__':
    main()
