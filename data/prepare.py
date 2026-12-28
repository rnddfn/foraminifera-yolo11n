# persiapan data
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import zipfile

import numpy as np
import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.augment import augment_train, format_labels

# konfigurasi
SELECTED_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 14, 15, 17, 20, 25, 28,
    30, 35, 36, 41, 42, 43, 47, 48, 49, 51, 52, 53, 55, 59,
]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}

SPLIT_TARGETS = {'train': 0.70, 'val': 0.18, 'test': 0.12}
MIN_OBJECTS_WARN = 5
MIN_TRAIN_CLASS_RATIO = 0.35
SPLIT_TRIALS = 20000

W_IMG, W_CLASS, W_FAMILY, W_MIN = 1.0, 1.0, 0.5, 1.0

PINNED_TRAIN_GROUPS = {'misc'}

_MISC_CODES = {
    'ammonia', 'b-marginata', 'b-pseudopunctata', 'b-skagerrakensis', 'c-laevigata',
    'e-albiumbilicatum', 'e-excavatum', 'e-scaber', 'h-balthica', 'n-labradorica',
    'n-sp-t1', 'n-turgida', 's-fusiformis', 't-earlandi', 'okanda-ytprov-ss',
}
_DI_CODES = {
    'd032lpi-100um', 'di27lpi', 'di30lpi-100um', 'di37lp-100um', 'di37lp-lp-100um-elphidium-sp',
}
_FAMILY_PREFIXES = (
    ('gc-', 'gc'), ('hc-', 'hc'), ('if20-', 'if20'), ('sf20', 'sf20'),
    ('i02', 'i02'), ('d032lpi', 'di'), ('di27', 'di'), ('di30', 'di'), ('di37', 'di'),
)
_GROUP_PREFIXES = (('i02', 'i02'), ('gc-', 'gc-2021'), ('hc-', 'hc-2021'), ('sf20-ref', 'sf20-ref'))


@dataclass(frozen=True)
class Sample:
    entry: str
    stem: str
    ext: str
    group: str
    boxes: np.ndarray


def class_counts(items: list[Sample], num_classes: int = len(SELECTED_IDS)) -> np.ndarray:
    cls_cols = [s.boxes[:, 0] for s in items if len(s.boxes)]
    if not cls_cols:
        return np.zeros(num_classes, dtype=int)
    return np.bincount(np.concatenate(cls_cols).astype(int), minlength=num_classes)


def base_name(stem: str) -> str:
    name = PurePosixPath(stem).name.lower().split('.rf.', 1)[0]
    return re.sub(r'(?:[._](?:jpg|jpeg|png))+$', '', name)


def group_family(group: str) -> str:
    if re.match(r'^g\d{3}', group):
        return 'g'
    for prefix, family in _FAMILY_PREFIXES:
        if group.startswith(prefix):
            return family
    return group


# pengelompokan slide
def extract_group(filename: str) -> str | None:
    tokens: list[str] = []
    for tok in base_name(filename).split('-'):
        if re.fullmatch(r'\d{1,3}', tok):
            break
        if tok:
            tokens.append(tok)

    code = '-'.join(tokens)
    if not code:
        return None
    if code in _MISC_CODES or code.startswith('gt06s652-'):
        return 'misc'
    if code in _DI_CODES:
        return 'di'
    for prefix, group in _GROUP_PREFIXES:
        if code.startswith(prefix):
            return group
    if m := re.match(r'^(g\d{3}|if20-\d{2})', code):
        return m.group(1)

    print(f'Pola grup belum ditangani: {code}')
    return code


def extract_slide_group(filename: str) -> str | None:
    station = extract_group(filename)
    if station in (None, 'misc'):
        return station
    return re.sub(r'-\d+(?:tif)?$', '', base_name(filename)) or station


def find_dataset_zip(raw_dir: Path) -> Path:
    raw_dir = Path(raw_dir)
    if raw_dir.is_file() and raw_dir.suffix.lower() == '.zip':
        return raw_dir
    for candidate in sorted(raw_dir.glob('*.zip')):
        try:
            with zipfile.ZipFile(candidate) as zf:
                if 'data.yaml' in zf.namelist():
                    return candidate
        except zipfile.BadZipFile:
            continue
    raise FileNotFoundError(f'File ZIP dataset (berisi data.yaml) tidak ditemukan di {raw_dir}')


def label_entry_for(image_entry: str) -> str | None:
    parts = list(PurePosixPath(image_entry).parts)
    image_dirs = [i for i, part in enumerate(parts[:-1]) if part == 'images']
    if not image_dirs:
        return None
    parts[image_dirs[-1]] = 'labels'
    return str(PurePosixPath(*parts).with_suffix('.txt'))


# konversi anotasi
def parse_labels(label_text: str, id_map: dict[int, int], source: str = '') -> np.ndarray:
    boxes = []
    for line_no, line in enumerate(label_text.splitlines(), 1):
        vals = [float(x) for x in line.split()]
        if not vals or int(vals[0]) not in id_map:
            continue

        if len(vals) == 5:
            cx, cy, w, h = vals[1:]
            lo = np.clip([cx - w / 2, cy - h / 2], 0.0, 1.0)
            hi = np.clip([cx + w / 2, cy + h / 2], 0.0, 1.0)
        elif len(vals) >= 7 and len(vals) % 2 == 1:
            pts = np.asarray(vals[1:], dtype=float).reshape(-1, 2).clip(0.0, 1.0)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
        else:
            loc = f'{source}:{line_no}' if source else f'baris {line_no}'
            raise ValueError(f'Format label tidak valid di {loc}: {len(vals)} nilai')

        if (hi > lo).all():
            cx, cy = (lo + hi) / 2.0
            w, h = hi - lo
            boxes.append([id_map[int(vals[0])], float(cx), float(cy), float(w), float(h)])

    return np.asarray(boxes, dtype=float).reshape(-1, 5)


# split data
def _split_cost(
    split_imgs: np.ndarray,
    total_imgs: float,
    split_cls: np.ndarray,
    cls_totals: np.ndarray,
    split_fam: np.ndarray,
    fam_totals: np.ndarray,
    fam_weights: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, float, float, float]:
    img_term = float(np.abs(split_imgs / total_imgs - targets).sum())
    cls_dist = split_cls / cls_totals
    class_term = float(np.abs(cls_dist - targets[:, None]).sum(axis=0).mean())
    fam_l1 = np.abs(split_fam / fam_totals - targets[:, None]).sum(axis=0)
    family_term = float(np.dot(fam_weights, fam_l1))
    eval_cls = split_cls[1:]
    train_starved = float(0.25 * (cls_dist[0] < MIN_TRAIN_CLASS_RATIO).sum())
    min_term = (
        float(0.10 * (eval_cls == 0).sum() + 0.05 * ((eval_cls > 0) & (eval_cls < MIN_OBJECTS_WARN)).sum())
        + train_starved
    )
    return img_term, class_term, family_term, min_term


def split_by_group(
    samples: list[Sample],
    seed: int = 42,
    trials: int = SPLIT_TRIALS,
) -> dict[str, list[Sample]]:
    targets = np.array(list(SPLIT_TARGETS.values()), dtype=float)
    train_cutoff, val_cutoff = float(targets[0]), float(targets[0] + targets[1])

    pinned = [s for s in samples if s.group in PINNED_TRAIN_GROUPS]
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.group not in PINNED_TRAIN_GROUPS:
            grouped[s.group].append(s)

    free_groups = sorted(grouped)
    n_free = len(free_groups)
    g_imgs = np.array([len(grouped[g]) for g in free_groups], dtype=float)
    g_cls = (
        np.vstack([class_counts(grouped[g]) for g in free_groups]).astype(float)
        if n_free
        else np.zeros((0, len(SELECTED_IDS)), dtype=float)
    )

    pinned_imgs = float(len(pinned))
    pinned_cls = class_counts(pinned).astype(float)
    total_imgs = float(len(samples))

    cls_totals = g_cls.sum(axis=0) + pinned_cls
    active_cls = cls_totals > 0
    if not active_cls.any():
        raise ValueError('Tidak ada objek dari kelas terpilih pada sampel.')
    g_cls = g_cls[:, active_cls]
    pinned_cls = pinned_cls[active_cls]
    cls_totals = cls_totals[active_cls]

    families = sorted({group_family(g) for g in free_groups})
    fam_to_idx = {f: i for i, f in enumerate(families)}
    g_fam = np.zeros((n_free, len(families)), dtype=float)
    for gi, g in enumerate(free_groups):
        g_fam[gi, fam_to_idx[group_family(g)]] = g_imgs[gi]
    fam_totals = g_fam.sum(axis=0)
    fam_weights = fam_totals / max(fam_totals.sum(), 1.0)

    eye3 = np.eye(3, dtype=float)
    pinned_imgs_vec = np.array([pinned_imgs, 0.0, 0.0])
    pinned_cls_mat = np.vstack([pinned_cls, np.zeros((2, len(pinned_cls)), dtype=float)])

    best: tuple[bool, float, int, tuple[float, float, float, float], np.ndarray] | None = None
    rng = np.random.default_rng(seed)
    idx_base = np.arange(n_free)

    for trial in range(trials):
        order = rng.permutation(idx_base)
        ordered_imgs = g_imgs[order]
        cum_before = np.empty(n_free, dtype=float)
        cum_before[0] = pinned_imgs
        if n_free > 1:
            cum_before[1:] = pinned_imgs + np.cumsum(ordered_imgs[:-1])
        ratios = cum_before / total_imgs

        i_va = int(np.searchsorted(ratios, train_cutoff))
        i_te = int(np.searchsorted(ratios, val_cutoff))
        if not (i_te > i_va and i_te < n_free and (i_va > 0 or pinned_imgs > 0)):
            continue

        assign = np.full(n_free, 2, dtype=int)
        assign[order[:i_va]] = 0
        assign[order[i_va:i_te]] = 1
        onehot = eye3[assign].T

        split_imgs = onehot @ g_imgs + pinned_imgs_vec
        split_cls = onehot @ g_cls + pinned_cls_mat
        split_fam = onehot @ g_fam

        terms = _split_cost(split_imgs, total_imgs, split_cls, cls_totals, split_fam, fam_totals, fam_weights, targets)
        img_term, class_term, family_term, min_term = terms
        cost = W_IMG * img_term + W_CLASS * class_term + W_FAMILY * family_term + W_MIN * min_term

        zero_train = int((split_cls[0] == 0).sum())
        score = cost + (10.0 * zero_train if zero_train else 0.0)
        key = (zero_train > 0, score)
        if best is None or key < (best[0], best[1]):
            best = (zero_train > 0, score, trial, terms, assign)

    if best is None:
        raise RuntimeError('Gagal menemukan pembagian grup yang mengisi seluruh split train/val/test.')

    used_fallback, best_cost, best_trial, (img_t, cls_t, fam_t, min_t), best_assign = best
    if used_fallback:
        print('Peringatan: tidak ditemukan split dengan seluruh kelas aktif hadir di train; memakai fallback.')
    print(
        f'Split terbaik: seed={seed}, trial={best_trial}, cost={best_cost:.4f} '
        f'(img={img_t:.4f}, class={cls_t:.4f}, family={fam_t:.4f}, min={min_t:.4f})'
    )

    split_names = ('train', 'val', 'test')
    group_to_split = {g: split_names[int(best_assign[i])] for i, g in enumerate(free_groups)}
    group_to_split.update({g: 'train' for g in PINNED_TRAIN_GROUPS})

    splits: dict[str, list[Sample]] = {'train': [], 'val': [], 'test': []}
    for s in samples:
        splits[group_to_split[s.group]].append(s)
    return splits


# deduplikasi
def _load_samples(zf: zipfile.ZipFile, id_map: dict[int, int]) -> tuple[list[str], list[Sample], dict[str, int]]:
    raw_names = yaml.safe_load(zf.read('data.yaml'))['names']
    selected_names = [raw_names[i] for i in SELECTED_IDS]
    members = set(zf.namelist())

    samples: list[Sample] = []
    seen_md5: set[str] = set()
    stats = {'skipped_no_group': 0, 'missing_labels': 0, 'duplicates': 0}

    for entry in sorted(members):
        p = PurePosixPath(entry)
        lbl = label_entry_for(entry) if p.suffix.lower() in IMAGE_EXTS else None
        if lbl is None:
            continue
        group = extract_slide_group(entry)
        if group is None:
            stats['skipped_no_group'] += 1
            continue

        img_hash = hashlib.md5(zf.read(entry)).hexdigest()
        if img_hash in seen_md5:
            stats['duplicates'] += 1
            continue
        seen_md5.add(img_hash)

        if lbl in members:
            boxes = parse_labels(zf.read(lbl).decode('utf-8'), id_map, source=lbl)
        else:
            stats['missing_labels'] += 1
            boxes = np.empty((0, 5), dtype=float)
        samples.append(Sample(entry, p.stem, p.suffix, group, boxes))

    if not samples:
        raise RuntimeError('Tidak ada gambar dengan kode grup valid di dalam ZIP dataset.')
    return selected_names, samples, stats


def _write_splits(zf: zipfile.ZipFile, splits: dict[str, list[Sample]], staging: Path) -> None:
    for split, items in splits.items():
        (staging / split / 'images').mkdir(parents=True, exist_ok=True)
        (staging / split / 'labels').mkdir(parents=True, exist_ok=True)
        seen_stems: set[str] = set()
        for s in items:
            if s.stem in seen_stems:
                raise ValueError(f'Duplikasi nama file "{s.stem}" di split {split}')
            seen_stems.add(s.stem)
            (staging / split / 'images' / f'{s.stem}{s.ext}').write_bytes(zf.read(s.entry))
            (staging / split / 'labels' / f'{s.stem}.txt').write_text(format_labels(s.boxes), encoding='utf-8')


def _print_split_table(splits: dict[str, list[Sample]], added_aug: int, added_objs: int) -> None:
    total_base = sum(len(items) for items in splits.values())
    print(f'\n{"Split":<8} {"Gambar":>8} {"Proporsi":>9} {"Objek":>8} {"Grup":>6}  Daftar Grup')
    for split, items in splits.items():
        pct = 100.0 * len(items) / total_base
        n_img = len(items) + (added_aug if split == 'train' else 0)
        n_obj = sum(len(s.boxes) for s in items) + (added_objs if split == 'train' else 0)
        grps = sorted({s.group for s in items})
        preview = ', '.join(grps[:8]) + (f', ... (+{len(grps) - 8} lainnya)' if len(grps) > 8 else '')
        print(f'{split:<8} {n_img:>8} {pct:>8.1f}% {n_obj:>8} {len(grps):>6}  {preview}')


def _print_family_table(samples: list[Sample], splits: dict[str, list[Sample]]) -> None:
    all_families = sorted({group_family(s.group) for s in samples})
    fam_per_split = {sp: Counter(group_family(s.group) for s in items) for sp, items in splits.items()}
    print('\nKomposisi famili per split (jumlah gambar sebelum augmentasi):')
    print(f'{"Famili":<10} {"Train":>7} {"Val":>7} {"Test":>7} {"Total":>7}')
    for fam in all_families:
        tr, va, te = fam_per_split['train'][fam], fam_per_split['val'][fam], fam_per_split['test'][fam]
        print(f'{fam:<10} {tr:>7} {va:>7} {te:>7} {tr + va + te:>7}')


def _print_class_coverage(selected_names: list[str], splits: dict[str, list[Sample]]) -> None:
    print(f'\nCakupan kelas per split (sebelum augmentasi, ambang peringatan < {MIN_OBJECTS_WARN} objek):')
    for split, items in splits.items():
        counts = class_counts(items)
        empty = [name for i, name in enumerate(selected_names) if counts[i] == 0]
        low = [f'{name} ({counts[i]})' for i, name in enumerate(selected_names) if 0 < counts[i] < MIN_OBJECTS_WARN]
        print(f'  {split:<5} | kosong ({len(empty)}): {empty}')
        print(f'  {"":<5} | <{MIN_OBJECTS_WARN} objek ({len(low)}): {low}')


def _print_summary(
    selected_names: list[str],
    samples: list[Sample],
    splits: dict[str, list[Sample]],
    stats: dict[str, int],
    train_counts: Counter[int] | np.ndarray,
    added_aug: int,
    added_objs: int,
    enable_offline_aug: bool,
    aug_mode: str,
) -> None:
    missing_train = [name for i, name in enumerate(selected_names) if train_counts[i] == 0]
    if missing_train:
        print(f'Peringatan: {len(missing_train)} kelas tidak muncul di train: {missing_train}')

    misc_count = sum(1 for s in samples if s.group == 'misc')
    print(f'Jumlah kelas               : {len(selected_names)}')
    print(f'Gambar tanpa grup valid    : {stats["skipped_no_group"]}')
    print(f'Gambar tanpa file label    : {stats["missing_labels"]}')
    print(f'Duplikat konten (MD5)      : {stats["duplicates"]}')
    print(f'Gambar dikunci di misc     : {misc_count} (train)')
    print(f'Augmentasi offline (train) : +{added_aug} gambar (aktif={enable_offline_aug}, mode={aug_mode})')

    _print_split_table(splits, added_aug, added_objs)
    _print_family_table(samples, splits)
    _print_class_coverage(selected_names, splits)


# pipeline utama
def prepare_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    enable_offline_aug: bool = True,
    aug_mode: str = 'standard',
) -> Path:
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    id_map = {old_id: new_id for new_id, old_id in enumerate(SELECTED_IDS)}

    zip_path = find_dataset_zip(raw_dir)
    print('Dataset ZIP:', zip_path.name)

    staging = output_dir.with_name(f'{output_dir.name}.__tmp__')
    shutil.rmtree(staging, ignore_errors=True)

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            selected_names, samples, stats = _load_samples(zf, id_map)
            splits = split_by_group(samples, seed=seed)
            _write_splits(zf, splits, staging)

        if enable_offline_aug:
            added_aug, added_objs, train_counts = augment_train(
                splits['train'], staging / 'train', seed=seed, aug_mode=aug_mode
            )
        else:
            added_aug, added_objs = 0, 0
            train_counts = class_counts(splits['train'])

        data_yaml = {
            'path': str(output_dir.resolve()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(selected_names),
            'names': selected_names,
        }
        (staging / 'data.yaml').write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding='utf-8')

        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.rename(output_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    _print_summary(selected_names, samples, splits, stats, train_counts, added_aug, added_objs, enable_offline_aug, aug_mode)
    return output_dir / 'data.yaml'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Siapkan dataset YOLO 29 spesies Foraminifera.')
    parser.add_argument('--raw-dir', type=Path, default=Path('data/dataset'), help='Folder ZIP dataset RAW atau file .zip.')
    parser.add_argument('--output-dir', type=Path, default=Path('data/prepared'), help='Folder output dataset siap training.')
    parser.add_argument('--seed', type=int, default=42, help='Seed acak deterministik.')
    parser.add_argument('--aug-mode', choices=('standard', 'aggressive'), default='standard', help='Mode augmentasi offline.')
    parser.add_argument('--no-offline-aug', action='store_true', help='Nonaktifkan augmentasi offline.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yaml_path = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        enable_offline_aug=not args.no_offline_aug,
        aug_mode=args.aug_mode,
    )
    print(f'\nDataset siap: {yaml_path}')


if __name__ == '__main__':
    main()
