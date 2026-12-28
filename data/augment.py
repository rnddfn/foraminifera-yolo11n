# augmentasi
from __future__ import annotations

from collections import Counter
import inspect
from pathlib import Path
import random
from typing import Protocol

import albumentations as A
import cv2
import numpy as np

MINORITY_THRESHOLD = 250
VERY_RARE_THRESHOLD = 150
EXTREME_RARE_THRESHOLD = 80
COPY_PASTE_TARGET_PER_CLASS = 160
BRIGHTNESS_LIMIT = 0.1
JPEG_QUALITY = 95

# simetri d4
_DIHEDRAL_OPS: tuple[tuple[str, ...], ...] = (
    ('hflip',),
    ('vflip',),
    ('hflip', 'vflip'),
    ('transpose',),
    ('transpose', 'vflip'),
    ('transpose', 'hflip'),
    ('transpose', 'hflip', 'vflip'),
)


class _SampleLike(Protocol):
    stem: str
    ext: str
    boxes: np.ndarray


def format_labels(boxes: np.ndarray) -> str:
    return '\n'.join(f'{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}' for b in boxes)


def _build_aug_pipeline(op_names: tuple[str, ...], copy_seed: int) -> A.Compose:
    op_map = {
        'transpose': lambda: A.Transpose(p=1.0),
        'hflip': lambda: A.HorizontalFlip(p=1.0),
        'vflip': lambda: A.VerticalFlip(p=1.0),
    }
    transforms = [op_map[name]() for name in op_names]
    transforms.append(
        A.RandomBrightnessContrast(brightness_limit=BRIGHTNESS_LIMIT, contrast_limit=0.0, p=1.0)
    )

    bbox_kwargs: dict[str, object] = {'format': 'yolo', 'label_fields': ['labels']}
    bbox_sig = inspect.signature(A.BboxParams.__init__).parameters
    if 'clip' in bbox_sig:
        bbox_kwargs['clip'] = True
    if 'min_visibility' in bbox_sig:
        bbox_kwargs['min_visibility'] = 0.0

    compose_kwargs: dict[str, object] = {'bbox_params': A.BboxParams(**bbox_kwargs)}
    if int(A.__version__.split('.')[0]) >= 2:
        compose_kwargs['seed'] = copy_seed
    return A.Compose(transforms, **compose_kwargs)


def _copies_for_rarest(rarest_count: int, aug_mode: str) -> int:
    if aug_mode == 'aggressive':
        if rarest_count < EXTREME_RARE_THRESHOLD:
            return len(_DIHEDRAL_OPS)
        if rarest_count < VERY_RARE_THRESHOLD:
            return 3
        if rarest_count < MINORITY_THRESHOLD:
            return 1
        return 0
    if aug_mode == 'standard':
        return 2 if rarest_count < VERY_RARE_THRESHOLD else (1 if rarest_count < MINORITY_THRESHOLD else 0)
    raise ValueError(f"aug_mode tidak valid: {aug_mode!r}. Pilih 'standard' atau 'aggressive'.")


def _apply_random_d4_crop(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    k = rng.randrange(4)
    out = np.rot90(crop, k)
    if rng.random() < 0.5:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


def _boxes_overlap_px(
    box: tuple[int, int, int, int],
    existing: list[tuple[int, int, int, int]],
    margin: int = 4,
) -> bool:
    x1, y1, x2, y2 = box
    for ex1, ey1, ex2, ey2 in existing:
        if not (x2 + margin <= ex1 or x1 - margin >= ex2 or y2 + margin <= ey1 or y1 - margin >= ey2):
            return True
    return False


def _feathered_paste(host: np.ndarray, crop: np.ndarray, x1: int, y1: int) -> None:
    ch, cw = crop.shape[:2]
    border = min(3, max(1, min(ch, cw) // 8))
    alpha = np.ones((ch, cw), dtype=np.float32)
    if border >= 1:
        ramp = np.linspace(0.25, 1.0, border, dtype=np.float32)
        alpha[:border, :] *= ramp[:, None]
        alpha[-border:, :] *= ramp[::-1, None]
        alpha[:, :border] *= ramp[None, :]
        alpha[:, -border:] *= ramp[None, ::-1]
    alpha3 = alpha[:, :, None]
    roi = host[y1 : y1 + ch, x1 : x1 + cw].astype(np.float32)
    blended = alpha3 * crop.astype(np.float32) + (1.0 - alpha3) * roi
    host[y1 : y1 + ch, x1 : x1 + cw] = np.clip(blended, 0, 255).astype(np.uint8)


# copy-paste
def _offline_rare_copy_paste(
    train_samples: list[_SampleLike],
    train_dir: Path,
    class_counts: Counter,
    rng: random.Random,
) -> tuple[int, int]:
    rare_classes = sorted(c for c, cnt in class_counts.items() if 0 < cnt < EXTREME_RARE_THRESHOLD)
    if not rare_classes or not train_samples:
        return 0, 0

    crop_bank: dict[int, list[np.ndarray]] = {c: [] for c in rare_classes}
    for sample in train_samples:
        if len(sample.boxes) == 0:
            continue
        present_rare = [b for b in sample.boxes if int(b[0]) in crop_bank]
        if not present_rare:
            continue
        img_path = train_dir / 'images' / f'{sample.stem}{sample.ext}'
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for b in present_rare:
            cls_id = int(b[0])
            cx, cy, bw, bh = b[1:]
            x1 = max(0, int(round((cx - bw / 2.0) * w)))
            y1 = max(0, int(round((cy - bh / 2.0) * h)))
            x2 = min(w, int(round((cx + bw / 2.0) * w)))
            y2 = min(h, int(round((cy + bh / 2.0) * h)))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                crop_bank[cls_id].append(img[y1:y2, x1:x2].copy())

    active_rare = [c for c in rare_classes if crop_bank[c]]
    if not active_rare:
        return 0, 0

    paste_queue: list[int] = []
    for c in active_rare:
        paste_queue.extend([c] * COPY_PASTE_TARGET_PER_CLASS)
    rng.shuffle(paste_queue)

    added_imgs = added_objs = 0
    synth_idx = 0
    pos = 0
    while pos < len(paste_queue):
        batch_cls = paste_queue[pos : pos + rng.randint(2, 3)]
        pos += len(batch_cls)

        host_sample = rng.choice(train_samples)
        host_path = train_dir / 'images' / f'{host_sample.stem}{host_sample.ext}'
        host_img = cv2.imread(str(host_path))
        if host_img is None:
            continue
        h, w = host_img.shape[:2]

        existing_px: list[tuple[int, int, int, int]] = []
        new_boxes: list[list[float]] = host_sample.boxes.tolist() if len(host_sample.boxes) else []
        for b in new_boxes:
            cx, cy, bw, bh = b[1:]
            existing_px.append((
                int(round((cx - bw / 2.0) * w)),
                int(round((cy - bh / 2.0) * h)),
                int(round((cx + bw / 2.0) * w)),
                int(round((cy + bh / 2.0) * h)),
            ))

        pasted_here = 0
        for cls_id in batch_cls:
            crop = _apply_random_d4_crop(rng.choice(crop_bank[cls_id]), rng)
            ch, cw = crop.shape[:2]
            if ch >= h - 4 or cw >= w - 4:
                continue
            for _ in range(30):
                px = rng.randint(2, w - cw - 2)
                py = rng.randint(2, h - ch - 2)
                cand = (px, py, px + cw, py + ch)
                if not _boxes_overlap_px(cand, existing_px):
                    _feathered_paste(host_img, crop, px, py)
                    existing_px.append(cand)
                    new_boxes.append([
                        float(cls_id),
                        (px + cw / 2.0) / w,
                        (py + ch / 2.0) / h,
                        cw / w,
                        ch / h,
                    ])
                    pasted_here += 1
                    break

        if pasted_here > 0:
            synth_idx += 1
            out_stem = f'{host_sample.stem}__cp{synth_idx}'
            cv2.imwrite(
                str(train_dir / 'images' / f'{out_stem}.jpg'),
                host_img,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            arr_boxes = np.asarray(new_boxes, dtype=float).reshape(-1, 5)
            (train_dir / 'labels' / f'{out_stem}.txt').write_text(format_labels(arr_boxes), encoding='utf-8')
            added_imgs += 1
            added_objs += len(arr_boxes)

    return added_imgs, added_objs


# augmentasi train
def augment_train(
    train_samples: list[_SampleLike],
    train_dir: Path,
    seed: int = 42,
    aug_mode: str = 'standard',
) -> tuple[int, int, Counter]:
    print(f'Albumentations versi: {A.__version__} (aug_mode={aug_mode})')
    is_v1 = int(A.__version__.split('.')[0]) < 2
    class_counts = Counter(int(b[0]) for s in train_samples for b in s.boxes)
    rng = random.Random(seed)
    added_imgs = added_objs = 0

    for sample_idx, sample in enumerate(train_samples):
        if len(sample.boxes) == 0:
            continue
        rarest = min(class_counts[int(c)] for c in sample.boxes[:, 0])
        copies = _copies_for_rarest(rarest, aug_mode)
        if copies == 0:
            continue

        img_path = train_dir / 'images' / f'{sample.stem}{sample.ext}'
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f'Gagal membaca gambar: {img_path}')

        bboxes = np.clip(np.round(sample.boxes[:, 1:], 6), 0.0, 1.0).tolist()
        labels = sample.boxes[:, 0].astype(int).tolist()

        for copy_idx, op_names in enumerate(rng.sample(_DIHEDRAL_OPS, copies), 1):
            copy_seed = seed * 1_000_003 + sample_idx * 17 + copy_idx
            if is_v1:
                random.seed(copy_seed)
                np.random.seed(copy_seed)

            pipeline = _build_aug_pipeline(op_names, copy_seed)
            aug = pipeline(image=img, bboxes=bboxes, labels=labels)
            valid_boxes = [
                [cls, float(cx), float(cy), float(w), float(h)]
                for cls, (cx, cy, w, h) in zip(aug['labels'], aug['bboxes'])
                if w > 0.0 and h > 0.0
            ]
            aug_boxes = np.asarray(valid_boxes, dtype=float).reshape(-1, 5)
            aug_stem = f'{sample.stem}__aug{copy_idx}'

            cv2.imwrite(
                str(train_dir / 'images' / f'{aug_stem}.jpg'),
                aug['image'],
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            (train_dir / 'labels' / f'{aug_stem}.txt').write_text(format_labels(aug_boxes), encoding='utf-8')
            added_imgs += 1
            added_objs += len(aug_boxes)

    if aug_mode == 'aggressive':
        cp_imgs, cp_objs = _offline_rare_copy_paste(train_samples, train_dir, class_counts, rng)
        print(f'Offline rare-class Copy-Paste (<{EXTREME_RARE_THRESHOLD} objek): +{cp_imgs} gambar, +{cp_objs} total objek')
        added_imgs += cp_imgs
        added_objs += cp_objs

    return added_imgs, added_objs, class_counts
