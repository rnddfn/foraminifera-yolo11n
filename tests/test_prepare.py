# pengujian unit
from __future__ import annotations

from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import augment as aug_mod
from data import prepare as pd_mod


@pytest.mark.parametrize(
    ('filename', 'expected'),
    [
        ('G118A-0-5-1-cm-1_jpg.rf.abc', 'g118'),
        ('G118A-2-2-5-cm-16_JPG.rf.abc', 'g118'),
        ('G118A1-2-2-5-cm-10_jpg.rf.abc', 'g118'),
        ('G117-22A-45-46-cm-15_JPG.rf.abc', 'g117'),
        ('G115-19-4-5cm-20_jpg.rf.abc', 'g115'),
        ('G115-19B-33-35cm-1_jpg.rf.abc', 'g115'),
        ('HC-2021-1-2cm-20_JPG.rf.abc', 'hc-2021'),
        ('HC-A-2021-0-3cm-RB-30_JPG.rf.abc', 'hc-2021'),
        ('GC-C-2021-0-3cm-RB-3_JPG.rf.abc', 'gc-2021'),
        ('IF20-18A-RB-0-3-cm-28_JPG.rf.abc', 'if20-18'),
        ('SF20-REF-D-RB-0-3-cm-42_JPG.rf.abc', 'sf20-ref'),
        ('i024b-0-1cm-3_JPG.rf.abc', 'i02'),
        ('Ammonia_JPG.rf.abc', 'misc'),
        ('B-marginata_JPG.rf.abc', 'misc'),
        ('T-earlandi_JPG.rf.abc', 'misc'),
        ('okanda-ytprov-ss-1_JPG.rf.abc', 'misc'),
        ('gt06s652-n-turgida-mit-punicten_JPG.rf.abc', 'misc'),
        ('D032LPI-100um-5_JPG.rf.abc', 'di'),
        ('DI27LPI-1_JPG.rf.abc', 'di'),
        ('DI30LPI-100um-7_JPG.rf.abc', 'di'),
        ('DI37LP-100um-12_JPG.rf.abc', 'di'),
        ('DI37LP-LP-100um-Elphidium-sp-1_JPG.rf.abc', 'di'),
    ],
)
def test_extract_group_known_patterns(filename: str, expected: str):
    assert pd_mod.extract_group(filename) == expected


def test_extract_group_unknown_warns_and_empty_returns_none(capsys):
    assert pd_mod.extract_group('zzz-1-2-cm_JPG.rf.aaa') == 'zzz'
    assert 'Pola grup belum ditangani: zzz' in capsys.readouterr().out
    assert pd_mod.extract_group('12-34-cm-1_JPG.rf.aaa') is None


def test_base_name_ignores_rf_hash_and_ext():
    a = pd_mod.base_name('G117-22A-45-46-cm-15_JPG.rf.1111aaaa.jpg')
    b = pd_mod.base_name('G117-22A-45-46-cm-15_jpg.rf.9999zzzz')
    assert a == b == 'g117-22a-45-46-cm-15'


def test_split_by_group_imbalanced_groups():
    group_sizes = {
        'g113': 123,
        'g115': 697,
        'g117': 589,
        'g118': 427,
        'gc-2021': 248,
        'hc-2021': 280,
        'i02': 55,
        'if20-01': 11,
        'if20-04': 6,
        'if20-10': 112,
        'if20-12': 143,
        'if20-18': 80,
        'sf20-ref': 77,
    }
    samples: list[pd_mod.Sample] = []
    for g_idx, (grp, count) in enumerate(group_sizes.items()):
        for i in range(count):
            cls_id = (g_idx * 3 + i) % len(pd_mod.SELECTED_IDS)
            boxes = np.array([[cls_id, 0.5, 0.5, 0.2, 0.2]], dtype=float)
            samples.append(pd_mod.Sample(f'train/images/{grp}_{i}.jpg', f'{grp}_{i}', '.jpg', grp, boxes))

    splits_1 = pd_mod.split_by_group(samples, seed=42, trials=1000)
    splits_2 = pd_mod.split_by_group(samples, seed=42, trials=1000)

    split_groups = {s: {x.group for x in items} for s, items in splits_1.items()}
    assert all(len(items) > 0 for items in splits_1.values())
    assert not (split_groups['train'] & split_groups['val'])
    assert not (split_groups['train'] & split_groups['test'])
    assert not (split_groups['val'] & split_groups['test'])

    total = len(samples)
    for split, target in pd_mod.SPLIT_TARGETS.items():
        actual = len(splits_1[split]) / total
        assert abs(actual - target) <= 0.10, f'{split}: {actual:.3f} vs target {target:.2f}'

    for split in pd_mod.SPLIT_TARGETS:
        assert [s.stem for s in splits_1[split]] == [s.stem for s in splits_2[split]]


def test_split_by_group_pins_misc_to_train_and_protects_exclusive_class():
    samples: list[pd_mod.Sample] = []
    for i in range(5):
        boxes = np.array([[i % 5, 0.5, 0.5, 0.2, 0.2]], dtype=float)
        samples.append(pd_mod.Sample(f'train/images/misc_{i}.jpg', f'misc_{i}', '.jpg', 'misc', boxes))

    for i in range(40):
        boxes = np.array([[28, 0.5, 0.5, 0.2, 0.2], [i % 20, 0.3, 0.3, 0.1, 0.1]], dtype=float)
        samples.append(pd_mod.Sample(f'train/images/g113_{i}.jpg', f'g113_{i}', '.jpg', 'g113', boxes))

    other_groups = {'g115': 60, 'g117': 50, 'g118': 40, 'gc-2021': 35, 'hc-2021': 35, 'if20-10': 25, 'di': 20}
    for grp, cnt in other_groups.items():
        for i in range(cnt):
            boxes = np.array([[i % 20, 0.5, 0.5, 0.2, 0.2]], dtype=float)
            samples.append(pd_mod.Sample(f'train/images/{grp}_{i}.jpg', f'{grp}_{i}', '.jpg', grp, boxes))

    splits = pd_mod.split_by_group(samples, seed=42, trials=2000)

    assert 'misc' in {s.group for s in splits['train']}
    assert 'misc' not in {s.group for s in splits['val']}
    assert 'misc' not in {s.group for s in splits['test']}

    train_classes = {int(b[0]) for s in splits['train'] for b in s.boxes}
    assert 28 in train_classes


def _make_rect_sample(train_dir: Path) -> tuple[pd_mod.Sample, tuple[int, int, int, int]]:
    (train_dir / 'images').mkdir(parents=True, exist_ok=True)
    (train_dir / 'labels').mkdir(parents=True, exist_ok=True)
    h, w = 120, 160
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    x1, y1, x2, y2 = 18, 12, 66, 44
    img[y1:y2, x1:x2] = 220

    stem = 'rect_sample'
    cv2.imwrite(str(train_dir / 'images' / f'{stem}.png'), img)
    cx, cy = (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h)
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    boxes = np.array([[0, cx, cy, bw, bh]], dtype=float)
    return pd_mod.Sample(f'train/images/{stem}.png', stem, '.png', 'g113', boxes), (x1, y1, x2, y2)


def test_augment_train_bbox_alignment_and_distinct_copies(tmp_path: Path):
    train_dir = tmp_path / 'train'
    sample, (ox1, oy1, ox2, oy2) = _make_rect_sample(train_dir)

    added_imgs, added_objs, _ = aug_mod.augment_train([sample], train_dir, seed=42)
    assert added_imgs == 2
    assert added_objs == 2

    orig_norm_box = (ox1 / 160, oy1 / 120, ox2 / 160, oy2 / 120)
    aug_geom_signatures = []

    for copy_idx in (1, 2):
        aug_img = cv2.imread(str(train_dir / 'images' / f'{sample.stem}__aug{copy_idx}.jpg'))
        aug_lbl = (train_dir / 'labels' / f'{sample.stem}__aug{copy_idx}.txt').read_text(encoding='utf-8').strip()
        assert aug_img is not None
        cls_id, cx, cy, bw, bh = [float(v) for v in aug_lbl.split()]
        assert cls_id == 0
        assert all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh))

        gray = aug_img.mean(axis=2)
        ys, xs = np.where(gray > 120)
        assert len(xs) > 0 and len(ys) > 0
        ah, aw = aug_img.shape[:2]

        pred_x1, pred_x2 = (cx - bw / 2) * aw, (cx + bw / 2) * aw
        pred_y1, pred_y2 = (cy - bh / 2) * ah, (cy + bh / 2) * ah

        assert abs(pred_x1 - xs.min()) <= 2.0
        assert abs(pred_x2 - (xs.max() + 1)) <= 2.0
        assert abs(pred_y1 - ys.min()) <= 2.0
        assert abs(pred_y2 - (ys.max() + 1)) <= 2.0

        sig = (ah, aw, round(cx, 2), round(cy, 2), round(bw, 2), round(bh, 2))
        aug_geom_signatures.append(sig)
        assert sig != (
            120,
            160,
            round((orig_norm_box[0] + orig_norm_box[2]) / 2, 2),
            round((orig_norm_box[1] + orig_norm_box[3]) / 2, 2),
            round(orig_norm_box[2] - orig_norm_box[0], 2),
            round(orig_norm_box[3] - orig_norm_box[1], 2),
        )

    assert aug_geom_signatures[0] != aug_geom_signatures[1]


def test_augment_train_reproducible_bytes(tmp_path: Path):
    dir_a, dir_b = tmp_path / 'run_a', tmp_path / 'run_b'
    sample_a, _ = _make_rect_sample(dir_a)
    sample_b, _ = _make_rect_sample(dir_b)

    aug_mod.augment_train([sample_a], dir_a, seed=123)
    aug_mod.augment_train([sample_b], dir_b, seed=123)

    for copy_idx in (1, 2):
        assert (dir_a / 'images' / f'{sample_a.stem}__aug{copy_idx}.jpg').read_bytes() == (
            dir_b / 'images' / f'{sample_b.stem}__aug{copy_idx}.jpg'
        ).read_bytes()
        assert (dir_a / 'labels' / f'{sample_a.stem}__aug{copy_idx}.txt').read_bytes() == (
            dir_b / 'labels' / f'{sample_b.stem}__aug{copy_idx}.txt'
        ).read_bytes()


def test_selected_ids_has_29_author_species():
    assert len(pd_mod.SELECTED_IDS) == 29
    assert len(set(pd_mod.SELECTED_IDS)) == 29
    assert 31 not in pd_mod.SELECTED_IDS
    assert 26 not in pd_mod.SELECTED_IDS
    for required in (10, 35, 52, 59):
        assert required in pd_mod.SELECTED_IDS


def test_prepare_dataset_md5_dedup_and_toggle_aug(tmp_path: Path):
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    zip_path = raw_dir / 'raw.zip'

    names = [f'sp_{i}' for i in range(60)]
    groups = ['g113', 'g115', 'g117', 'g118', 'gc-2021', 'hc-2021', 'if20-10', 'if20-12', 'if20-18', 'sf20-ref']

    def _encode_img(val: int) -> bytes:
        arr = np.full((64, 64, 3), val, dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', arr)
        assert ok
        return buf.tobytes()

    with zipfile.ZipFile(zip_path, 'w') as zf:
        zf.writestr('data.yaml', yaml.safe_dump({'names': names}))
        zf.writestr('train/images/G115-19-0-1cm-0_jpg.rf.aaaa1111.jpg', _encode_img(30))
        zf.writestr('train/labels/G115-19-0-1cm-0_jpg.rf.aaaa1111.txt', '1 0.5 0.5 0.2 0.2\n')
        zf.writestr('train/images/G115-19-0-1cm-0_jpg.rf.bbbb2222.jpg', _encode_img(210))
        zf.writestr('train/labels/G115-19-0-1cm-0_jpg.rf.bbbb2222.txt', '1 0.4 0.4 0.2 0.2\n')
        zf.writestr('valid/images/G115-19-0-1cm-0_jpg.rf.cccc3333.jpg', _encode_img(30))
        zf.writestr('valid/labels/G115-19-0-1cm-0_jpg.rf.cccc3333.txt', '1 0.5 0.5 0.2 0.2\n')

        for gi, grp in enumerate(groups):
            for k in range(2):
                stem = f'{grp.upper()}-0-1cm-{k + 5}_jpg.rf.{gi:02d}{k:02d}'
                zf.writestr(f'train/images/{stem}.jpg', _encode_img(40 + gi * 17 + k * 7))
                cls_raw = pd_mod.SELECTED_IDS[(gi + k) % 3]
                zf.writestr(f'train/labels/{stem}.txt', f'{cls_raw} 0.5 0.5 0.2 0.2\n')

    out_no_aug = tmp_path / 'out_no_aug'
    yaml_path = pd_mod.prepare_dataset(raw_dir, out_no_aug, seed=42, enable_offline_aug=False)
    cfg = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    assert cfg['nc'] == 29

    all_imgs = list(out_no_aug.glob('*/images/*'))
    assert len(all_imgs) == 22
    assert not any('__aug' in p.stem for p in all_imgs)

    out_with_aug = tmp_path / 'out_with_aug'
    pd_mod.prepare_dataset(raw_dir, out_with_aug, seed=42, enable_offline_aug=True)
    aug_imgs = list((out_with_aug / 'train' / 'images').glob('*__aug*.jpg'))
    assert len(aug_imgs) > 0


def test_extract_slide_group_and_family():
    assert pd_mod.extract_slide_group('G115-19-0-1cm-16_jpg.rf.abc.jpg') == 'g115-19-0-1cm'
    assert pd_mod.extract_slide_group('SF20-REF-D-RB-0-3-cm-10_JPG.rf.xyz.jpg') == 'sf20-ref-d-rb-0-3-cm'
    assert pd_mod.extract_slide_group('IF20-12B-RB-0-3-cm-4_JPG.rf.xyz.jpg') == 'if20-12b-rb-0-3-cm'
    assert pd_mod.extract_slide_group('Ammonia-0_JPG.rf.xyz.jpg') == 'misc'
    assert pd_mod.group_family('g115-19-0-1cm') == 'g'
    assert pd_mod.group_family('sf20-ref-d-rb-0-3-cm') == 'sf20'
    assert pd_mod.group_family('d032lpi-100um') == 'di'


def test_aggressive_aug_3tier_d4_and_copy_paste(tmp_path: Path):
    train_dir = tmp_path / 'train'
    (train_dir / 'images').mkdir(parents=True)
    (train_dir / 'labels').mkdir(parents=True)

    samples = []
    for i in range(4):
        stem = f'slide_{i}'
        img = np.full((256, 256, 3), 40 + i * 30, dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (60, 60), (200, 180, 160), -1)
        cv2.imwrite(str(train_dir / 'images' / f'{stem}.jpg'), img)
        boxes = np.array([[0, 0.16, 0.16, 0.16, 0.16]], dtype=float)
        (train_dir / 'labels' / f'{stem}.txt').write_text(aug_mod.format_labels(boxes), encoding='utf-8')
        samples.append(pd_mod.Sample(f'train/images/{stem}.jpg', stem, '.jpg', 'g1', boxes))

    added_imgs, added_objs, _ = aug_mod.augment_train(samples, train_dir, seed=42, aug_mode='aggressive')
    d4_imgs = list((train_dir / 'images').glob('*__aug*.jpg'))
    cp_imgs = list((train_dir / 'images').glob('*__cp*.jpg'))
    assert len(d4_imgs) == 4 * 7
    assert len(cp_imgs) > 0
    assert added_imgs == len(d4_imgs) + len(cp_imgs)
    assert added_objs > len(d4_imgs)

    for lbl_path in (train_dir / 'labels').glob('*__cp*.txt'):
        lines = [ln.strip() for ln in lbl_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
        assert len(lines) >= 2
        for ln in lines:
            cls_id, cx, cy, w, h = [float(x) for x in ln.split()]
            assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
            assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0


