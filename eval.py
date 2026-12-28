# evaluasi
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml


def _infer_imgsz(weights_path: Path, explicit_imgsz: int | None) -> int:
    if explicit_imgsz is not None:
        return explicit_imgsz
    cfg_path = weights_path.parent.parent / 'config_used.yaml'
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        imgsz = cfg.get('train', {}).get('imgsz')
        if imgsz is not None:
            print(f'Menggunakan imgsz={imgsz} (otomatis dari {cfg_path.name})')
            return int(imgsz)
    return 640


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluasi checkpoint YOLO11 pada split val atau test.')
    parser.add_argument('--weights', type=Path, required=True, help='Path checkpoint (mis. outputs/exp1/weights/best.pt).')
    parser.add_argument('--data', type=Path, default=Path('data/prepared/data.yaml'), help='Path file data.yaml.')
    parser.add_argument('--split', choices=('val', 'test'), default='val', help='Split evaluasi (val atau test).')
    parser.add_argument('--imgsz', type=int, default=None, help='Resolusi input (default: baca dari config_used.yaml).')
    parser.add_argument('--batch', type=int, default=16, help='Ukuran batch saat evaluasi.')
    parser.add_argument('--tta', action='store_true', help='Aktifkan Test-Time Augmentation (augment=True) saat evaluasi.')
    parser.add_argument('--output-dir', type=Path, default=None, help='Folder output eval (default: <exp_dir>/eval).')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f'Checkpoint tidak ditemukan: {args.weights}')
    if not args.data.exists():
        raise FileNotFoundError(f'data.yaml tidak ditemukan: {args.data}')

    imgsz = _infer_imgsz(args.weights, args.imgsz)
    eval_root = args.output_dir or (args.weights.parent.parent / 'eval')
    eval_root.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    suffix = f'{args.split}_tta' if args.tta else args.split
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=imgsz,
        batch=args.batch,
        augment=args.tta,
        project=str(eval_root.resolve()),
        name=suffix,
        exist_ok=True,
    )

    summary = {
        'weights': str(args.weights),
        'split': args.split,
        'tta': bool(args.tta),
        'imgsz': imgsz,
        'mAP50': round(float(metrics.box.map50), 6),
        'mAP50_95': round(float(metrics.box.map), 6),
        'precision': round(float(metrics.box.mp), 6),
        'recall': round(float(metrics.box.mr), 6),
        'speed_ms': {k: round(float(v), 3) for k, v in metrics.speed.items()},
    }

    summary_path = eval_root / f'metrics_{suffix}.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    per_class = sorted(
        (
            {
                'class_id': int(cid),
                'class_name': metrics.names[int(cid)],
                'ap50': round(float(ap50), 6),
                'ap50_95': round(float(ap), 6),
            }
            for cid, ap50, ap in zip(metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap)
        ),
        key=lambda row: row['ap50'],
    )

    csv_path = eval_root / f'per_class_ap50_{suffix}.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['class_id', 'class_name', 'ap50', 'ap50_95'])
        writer.writeheader()
        writer.writerows(per_class)

    tta_label = ' + TTA' if args.tta else ''
    print(f'\n=== Ringkasan Evaluasi ({args.split.upper()}{tta_label} @ {imgsz}px) ===')
    print(f"mAP50    : {summary['mAP50']:.4f}")
    print(f"mAP50-95 : {summary['mAP50_95']:.4f}")
    print(f"Precision: {summary['precision']:.4f}")
    print(f"Recall   : {summary['recall']:.4f}")

    print('\n5 Kelas AP50 Terendah:')
    for row in per_class[:5]:
        print(f"  {row['class_name']:<30}: {row['ap50']:.4f}")
    print('5 Kelas AP50 Tertinggi:')
    for row in per_class[-5:][::-1]:
        print(f"  {row['class_name']:<30}: {row['ap50']:.4f}")

    print(f'\nTersimpan di: {summary_path} dan {csv_path}')


if __name__ == '__main__':
    main()
