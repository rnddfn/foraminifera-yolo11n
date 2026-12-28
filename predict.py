# prediksi
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}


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


def _collect_images(source: Path, max_images: int) -> list[Path]:
    if source.is_file():
        return [source]
    imgs = sorted(p for p in source.glob('*') if p.suffix.lower() in IMAGE_EXTS)
    return imgs[:max_images] if max_images > 0 else imgs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Jalankan inference YOLO11 (dan Grad-CAM opsional).')
    parser.add_argument('--weights', type=Path, required=True, help='Path checkpoint best.pt.')
    parser.add_argument('--source', type=Path, default=Path('data/prepared/test/images'), help='File gambar atau folder input.')
    parser.add_argument('--imgsz', type=int, default=None, help='Resolusi input (default: baca dari config_used.yaml).')
    parser.add_argument('--conf', type=float, default=0.25, help='Ambang confidence minimum.')
    parser.add_argument('--max-images', type=int, default=10, help='Maksimum gambar dari folder (0 = semua).')
    parser.add_argument('--output-dir', type=Path, default=None, help='Folder output predict (default: <exp_dir>/predict).')
    parser.add_argument('--gradcam', action='store_true', help='Simpan juga overlay Grad-CAM (layer P3).')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f'Checkpoint tidak ditemukan: {args.weights}')
    if not args.source.exists():
        raise FileNotFoundError(f'Source tidak ditemukan: {args.source}')

    imgsz = _infer_imgsz(args.weights, args.imgsz)
    images = _collect_images(args.source, args.max_images)
    if not images:
        raise RuntimeError(f'Tidak ada gambar ditemukan di {args.source}')

    pred_root = args.output_dir or (args.weights.parent.parent / 'predict')
    pred_root.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    model.predict(
        source=[str(p) for p in images],
        imgsz=imgsz,
        conf=args.conf,
        save=True,
        project=str(pred_root.resolve()),
        name='boxes',
        exist_ok=True,
    )
    print(f'Prediksi {len(images)} gambar tersimpan di: {pred_root / "boxes"}')

    if args.gradcam:
        from utils.gradcam import show_gradcam

        cam_dir = pred_root / 'gradcam'
        for img_path in images:
            out_path = cam_dir / f'{img_path.stem}_gradcam.png'
            show_gradcam(model, img_path, imgsz=imgsz, save_path=out_path, show=False)
        print(f'Grad-CAM {len(images)} gambar tersimpan di: {cam_dir}')


if __name__ == '__main__':
    main()
