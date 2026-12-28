# pelatihan
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import yaml


def _checkpoint_is_resumable(last_pt: Path) -> bool:
    if not last_pt.exists():
        return False
    import torch

    ckpt = torch.load(str(last_pt), map_location='cpu', weights_only=False)
    return isinstance(ckpt, dict) and ckpt.get('epoch', -1) >= 0


def _checkpoint_is_finished(last_pt: Path) -> bool:
    if not last_pt.exists():
        return False
    import torch

    ckpt = torch.load(str(last_pt), map_location='cpu', weights_only=False)
    return isinstance(ckpt, dict) and ckpt.get('epoch', -1) == -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Training YOLO11 dari file konfigurasi YAML.')
    parser.add_argument('--config', type=Path, required=True, help='Path file config YAML (mis. config/yolo11n/exp01_n_640_adamw_lr1e3.yaml).')
    parser.add_argument('--data', type=Path, default=Path('data/prepared/data.yaml'), help='Path file data.yaml hasil prepare.')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'), help='Folder root penyimpanan hasil eksperimen.')
    parser.add_argument('--name', type=str, default=None, help='Override nama eksperimen dari YAML.')
    parser.add_argument('--no-resume', action='store_true', help='Mulai training baru dari awal walau last.pt ada.')
    parser.add_argument('--dry-run', action='store_true', help='Validasi config & path tanpa menjalankan training.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(f'File config tidak ditemukan: {args.config}')

    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    exp_cfg = cfg.get('experiment', {})
    exp_name = args.name or exp_cfg.get('name') or args.config.stem
    model_weights = cfg.get('model', 'yolo11n.pt')
    train_kwargs = dict(cfg.get('train', {}))

    run_dir = args.output_dir / exp_name
    last_pt = run_dir / 'weights' / 'last.pt'

    print(f'Eksperimen : {exp_name}')
    if desc := exp_cfg.get('description'):
        print(f'Deskripsi  : {desc}')
    print(f'Model      : {model_weights}')
    print(f'Data YAML  : {args.data}')
    print(f'Output Dir : {run_dir}')
    print(f'Train Args : {train_kwargs}')

    if args.dry_run:
        print('\n[DRY-RUN] Validasi config selesai.')
        return

    if not args.data.exists():
        raise FileNotFoundError(
            f'data.yaml tidak ditemukan: {args.data}. Jalankan `python -m data.prepare` terlebih dahulu.'
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / 'config_used.yaml')

    from ultralytics import YOLO

    if not args.no_resume and _checkpoint_is_resumable(last_pt):
        print(f'\n[AUTO-RESUME] Melanjutkan training dari checkpoint: {last_pt}')
        model = YOLO(str(last_pt))
        model.train(resume=True)
        return

    if not args.no_resume and _checkpoint_is_finished(last_pt):
        print(
            f'\n[SKIP] Eksperimen "{exp_name}" sudah selesai sebelumnya ({last_pt}). '
            'Gunakan --no-resume jika ingin melatih ulang dari awal.'
        )
        return

    model = YOLO(model_weights)
    model.train(
        data=str(args.data.resolve()),
        project=str(args.output_dir.resolve()),
        name=exp_name,
        exist_ok=True,
        **train_kwargs,
    )


if __name__ == '__main__':
    main()
