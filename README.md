# Deteksi Objek Foraminifera Bentik Menggunakan YOLO11n

Implementasi deteksi multi-objek 29 spesies foraminifera bentik pada citra mikroskop stereo (*darkfield*) berbasis **YOLO11n** dengan *slide-level group split* (bebas kebocoran data), augmentasi offline simetri dihedral $D_4$, desain faktorial 16 skenario, dan interpretabilitas **Grad-CAM (P3)**.

## Struktur Proyek

```text
├── config/yolo11n/     # 16 konfigurasi eksperimen faktorial YOLO11n (640/1024, B16/B32, AdamW/SGD, LR)
├── data/
│   ├── prepare.py      # Deduplikasi MD5, konversi anotasi, & slide-level group split (144 preparat)
│   └── augment.py      # Augmentasi offline simetri dihedral D4 (khusus data latih)
├── notebooks/
│   ├── colab_train.ipynb           # Runner pelatihan & evaluasi Google Colab
│   ├── eda.ipynb                   # Eksplorasi data (distribusi 60 -> 29 spesies & split)
│   └── plot_kurva_pelatihan.ipynb  # Visualisasi kurva pelatihan & validasi
├── utils/
│   └── gradcam.py      # Visualisasi peta aktivasi Grad-CAM lapisan P3
├── tests/
│   └── test_prepare.py # Pengujian unit pipeline data
├── train.py            # Pelatihan YOLO11n berbasis YAML (+ auto-resume)
├── eval.py             # Evaluasi Val/Test & ekspor metrik JSON/CSV
├── predict.py          # Inferensi bounding box & overlay Grad-CAM
└── requirements.txt    # Daftar dependensi Python
```
