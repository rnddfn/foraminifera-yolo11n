# Deteksi Objek Foraminifera Bentik Menggunakan YOLO11n

Implementasi deteksi multi-objek 29 spesies foraminifera bentik pada citra mikroskop stereo (*darkfield*) berbasis **YOLO11n** dengan *slide-level group split* (bebas kebocoran data), augmentasi offline simetri dihedral $D_4$, desain faktorial 16 skenario, dan interpretabilitas **Grad-CAM (P3)**.

## Struktur Proyek

```text
├── config/yolo11n/     
├── data/
│   ├── prepare.py      
│   └── augment.py      
├── notebooks/
│   ├── colab_train.ipynb           
│   ├── eda.ipynb                   
│   └── plot_kurva_pelatihan.ipynb  
├── utils/
│   └── gradcam.py      
├── tests/
│   └── test_prepare.py 
├── train.py            
├── eval.py             
├── predict.py          
└── requirements.txt    
```
