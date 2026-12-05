# Distributed Matrix Computation (Master-Worker)

Implementasi perkalian matriks terdistribusi menggunakan arsitektur Master-Worker berbasis TCP Socket dan `multiprocessing` pada Python.
- Python 3.13.3 
- Library `psutil` (`pip install psutil`)

## Cara Menjalankan
1. Jalankan **Master** pada node koordinator:
   ```bash
   python master.py --mode distributed --size 1000 --workers 9 --balance dynamic
2. Jalankan Worker pada setiap node pekerja:
   ```bash
   python worker.py --master <IP_MASTER>
