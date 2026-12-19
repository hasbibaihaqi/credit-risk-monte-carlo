"""
Konfigurasi Global Proyek Pemodelan dan Simulasi (TP-04 & TA-03)
Mahasiswa : Hasbi Baihaqi
NIM       : 301240029
"""

from pathlib import Path

# --- IDENTITAS AKADEMIK ---
MATA_KULIAH = "Pemodelan dan Simulasi"
DOSEN_PENGAMPU = "Mohammad Bayu Anggara, S.Kom., M.Kom."
SEMESTER = 5
NAMA_MAHASISWA = "Hasbi Baihaqi"
NIM = "301240029"
DIGIT_TERAKHIR_NIM = 9

# --- KONFIGURASI REPRODUKSIBILITAS ---
RANDOM_SEED = 301240029

# --- MANAJEMEN DIREKTORI ---
BASE_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"
REPORTS_DIR = BASE_DIR / "reports"

# Path Dataset
TP04_DATASET_PATH = DATA_RAW_DIR / "simulated_call_centre.csv"
TA03_RAW_DATASET_PATH = DATA_RAW_DIR / "german_credit_data.csv"
TA03_CLEAN_DATASET_PATH = DATA_PROCESSED_DIR / "german_credit_clean.csv"

# --- PARAMETER DEFAULT SIMULASI MONTE CARLO (TA-03) ---
DEFAULT_NUM_LOANS = 100          # Jumlah pinjaman baru yang disetujui bank
DEFAULT_NUM_SIMULATIONS = 10000  # Minimal 5.000 skenario (default: 10.000)
DEFAULT_LGD = 0.45               # Asumsi dasar Loss Given Default (45%)
DEFAULT_BUDGET_LIMIT = 50000.0   # Batas anggaran cadangan kerugian portofolio 100 pinjaman (DM) 
CONFIDENCE_LEVELS = [0.95, 0.99] # Tingkat kepercayaan untuk VaR dan CVaR