"""
Modul Mesin Simulasi Data-Driven Monte Carlo untuk Risiko Kredit (TA-03).
Mahasiswa : Hasbi Baihaqi (NIM: 301240029)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import config

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DATA_PATH = getattr(config, "TA03_CLEAN_DATASET_PATH", BASE_DIR / "data" / "processed" / "german_credit_clean.csv")
RAW_DATA_PATH = getattr(config, "TA03_RAW_DATASET_PATH", BASE_DIR / "data" / "raw" / "german_credit_data.csv")
DEFAULT_SEED = int(getattr(config, "RANDOM_SEED", 301240029))


def load_credit_dataset() -> pd.DataFrame:
    """Memuat dataset German Credit Risk yang sudah dibersihkan."""
    if CLEAN_DATA_PATH.exists():
        return pd.read_csv(CLEAN_DATA_PATH)
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
        df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
        df["Saving accounts"] = df["Saving accounts"].fillna("no_account")
        df["Checking account"] = df["Checking account"].fillna("no_account")
        df["Default"] = df["Risk"].astype(str).str.strip().str.lower().map({"good": 0, "bad": 1}).astype(int)
        return df
    raise FileNotFoundError("Dataset German Credit Risk tidak ditemukan pada folder data/.")


def calibrate_empirical_parameters(purpose_filter: str = "ALL") -> dict:
    """
    Mengkalibrasi parameter distribusi Lognormal (mu_log, sigma_log) dan
    Probability of Default (PD) empiris dari dataset historis.
    """
    df = load_credit_dataset()
    available_purposes = sorted(df["Purpose"].dropna().unique().tolist())

    if purpose_filter and purpose_filter != "ALL" and purpose_filter in available_purposes:
        sub_df = df[df["Purpose"] == purpose_filter].copy()
        segment_label = purpose_filter
    else:
        sub_df = df.copy()
        segment_label = "Seluruh Portofolio (All Purposes)"

    amounts = sub_df["Credit amount"].astype(float).to_numpy()
    shape_sigma, _, scale_exp_mu = stats.lognorm.fit(amounts, floc=0)
    mu_log = float(np.log(scale_exp_mu))
    sigma_log = float(shape_sigma)
    empirical_pd = float(sub_df["Default"].mean())

    return {
        "segment_label": segment_label,
        "available_purposes": available_purposes,
        "sample_size": int(len(sub_df)),
        "mu_log": round(mu_log, 4),
        "sigma_log": round(sigma_log, 4),
        "empirical_pd": round(empirical_pd, 4),
        "mean_credit_amount": round(float(amounts.mean()), 2),
        "median_credit_amount": round(float(np.median(amounts)), 2),
    }


def run_monte_carlo_simulation(
    n_simulations: int = 10_000,
    n_loans: int = 100,
    pd_prob: float = 0.30,
    lgd: float = 0.45,
    budget_limit: float = 50_000.0,
    purpose_filter: str = "ALL",
    seed: int = DEFAULT_SEED,
) -> dict:
    """
    Menjalankan simulasi Data-Driven Monte Carlo berbasis NumPy dan mengembalikan
    metrik risiko lengkap, data grafik histogram, stress-testing, dan sensitivitas.
    """
    n_simulations = max(5_000, min(50_000, int(n_simulations)))
    n_loans = max(10, min(1_000, int(n_loans)))
    pd_prob = max(0.01, min(0.95, float(pd_prob)))
    lgd = max(0.05, min(1.00, float(lgd)))
    budget_limit = max(1_000.0, float(budget_limit))
    seed = int(seed)

    calib = calibrate_empirical_parameters(purpose_filter=purpose_filter)
    mu_log = calib["mu_log"]
    sigma_log = calib["sigma_log"]

    rng = np.random.default_rng(seed)

    # 1. Pembangkitan variabel acak EAD ~ Lognormal dan status Default ~ Bernoulli(PD)
    ead_matrix = rng.lognormal(mean=mu_log, sigma=sigma_log, size=(n_simulations, n_loans))
    default_matrix = rng.binomial(n=1, p=pd_prob, size=(n_simulations, n_loans))

    # 2. Kalkulasi kerugian aktual per skenario
    defaulted_exposures = (ead_matrix * default_matrix).sum(axis=1)
    total_losses = defaulted_exposures * lgd
    default_counts = default_matrix.sum(axis=1)
    total_exposures = ead_matrix.sum(axis=1)

    # 3. Metrik statistik dan evaluasi risiko kuantitatif
    expected_loss = float(np.mean(total_losses))
    median_loss = float(np.median(total_losses))
    std_loss = float(np.std(total_losses, ddof=1))
    min_loss = float(np.min(total_losses))
    max_loss = float(np.max(total_losses))
    q1_loss = float(np.percentile(total_losses, 25))
    q3_loss = float(np.percentile(total_losses, 75))
    var_95 = float(np.percentile(total_losses, 95))
    var_99 = float(np.percentile(total_losses, 99))
    cvar_95 = float(total_losses[total_losses >= var_95].mean())
    cvar_99 = float(total_losses[total_losses >= var_99].mean())

    exceed_count = int(np.sum(total_losses > budget_limit))
    prob_exceed_pct = round(exceed_count / n_simulations * 100, 2)
    prob_any_default_pct = round(float(np.mean(default_counts >= 1) * 100), 2)

    # Nilai ekspektasi analitis teoretis
    theo_mean_ead = float(np.exp(mu_log + 0.5 * (sigma_log ** 2)))
    theo_expected_loss = n_loans * theo_mean_ead * pd_prob * lgd
    rel_error_pct = round(abs(expected_loss - theo_expected_loss) / theo_expected_loss * 100, 3)

    # 4. Data Histogram untuk Chart.js (35 bin)
    counts, bin_edges = np.histogram(total_losses, bins=35)
    hist_labels = [f"{(bin_edges[i] + bin_edges[i+1]) / 2:,.0f}" for i in range(len(counts))]
    hist_midpoints = [round(float((bin_edges[i] + bin_edges[i+1]) / 2), 2) for i in range(len(counts))]
    hist_counts = [int(c) for c in counts]

    # 5. Kurva Konvergensi Rata-rata Kumulatif (50 titik sampel)
    step = max(1, n_simulations // 50)
    indices = np.arange(step, n_simulations + 1, step)
    cum_means = np.cumsum(total_losses)[indices - 1] / indices
    conv_labels = [int(idx) for idx in indices]
    conv_values = [round(float(val), 2) for val in cum_means]

    # 6. Stress-Testing 3 Skenario Ekonomi (Optimistis, Moderat/Aktif, Pesimistis)
    stress_specs = [
        ("Optimistis (Ekspansif)", max(0.05, round(pd_prob * 0.67, 4)), max(0.15, round(lgd * 0.78, 4))),
        ("Moderat (Parameter Aktif)", pd_prob, lgd),
        ("Pesimistis (Resesi / Tekanan)", min(0.85, round(pd_prob * 1.33, 4)), min(0.95, round(lgd * 1.33, 4))),
    ]
    stress_table = []
    for s_name, s_pd, s_lgd in stress_specs:
        s_rng = np.random.default_rng(seed)
        s_ead = s_rng.lognormal(mean=mu_log, sigma=sigma_log, size=(n_simulations, n_loans))
        s_def = s_rng.binomial(n=1, p=s_pd, size=(n_simulations, n_loans))
        s_loss = (s_ead * s_def).sum(axis=1) * s_lgd
        s_var95 = float(np.percentile(s_loss, 95))
        s_cvar95 = float(s_loss[s_loss >= s_var95].mean())
        stress_table.append({
            "skenario": s_name,
            "pd_pct": round(s_pd * 100, 1),
            "lgd_pct": round(s_lgd * 100, 1),
            "mean_loss": round(float(s_loss.mean()), 2),
            "std_dev": round(float(s_loss.std(ddof=1)), 2),
            "var_95": round(s_var95, 2),
            "cvar_95": round(s_cvar95, 2),
            "prob_exceed_pct": round(float((s_loss > budget_limit).mean() * 100), 2),
        })

    # 7. Analisis Sensitivitas terhadap LGD (20% - 80%)
    lgd_sens = []
    for l_val in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        l_losses = defaulted_exposures * l_val
        lgd_sens.append({
            "lgd_pct": int(round(l_val * 100)),
            "mean_loss": round(float(l_losses.mean()), 2),
            "var_95": round(float(np.percentile(l_losses, 95)), 2),
            "prob_exceed_pct": round(float((l_losses > budget_limit).mean() * 100), 2),
        })

    # 8. Tabel Sampel 10 Skenario Pertama
    sample_scenarios = []
    for idx in range(min(10, n_simulations)):
        sample_scenarios.append({
            "skenario": idx + 1,
            "total_eksposur": round(float(total_exposures[idx]), 2),
            "jumlah_default": int(default_counts[idx]),
            "eksposur_default": round(float(defaulted_exposures[idx]), 2),
            "kerugian_aktual": round(float(total_losses[idx]), 2),
            "melebihi_anggaran": bool(total_losses[idx] > budget_limit),
        })

    return {
        "calibration": calib,
        "inputs": {
            "n_simulations": n_simulations,
            "n_loans": n_loans,
            "pd_pct": round(pd_prob * 100, 2),
            "lgd_pct": round(lgd * 100, 2),
            "budget_limit": round(budget_limit, 2),
            "seed": seed,
        },
        "metrics": {
            "expected_loss": round(expected_loss, 2),
            "theoretical_expected_loss": round(theo_expected_loss, 2),
            "rel_error_pct": rel_error_pct,
            "median_loss": round(median_loss, 2),
            "std_loss": round(std_loss, 2),
            "min_loss": round(min_loss, 2),
            "max_loss": round(max_loss, 2),
            "q1_loss": round(q1_loss, 2),
            "q3_loss": round(q3_loss, 2),
            "var_95": round(var_95, 2),
            "var_99": round(var_99, 2),
            "cvar_95": round(cvar_95, 2),
            "cvar_99": round(cvar_99, 2),
            "mean_defaults": round(float(default_counts.mean()), 2),
            "min_defaults": int(default_counts.min()),
            "max_defaults": int(default_counts.max()),
            "exceed_count": exceed_count,
            "prob_exceed_pct": prob_exceed_pct,
            "prob_safe_pct": round(100.0 - prob_exceed_pct, 2),
            "prob_any_default_pct": prob_any_default_pct,
        },
        "charts": {
            "histogram": {
                "labels": hist_labels,
                "midpoints": hist_midpoints,
                "counts": hist_counts,
            },
            "convergence": {
                "labels": conv_labels,
                "values": conv_values,
            },
        },
        "stress_table": stress_table,
        "lgd_sensitivity": lgd_sens,
        "sample_scenarios": sample_scenarios,
    }