"""
Aplikasi Web Flask: Simulasi Data-Driven Monte Carlo Risiko Kredit (TA-03)
Mahasiswa : Hasbi Baihaqi (NIM: 301240029)
Mata Kuliah: Pemodelan dan Simulasi
"""
from flask import Flask, jsonify, render_template, request
import config
from simulation_engine import calibrate_empirical_parameters, run_monte_carlo_simulation

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    """Halaman utama dashboard interaktif simulasi Monte Carlo."""
    calib = calibrate_empirical_parameters("ALL")
    initial_result = run_monte_carlo_simulation(
        n_simulations=int(getattr(config, "DEFAULT_NUM_SIMULATIONS", 10_000)),
        n_loans=int(getattr(config, "DEFAULT_NUM_LOANS", 100)),
        pd_prob=calib["empirical_pd"],
        lgd=float(getattr(config, "DEFAULT_LGD", 0.45)),
        budget_limit=50_000.0,
        purpose_filter="ALL",
        seed=int(getattr(config, "RANDOM_SEED", 301240029)),
    )

    student_info = {
        "nama": getattr(config, "NAMA_MAHASISWA", "Hasbi Baihaqi"),
        "nim": getattr(config, "NIM", "301240029"),
        "seed": getattr(config, "RANDOM_SEED", 301240029),
        "matkul": "Pemodelan dan Simulasi (TA-03)",
        "prodi": "S1 Teknik Informatika — Universitas Bale Bandung",
    }

    notebook_figures = [
        {
            "file": "images/mc_loss_distribution.png",
            "title": "Distribusi Total Kerugian Kredit (10.000 Skenario)",
            "desc": "Histogram total kerugian dengan garis Expected Loss (44.067,81 DM), Batas Anggaran (50.000 DM), VaR 95% (61.197,58 DM), dan VaR 99% (70.075,96 DM).",
        },
        {
            "file": "images/mc_default_distribution.png",
            "title": "Distribusi Jumlah Pinjaman Gagal Bayar per 100 Pinjaman",
            "desc": "Validasi frekuensi empiris default simulasi (rata-rata 30,02) terhadap distribusi teoretis Binomial(n=100, p=0,30).",
        },
        {
            "file": "images/mc_scenario_comparison.png",
            "title": "Perbandingan Stress-Testing Skenario Ekonomi",
            "desc": "Perbandingan Expected Loss, VaR 95%, dan CVaR 95% pada kondisi Optimistis, Moderat/Baseline, dan Pesimistis/Resesi.",
        },
        {
            "file": "images/mc_sensitivity_analysis.png",
            "title": "Analisis Sensitivitas terhadap LGD & PD",
            "desc": "Dampak variasi Loss Given Default (20%–80%) dan Probability of Default (15%–45%) terhadap estimasi kerugian dan VaR 95%.",
        },
        {
            "file": "images/mc_convergence.png",
            "title": "Uji Konvergensi Law of Large Numbers",
            "desc": "Stabilitas rata-rata kumulatif kerugian menuju 44.067,81 DM melewati batas minimum praktikum 5.000 skenario.",
        },
        {
            "file": "images/eda_credit_histogram_fit.png",
            "title": "Goodness-of-Fit Distribusi Credit Amount",
            "desc": "Perbandingan kurva PDF Lognormal (KS=0,0519 terbaik), Gamma, Eksponensial, dan Normal terhadap histogram empiris.",
        },
        {
            "file": "images/eda_qq_comparison.png",
            "title": "Q-Q Plot Normal vs Lognormal",
            "desc": "Bukti penyimpangan ekor pada distribusi Normal dan kelinieran pada transformasi logaritmik (Lognormal).",
        },
        {
            "file": "images/eda_credit_boxplot.png",
            "title": "Boxplot Credit Amount: Good vs Bad (Default)",
            "desc": "Perbandingan sebaran dan median nilai pinjaman antara kredit lancar (2.244 DM) dan gagal bayar (2.574,50 DM).",
        },
        {
            "file": "images/eda_risk_distribution.png",
            "title": "Proporsi Status Kredit & Default Rate per Purpose",
            "desc": "Proporsi historis Good (70%) vs Bad (30%) serta tingkat gagal bayar tiap kategori tujuan pinjaman.",
        },
    ]

    return render_template(
        "index.html",
        student=student_info,
        calib=calib,
        initial_data=initial_result,
        notebook_figures=notebook_figures,
    )


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """Endpoint JSON untuk menjalankan simulasi Monte Carlo interaktif."""
    payload = request.get_json(silent=True) or {}
    try:
        purpose_filter = str(payload.get("purpose_filter", "ALL"))
        calib = calibrate_empirical_parameters(purpose_filter=purpose_filter)

        use_empirical_pd = bool(payload.get("use_empirical_pd", False))
        pd_pct = float(payload.get("pd_pct", calib["empirical_pd"] * 100))
        pd_prob = calib["empirical_pd"] if use_empirical_pd else (pd_pct / 100.0)

        result = run_monte_carlo_simulation(
            n_simulations=int(payload.get("n_simulations", 10_000)),
            n_loans=int(payload.get("n_loans", 100)),
            pd_prob=pd_prob,
            lgd=float(payload.get("lgd_pct", 45.0)) / 100.0,
            budget_limit=float(payload.get("budget_limit", 50_000.0)),
            purpose_filter=purpose_filter,
            seed=int(payload.get("seed", getattr(config, "RANDOM_SEED", 301240029))),
        )
        return jsonify({"status": "success", "data": result})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)