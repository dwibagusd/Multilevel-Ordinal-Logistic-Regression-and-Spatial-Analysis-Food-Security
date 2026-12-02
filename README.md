# Analisis Ketahanan Pangan Indonesia: Bayesian Multilevel Spatial Ordinal Logistic Regression & Analisis Spasial

Repositori ini berisi implementasi pemodelan statistik spasial-hierarkis serta **dashboard interaktif Streamlit** untuk memetakan, menganalisis faktor penentu, dan mensimulasikan skenario kebijakan (*what-if simulation*) terkait **Indeks Ketahanan Pangan (IKP)** di **514 kabupaten/kota** pada **38 provinsi** di Indonesia.

---

## Ringkasan Metodologi

1. **Integrasi & Harmonisasi Data**
   - Menggabungkan data indikator ketahanan pangan tingkat kabupaten/kota (Level 1), realisasi anggaran bantuan sosial pangan tingkat provinsi (Level 2), serta poligon batas wilayah geografis Indonesia (termasuk penyesuaian 6 provinsi hasil pemekaran wilayah Papua).
   - Variabel target dikategorikan secara ordinal berdasarkan batas empiris IKP menjadi 3 kelas:
     - **Rentan** ($\text{IKP} \le 51{,}42$): **39** kabupaten/kota (7,6%)
     - **Tahan** ($51{,}42 < \text{IKP} \le 67{,}75$): **150** kabupaten/kota (29,2%)
     - **Sangat Tahan** ($\text{IKP} > 67{,}75$): **325** kabupaten/kota (63,2%)
2. **Analisis Autokorelasi Spasial**
   - Pembobotan spasial menggunakan **Queen Contiguity**. Sebanyak **33 wilayah kepulauan/terisolasi** (*islands*) dihubungkan secara simetris ke tetangga terdekat menggunakan **K-Nearest Neighbors ($k=1$)** sehingga menghasilkan matriks bobot simetris $W_{\text{sym}}$ dengan **1.023** pasangan ketetanggaan unik (rata-rata **3,98** tetangga per wilayah).
   - Evaluasi pengelompokan geografis dilakukan dengan **Global Moran's I** dan **Local Indicators of Spatial Association (LISA)**.
3. **Pemodelan Bayesian Multilevel Spatial Ordinal Logistic Regression (CAR)**
   - Dibangun secara bertahap menggunakan **PyMC**: *Null Model* $\rightarrow$ *Pooled Ordinal Logistic* $\rightarrow$ *Multilevel (Random Intercept Provinsi)* $\rightarrow$ *Multilevel + Spatial CAR (Conditional Autoregressive)*.
   - Model final (`model_car1`) menerapkan parameterisasi *non-centered* pada efek acak provinsi ($u$) dan efek acak spasial tingkat kabupaten/kota ($\phi$), dengan *prior weakly-informative* hasil kalibrasi *prior predictive check* (`4 chains`, `6.000 draws`, `4.000 tuning`, `target_accept = 0.95`).
   - Prediktor Level 1 (15 indikator kabupaten/kota) distandarisasi dengan *Z-score*, sedangkan prediktor Level 2 (`BANSOS` provinsi) ditransformasi menggunakan $\ln(1 + x)$ (`log1p`).

---

## Hasil Utama Penelitian

### 1. Deskriptif & Multikolinearitas
- **Skor IKP Nasional (514 Kab/Kota):** rata-rata **68,04** ($\text{SD} = 10{,}01$), median **70,46**, minimum **30,05**, dan maksimum **86,58**.
- **Uji Multikolinearitas (VIF):** Seluruh 16 variabel prediktor memiliki nilai $\text{VIF} < 5$ (rentang **1,09** pada `CVHARGA` hingga **3,48** pada `PPH`), sehingga tidak ditemukan multikolinearitas serius antarprediktor.
- **Korelasi Spearman Tertinggi terhadap IKP:**
  - Korelasi positif terkuat: `PPH` ($r = 0{,}6689$), `CBPK` ($r = 0{,}6287$), `AMANPANGN` ($r = 0{,}5819$), dan `ENERGI` ($r = 0{,}5004$).
  - Korelasi negatif terkuat: `POU` ($r = -0{,}5902$), `MISKIN` ($r = -0{,}5778$), `TNPLISTRIK` ($r = -0{,}4748$), dan `STUNTING` ($r = -0{,}4304$).

### 2. Hasil Analisis Spasial (Moran's I & LISA)
- **Global Moran's I:** **$I = 0{,}7269$** ($E[I] = -0{,}0019$, $Z = 20{,}4492$, $p = 6{,}11 \times 10^{-93}$). Nilai ini membuktikan adanya **autokorelasi spasial positif yang sangat kuat dan signifikan** — ketahanan pangan di Indonesia membentuk pola mengelompok (*clustered*), bukan acak.
- **Klaster Lokal (LISA, $\alpha = 0{,}05$):**
  - **High-High (Hotspot):** Konsentrasi wilayah dengan IKP tinggi yang dikelilingi tetangga ber-IKP tinggi (teridentifikasi 82 wilayah pada simulasi permutasi *seed=42*, dominan di Kalimantan Selatan, Sumatera Selatan, Sumatera Barat, Bali, dan Kalimantan Timur).
  - **Low-Low (Coldspot):** Konsentrasi wilayah rentan pangan yang saling berdekatan (46 wilayah pada *seed=42*, terpusat di wilayah Papua Tengah, Papua Pegunungan, Papua, Papua Barat, sebagian Nusa Tenggara Timur, dan Kepulauan Nias).
  - **Low-High (Outlier):** **Kota Mojokerto** terdeteksi sebagai anomali spasial dengan nilai IKP lebih rendah dibandingkan wilayah sekitarnya.

### 3. Perbandingan Model, Konvergensi & Validasi
- **Intraclass Correlation Coefficient (Model Null):** $\text{ICC}_{\text{null}} = 0{,}611$ (95% HDI: $0{,}515 - 0{,}705$), yang menunjukkan bahwa **61,1%** variasi ketahanan pangan pada model dasar berasal dari variasi antarprovinsi.
- **Diagnostik Konvergensi MCMC (Model CAR Final):**
  - Seluruh parameter utama memiliki $\hat{R} \le 1{,}01$ ($\approx 1{,}00$), **0 *divergent transitions* (0,00%)**, dan nilai *Effective Sample Size* (`ess_bulk` dan `ess_tail`) yang memadai.
- **Uji Sensitivitas Prior (PSIS-LOO):**
  - Prior *weakly-informative* terkalibrasi (`baseline`) merupakan satu-satunya konfigurasi tanpa observasi berpengaruh ekstrem (**0 dari 514** observasi dengan Pareto $\hat{k} > 0{,}7$; `elpd_loo = -114,67`), jauh lebih stabil dibandingkan prior *vague* (378 observasi dengan $\hat{k} > 0{,}7$), *wide* (11 observasi), maupun *tight* (5 observasi).
- **Perbandingan WAIC:**
  - Model Hierarkis (`Multilevel`: $\text{WAIC} = 228{,}60$, $\text{elpd\_waic} = -114{,}30$; `Multilevel + CAR`: $\text{WAIC} = 229{,}15$, $\text{elpd\_waic} = -114{,}57$) lebih baik dibandingkan regresi logistik ordinal standar (`Pooled`: $\text{WAIC} = 234{,}56$, $\text{elpd\_waic} = -117{,}28$).
- **Struktur Varians Spasial vs Provinsi (Model CAR):**
  - Koefisien dependensi spasial CAR sebesar $\alpha_{\text{spatial}} = 0{,}780$ (94% HDI: $0{,}561 - 0{,}978$).
  - Varians efek spasial tingkat kabupaten/kota ($\text{variance\_phi} = 0{,}055$) lebih besar dibandingkan varians acak provinsi ($\text{variance\_u} = 0{,}038$), dan **0 dari 38 provinsi** memiliki deviasi efek acak $u$ yang signifikan setelah memasukkan prediktor dan efek spasial CAR. Hal ini menunjukkan efek sisa ketahanan pangan lebih didorong oleh kedekatan spasial lintas batas kabupaten/kota dibandingkan pengelompokan administratif provinsi semata.
- **Akurasi Prediksi:**
  - *Posterior Predictive Check* (PPC) mencapai akurasi **95,5%** dengan proporsi prediksi kategori `[0,079; 0,285; 0,636]` yang sangat selaras dengan proporsi aktual `[0,076; 0,292; 0,632]`.
  - Evaluasi *plug-in* menggunakan bobot posterior (`model_weights.json`) mengklasifikasikan tepat **491 dari 514 wilayah (95,53%)**: **39/39** kelas *Rentan*, **128/150** kelas *Tahan*, dan **324/325** kelas *Sangat Tahan*.

### 4. Pengaruh Variabel Prediktor (Model CAR Final)
Estimasi koefisien posterior $\beta$ (Level 1), $\gamma$ (Level 2), *Odds Ratio* ($\text{OR} = e^{\beta}$), dan *95% Highest Density Interval* (HDI) dari `Kode_TA_Rapi.ipynb`:

| Variabel | Keterangan | Koefisien | Odds Ratio (OR) | 95% HDI | Signifikansi (95% HDI) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `CBPK` | Rasio Ketersediaan Cadangan Beras | **+0,856** | **2,354** | [0,594 ; 1,131] | Signifikan (+) |
| `AMANPANGN` | Keamanan Pangan / Proporsi Pengeluaran Pangan | **+0,651** | **1,917** | [0,406 ; 0,903] | Signifikan (+) |
| `PPH` | Pola Pangan Harapan | **+0,569** | **1,766** | [0,272 ; 0,859] | Signifikan (+) |
| `PROHE` | Rasio Ketersediaan Protein Hewani | **+0,518** | **1,679** | [0,243 ; 0,798] | Signifikan (+) |
| `ENERGI` | Ketersediaan Energi per Kapita | **+0,476** | **1,610** | [0,190 ; 0,756] | Signifikan (+) |
| `BANSOS` | Anggaran Bansos Pangan Provinsi (`log1p`) | **+0,074** | **1,077** | [0,022 ; 0,127] | Signifikan (+) |
| `NCPR` | Rasio Konsumsi Normatif terhadap Produksi | **-0,849** | **0,428** | [-1,112 ; -0,580] | Signifikan (-) |
| `MISKIN` | Persentase Penduduk Miskin | **-0,720** | **0,487** | [-1,019 ; -0,425] | Signifikan (-) |
| `TNPAIR` | Rumah Tangga Tanpa Air Bersih (%) | **-0,461** | **0,631** | [-0,723 ; -0,193] | Signifikan (-) |
| `POU` | *Prevalence of Undernourishment* (%) | **-0,440** | **0,644** | [-0,748 ; -0,118] | Signifikan (-) |
| `CVHARGA` | Volatilitas / Variasi Harga Pangan | **-0,332** | **0,717** | [-0,558 ; -0,105] | Signifikan (-) |
| `TNPLISTRIK` | Rumah Tangga Tanpa Listrik (%) | -0,245 | 0,783 | [-0,606 ; 0,108] | Tidak Signifikan |
| `STUNTING` | Prevalensi Stunting Balita (%) | -0,223 | 0,800 | [-0,488 ; 0,049] | Tidak Signifikan |
| `AHH` | Angka Harapan Hidup (Tahun) | +0,173 | 1,189 | [-0,099 ; 0,448] | Tidak Signifikan |
| `NAKES` | Rasio Tenaga Kesehatan | -0,140 | 0,869 | [-0,429 ; 0,145] | Tidak Signifikan |
| `RLSP` | Rata-rata Lama Sekolah Perempuan (Tahun) | -0,010 | 0,990 | [-0,302 ; 0,290] | Tidak Signifikan |

**Interpretasi Substantif:**
- **Faktor Pendorong Utama:** Ketersediaan cadangan beras pemerintah daerah (`CBPK`, $\text{OR} = 2{,}354$) dan keamanan pangan (`AMANPANGN`, $\text{OR} = 1{,}917$) merupakan pendorong terkuat peningkatan peluang wilayah berada pada status ketahanan pangan yang lebih tinggi, diikuti kualitas & kuantitas konsumsi gizi (`PPH`, `PROHE`, `ENERGI`). Di tingkat provinsi, peningkatan anggaran bantuan sosial pangan (`BANSOS`) juga memberikan efek positif yang signifikan ($\gamma = 0{,}074$).
- **Faktor Kerentanan Utama:** Tingginya rasio konsumsi normatif terhadap produksi pangan lokal (`NCPR`, $\text{OR} = 0{,}428$) dan tingkat kemiskinan (`MISKIN`, $\text{OR} = 0{,}487$) menjadi faktor risiko terbesar yang menurunkan ketahanan pangan daerah, diperkuat oleh keterbatasan akses air bersih (`TNPAIR`), ketidakcukupan konsumsi pangan (`POU`), dan fluktuasi harga pangan (`CVHARGA`).

---

## Fitur Dashboard Interaktif (`app.py`)

Aplikasi Streamlit menyediakan 5 halaman analisis:
1. **Eksplorasi Data Spasial:** Peta choropleth interaktif di seluruh Indonesia untuk status prediksi model, klaster LISA, skor IKP aktual, serta seluruh variabel Level 1 dan Level 2 dengan filter provinsi.
2. **Model Utama (Simulasi What-If Global):** Panel *slider* perubahan persentase seluruh 15 indikator kabupaten/kota dan penyesuaian anggaran `BANSOS` (Triliun Rupiah) secara serentak untuk mengevaluasi perubahan jumlah wilayah *Rentan* dan *Sangat Tahan*.
3. **Simulasi Level Kabupaten/Kota:** Simulasi nilai indikator secara spesifik pada satu kabupaten/kota terpilih untuk menguji intervensi lokal yang diperlukan agar status ketahanan pangan meningkat.
4. **Simulasi Level Provinsi:** Simulasi perubahan alokasi anggaran `BANSOS` pada provinsi target untuk melihat kabupaten/kota mana saja yang mengalami peningkatan atau penurunan status.
5. **Analisis Spasial:** Visualisasi metrik *Global Moran's I* (*Index*, *Expected Index*, *Z-Score*, *P-Value*, kesimpulan pola) serta pemetaan dan tabel klaster LISA (*Hotspot*, *Coldspot*, dan *Outlier*).

---

## Struktur Repositori

- `Kode_TA_Rapi.ipynb` — Notebook utama berisi seluruh alur kerja penelitian (*cleaning*, integrasi data, EDA, analisis spasial, pemodelan Bayesian PyMC, uji prior, diagnostik, dan ekspor bobot model).
- `app.py` — Kode sumber dashboard interaktif Streamlit.
- `model_weights.json` — Bobot posterior rata-rata hasil model final CAR (`beta`, `gamma`, `u_provinsi`, `phi_kabupaten`, `cutpoints`).
- `data_ringan.csv` — Dataset gabungan bersih 514 kabupaten/kota untuk kebutuhan inferensi dan visualisasi dashboard.
- `matriks_bobot_penuh.csv` / `W_sym_matrix.csv` — Matriks bobot ketetanggaan spasial untuk analisis Moran's I dan model CAR.
- `Data/` — Berkas data mentah IKP, anggaran BANSOS pangan provinsi, dan GeoJSON peta Indonesia (`peta_indonesia_terbaru.json`).
- `requirements.txt` — Daftar pustaka Python untuk menjalankan dashboard.

---

## Cara Menjalankan Dashboard Secara Lokal

1. Pastikan Python (3.10+) telah terpasang, lalu instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
