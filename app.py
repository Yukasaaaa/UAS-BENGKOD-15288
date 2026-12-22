import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="📊", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()
prep = model.named_steps["prep"]
estimator = model.named_steps["model"]

# Daftar kategori dan nilai tengah diambil dari model itu sendiri,
# jadi pilihan di form selalu sama dengan yang dikenal model.
kategori = dict(zip(prep.transformers_[1][2],
                    prep.named_transformers_["cat"].named_steps["ohe"].categories_))
median = dict(zip(prep.transformers_[0][2],
                  prep.named_transformers_["num"].named_steps["imp"].statistics_))

URUTAN = {
    "ukuran_perusahaan": ["<10", "10-49", "50-99", "100-500", "500-999",
                          "1000-4999", "5000-9999", "10000+", "Tidak diketahui"],
    "akses_lamaran_linkedin": ["Tidak Pernah", "Kadang", "Sering"],
    "pendidikan": ["SD", "SMA", "S1", "S2", "S3", "Tidak diketahui"],
}
BAWAAN = {
    "akses_lamaran_linkedin": "Kadang", "ukuran_perusahaan": "100-500", "pendidikan": "S1",
    "pengalaman_relevan": "Ada", "sertifikasi_it": "Tidak Ada", "kegiatan_ekstrakurikuler": "Tidak Ada",
    "status_kuliah": "Tidak kuliah", "tipe_perusahaan": "Swasta (PT)", "jenis_kelamin": "Laki-laki",
    "jurusan": "STEM", "sumber_info": "Iklan",
}


def opsi(kolom):
    semua = [str(k) for k in kategori[kolom]]
    if kolom in URUTAN:
        return [k for k in URUTAN[kolom] if k in semua]
    return sorted(semua, key=lambda k: (k == "Tidak diketahui", k))


def pilih(kolom, label, wadah):
    daftar = opsi(kolom)
    awal = daftar.index(BAWAAN[kolom]) if BAWAAN.get(kolom) in daftar else 0
    return wadah.selectbox(label, daftar, index=awal, key=kolom)


def angka(kolom, label, batas, wadah, desimal=True):
    kecil, besar, langkah = batas
    nilai = min(max(float(median[kolom]), kecil), besar)
    if desimal:
        return wadah.number_input(label, float(kecil), float(besar), round(nilai, 2), step=langkah, key=kolom)
    return wadah.number_input(label, int(kecil), int(besar), int(round(nilai)), step=1, key=kolom)


st.title("Prediksi Keinginan Pindah Kerja")
st.caption("UAS Bengkel Koding Data Science - model: Decision Tree (hasil tuning)")

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang Model"])

# ---------- Tab 1: form dan prediksi ----------
with tab_pred:
    st.write("Isi data peserta, lalu klik **Prediksi**.")

    with st.form("form_peserta"):
        masukan = {}
        st.subheader("Kondisi kerja")
        a, b = st.columns(2)
        masukan["skor_kepuasan_kerja"] = angka("skor_kepuasan_kerja", "Skor kepuasan kerja", (30.0, 90.0, 0.1), a)
        masukan["persentase_kenaikan_gaji"] = angka("persentase_kenaikan_gaji", "Kenaikan gaji (%)", (0.0, 20.0, 0.1), b)
        masukan["estimasi_gaji_bulanan_juta"] = angka("estimasi_gaji_bulanan_juta", "Estimasi gaji bulanan (juta Rp)", (0.2, 45.0, 0.1), a)
        masukan["jarak_rumah_ke_kantor_km"] = angka("jarak_rumah_ke_kantor_km", "Jarak rumah ke kantor (km)", (1.0, 60.0, 1.0), b)
        masukan["akses_lamaran_linkedin"] = pilih("akses_lamaran_linkedin", "Akses lamaran di LinkedIn", a)
        masukan["ukuran_perusahaan"] = pilih("ukuran_perusahaan", "Ukuran perusahaan", b)
        masukan["tipe_perusahaan"] = pilih("tipe_perusahaan", "Tipe perusahaan", a)
        masukan["pengalaman_relevan"] = pilih("pengalaman_relevan", "Pengalaman relevan", b)
        masukan["lama_pengalaman_thn"] = angka("lama_pengalaman_thn", "Lama pengalaman kerja (tahun)", (0, 21, 1), a, desimal=False)
        masukan["jeda_pindah_kerja_thn"] = angka("jeda_pindah_kerja_thn", "Jeda pindah kerja (tahun)", (0, 5, 1), b, desimal=False)

        st.subheader("Latar belakang dan pelatihan")
        c, d = st.columns(2)
        masukan["indeks_pembangunan_kota"] = angka("indeks_pembangunan_kota", "Indeks pembangunan kota (0-1)", (0.0, 1.0, 0.01), c)
        masukan["pendidikan"] = pilih("pendidikan", "Pendidikan", d)
        masukan["jurusan"] = pilih("jurusan", "Jurusan", c)
        masukan["status_kuliah"] = pilih("status_kuliah", "Status kuliah", d)
        masukan["jenis_kelamin"] = pilih("jenis_kelamin", "Jenis kelamin", c)
        masukan["sumber_info"] = pilih("sumber_info", "Sumber info program", d)
        masukan["kegiatan_ekstrakurikuler"] = pilih("kegiatan_ekstrakurikuler", "Kegiatan ekstrakurikuler", c)
        masukan["sertifikasi_it"] = pilih("sertifikasi_it", "Sertifikasi IT", d)
        masukan["jam_pelatihan"] = angka("jam_pelatihan", "Jam pelatihan", (1.0, 500.0, 1.0), c)
        masukan["skor_tes_awal"] = angka("skor_tes_awal", "Skor tes awal", (0.0, 100.0, 0.1), d)
        masukan["jumlah_modul_selesai"] = angka("jumlah_modul_selesai", "Jumlah modul selesai", (0, 50, 1), c, desimal=False)

        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        data = pd.DataFrame([masukan])[list(model.feature_names_in_)]
        peluang = float(model.predict_proba(data)[0, 1])
        pred = int(model.predict(data)[0])

        st.divider()
        if pred == 1:
            st.error("Prediksi: **berpotensi ingin pindah kerja**")
        else:
            st.success("Prediksi: **cenderung tidak ingin pindah kerja**")
        st.metric("Peluang ingin pindah kerja", f"{peluang:.1%}")
        st.progress(peluang)
        st.caption("Label 1 diberikan jika peluang di atas 50%.")

# ---------- Tab 2: penjelasan ----------
with tab_info:
    st.subheader("Tujuan")
    st.write("Memprediksi apakah peserta pelatihan sedang mencari pekerjaan baru, "
             "agar perusahaan bisa merencanakan perekrutan dan pelatihan dengan lebih baik.")

    st.subheader("Model")
    p = estimator.get_params()
    st.write(f"Decision Tree dengan preprocessing di dalam Pipeline (imputasi, scaling, one-hot encoding). "
             f"Hasil tuning: kedalaman maksimum {p['max_depth']}, minimal {p['min_samples_leaf']} data per daun, "
             f"kriteria {p['criterion']}, bobot kelas {p['class_weight']}. "
             "F1 data latih 0,695 dan data uji 0,685, jadi selisihnya kecil (tidak overfitting).")

    st.subheader("Performa pada data uji")
    st.table(pd.DataFrame({"Metrik": ["Accuracy", "Precision", "Recall", "F1-score"],
                           "Nilai": [0.8132, 0.5905, 0.8168, 0.6854]}).set_index("Metrik"))

    st.subheader("Faktor paling berpengaruh")
    pentingnya = pd.Series({
        "Akses lamaran LinkedIn": 0.0996, "Indeks pembangunan kota": 0.0855,
        "Skor kepuasan kerja": 0.0638, "Ukuran perusahaan": 0.0628,
        "Kenaikan gaji": 0.0274, "Pendidikan": 0.0109, "Jurusan": 0.0089,
        "Lama pengalaman": 0.0028, "Jam pelatihan": 0.0008, "Skor tes awal": 0.0001,
    }).sort_values()
    st.bar_chart(pentingnya, horizontal=True)
    st.caption("Permutation importance: penurunan F1 jika fitur diacak.")

    st.subheader("Catatan")
    st.write("- Kolom `sudah_ajukan_resign` tidak dipakai karena terlalu dekat dengan target (risiko data leakage).\n"
             "- Recall tinggi (0,82) berarti sebagian besar peserta yang ingin pindah terdeteksi, dengan konsekuensi precision lebih rendah (0,59).\n"
             "- Hasil adalah prediksi statistik dari pola data, bukan kepastian.")
