import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="📊", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

st.title("Prediksi Keinginan Pindah Kerja")
st.caption("UAS Bengkel Koding Data Science - model: Random Forest (hasil tuning)")

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang Model"])

# ---------- Tab 1: form dan prediksi ----------
with tab_pred:
    st.write("Isi data peserta, lalu klik **Prediksi**.")

    with st.form("form_peserta"):
        st.subheader("Kondisi kerja")
        c1, c2 = st.columns(2)
        kepuasan = c1.number_input("Skor kepuasan kerja", 30.0, 90.0, 69.0, step=0.1)
        kenaikan = c2.number_input("Kenaikan gaji (%)", 0.0, 20.0, 11.0, step=0.1)
        gaji = c1.number_input("Estimasi gaji bulanan (juta Rp)", 0.2, 45.0, 18.0, step=0.1)
        jarak = c2.number_input("Jarak rumah ke kantor (km)", 1.0, 60.0, 30.0, step=1.0)
        linkedin = c1.selectbox("Akses lamaran di LinkedIn", ["Tidak Pernah", "Kadang", "Sering"], index=1)
        ukuran = c2.selectbox("Ukuran perusahaan", ["<10", "10-49", "50-99", "100-500", "500-999",
                                                     "1000-4999", "5000-9999", "10000+", "Tidak diketahui"], index=3)
        tipe = c1.selectbox("Tipe perusahaan", ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal",
                                                "Sektor publik", "LSM", "Lainnya", "Tidak diketahui"])
        pengalaman = c2.selectbox("Pengalaman relevan", ["Ada", "Tidak ada"])
        lama = c1.number_input("Lama pengalaman kerja (tahun)", 0, 21, 9)
        jeda = c2.number_input("Jeda pindah kerja (tahun)", 0, 5, 1)

        st.subheader("Latar belakang dan pelatihan")
        c3, c4 = st.columns(2)
        indeks = c3.number_input("Indeks pembangunan kota (0-1)", 0.0, 1.0, 0.91, step=0.01)
        pendidikan = c4.selectbox("Pendidikan", ["SMA", "S1", "S2", "S3", "SD", "Tidak diketahui"], index=1)
        jurusan = c3.selectbox("Jurusan", ["STEM", "Bisnis", "Humaniora", "Seni", "Tanpa jurusan",
                                           "Lainnya", "Tidak diketahui"])
        kuliah = c4.selectbox("Status kuliah", ["Tidak kuliah", "Kuliah penuh waktu",
                                                "Kuliah paruh waktu", "Tidak diketahui"])
        gender = c3.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan", "Lainnya", "Tidak diketahui"])
        sumber = c4.selectbox("Sumber info program", ["Iklan", "Instagram", "LinkedIn", "Teman",
                                                      "Website kampus", "Tidak diketahui"])
        ekskul = c3.selectbox("Kegiatan ekstrakurikuler", ["Tidak Ada", "Olahraga", "Seni", "Relawan"])
        sertifikasi = c4.selectbox("Sertifikasi IT", [
            "Tidak Ada", "Analytics Translator", "Applied Statistics Pr", "AutoML Practitioner",
            "BI Dashboard Master", "Big Data Architect Li", "Certified Data Wrangl", "Cloud ETL Associate",
            "Computer Vision Start", "Data Ethics Officer", "Data Governance Basic", "Data Science Bootcamp",
            "Deep Learning Practit", "Experiment Design Pro", "Feature Store Admin", "Graph Analytics Cert",
            "ML Ops Foundations", "NLP Engineer Basic", "Python Automation Cer", "SQL Performance Speci",
            "Streaming Data Engine", "Time Series Specialis"])
        jam = c3.number_input("Jam pelatihan", 1.0, 500.0, 47.0, step=1.0)
        skor_tes = c4.number_input("Skor tes awal", 0.0, 100.0, 62.0, step=0.1)
        modul = c3.number_input("Jumlah modul selesai", 0, 50, 6)

        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        data = pd.DataFrame([{
            "indeks_pembangunan_kota": indeks, "jenis_kelamin": gender,
            "pengalaman_relevan": pengalaman, "status_kuliah": kuliah, "pendidikan": pendidikan,
            "jurusan": jurusan, "lama_pengalaman_thn": lama, "ukuran_perusahaan": ukuran,
            "tipe_perusahaan": tipe, "jeda_pindah_kerja_thn": jeda, "jam_pelatihan": jam,
            "sumber_info": sumber, "skor_tes_awal": skor_tes, "jumlah_modul_selesai": modul,
            "skor_kepuasan_kerja": kepuasan, "persentase_kenaikan_gaji": kenaikan,
            "jarak_rumah_ke_kantor_km": jarak, "kegiatan_ekstrakurikuler": ekskul,
            "akses_lamaran_linkedin": linkedin, "estimasi_gaji_bulanan_juta": gaji,
            "sertifikasi_it": sertifikasi,
        }])[list(model.feature_names_in_)]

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

    st.subheader("Performa pada data uji")
    st.table(pd.DataFrame({"Metrik": ["Accuracy", "Precision", "Recall", "F1-score"],
                           "Nilai": [0.8406, 0.6503, 0.7791, 0.7089]}).set_index("Metrik"))

    st.subheader("Faktor paling berpengaruh")
    pentingnya = pd.Series({
        "Akses lamaran LinkedIn": 0.1230, "Indeks pembangunan kota": 0.0884,
        "Skor kepuasan kerja": 0.0760, "Ukuran perusahaan": 0.0318,
        "Kenaikan gaji": 0.0175, "Jurusan": 0.0106, "Tipe perusahaan": 0.0096,
        "Jeda pindah kerja": 0.0037, "Skor tes awal": 0.0036, "Pendidikan": 0.0020,
    }).sort_values()
    st.bar_chart(pentingnya, horizontal=True)
    st.caption("Permutation importance: penurunan F1 jika fitur diacak.")

    st.subheader("Catatan")
    st.write("- Kolom `sudah_ajukan_resign` tidak dipakai karena terlalu dekat dengan target (risiko data leakage).\n"
             "- Hasil adalah prediksi statistik dari pola data, bukan kepastian.")
