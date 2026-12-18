
import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Online Shopping Prediction",
    page_icon="🛒",
    layout="wide"
)

# Memuat model AI
@st.cache_resource
def load_model():
    return joblib.load("model_decision_tree.pkl")

model = load_model()

# Judul aplikasi
st.title("🛒 Online Shopping Purchase Prediction")
st.write(
    "Aplikasi prediksi kemungkinan pembelian pengunjung "
    "menggunakan algoritma Decision Tree."
)

st.divider()

st.subheader("Masukkan Karakteristik Pengunjung")
st.write(
    "Silakan masukkan informasi aktivitas pengunjung "
    "untuk mendapatkan hasil prediksi AI."
)

# Form input
with st.form("prediction_form"):

    st.subheader("1. Aktivitas Pengunjung")

    col1, col2 = st.columns(2)

    with col1:
        Administrative = st.number_input(
            "Jumlah halaman administratif",
            min_value=0, value=0
        )

        Administrative_Duration = st.number_input(
            "Durasi halaman administratif",
            min_value=0.0, value=0.0
        )

        Informational = st.number_input(
            "Jumlah halaman informasi",
            min_value=0, value=0
        )

        Informational_Duration = st.number_input(
            "Durasi halaman informasi",
            min_value=0.0, value=0.0
        )

        ProductRelated = st.number_input(
            "Jumlah halaman produk",
            min_value=0, value=5
        )

        ProductRelated_Duration = st.number_input(
            "Durasi halaman produk",
            min_value=0.0, value=100.0
        )

    with col2:
        BounceRates = st.number_input(
            "Bounce Rates",
            min_value=0.0, max_value=1.0, value=0.02
        )

        ExitRates = st.number_input(
            "Exit Rates",
            min_value=0.0, max_value=1.0, value=0.05
        )

        PageValues = st.number_input(
            "Page Values",
            min_value=0.0, value=0.0
        )

        SpecialDay = st.number_input(
            "Special Day",
            min_value=0.0, max_value=1.0, value=0.0
        )

    st.divider()
    st.subheader("2. Informasi Pengunjung")

    col3, col4 = st.columns(2)

    with col3:
        Month = st.selectbox(
            "Bulan kunjungan",
            ['Feb', 'Mar', 'May', 'June', 'Jul',
             'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        )

        VisitorType = st.selectbox(
            "Jenis pengunjung",
            ['Returning_Visitor', 'New_Visitor', 'Other']
        )

        Weekend = st.selectbox(
            "Kunjungan akhir pekan?",
            [False, True],
            format_func=lambda x: "Ya" if x else "Tidak"
        )

        OperatingSystems = st.selectbox(
            "Operating Systems",
            list(range(1, 9))
        )

    with col4:
        Browser = st.selectbox(
            "Browser",
            list(range(1, 14))
        )

        Region = st.selectbox(
            "Region",
            list(range(1, 10))
        )

        TrafficType = st.selectbox(
            "Traffic Type",
            list(range(1, 21))
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Prediksi Pembelian",
        use_container_width=True
    )

# Proses prediksi
if submitted:

    data_pengunjung = pd.DataFrame([{
        'Administrative': Administrative,
        'Administrative_Duration': Administrative_Duration,
        'Informational': Informational,
        'Informational_Duration': Informational_Duration,
        'ProductRelated': ProductRelated,
        'ProductRelated_Duration': ProductRelated_Duration,
        'BounceRates': BounceRates,
        'ExitRates': ExitRates,
        'PageValues': PageValues,
        'SpecialDay': SpecialDay,
        'Month': Month,
        'OperatingSystems': OperatingSystems,
        'Browser': Browser,
        'Region': Region,
        'TrafficType': TrafficType,
        'VisitorType': VisitorType,
        'Weekend': Weekend
    }])

    hasil = model.predict(data_pengunjung)[0]

    st.divider()
    st.subheader("3. Hasil Prediksi AI")

    if hasil == True:
        st.success(
            "PREDIKSI: PENGUNJUNG BERPOTENSI MELAKUKAN PEMBELIAN"
        )
    else:
        st.warning(
            "PREDIKSI: PENGUNJUNG DIPREDIKSI TIDAK MELAKUKAN PEMBELIAN"
        )

    st.caption(
        "Hasil merupakan prediksi berdasarkan pola dataset "
        "Online Shoppers, bukan kepastian transaksi."
    )
