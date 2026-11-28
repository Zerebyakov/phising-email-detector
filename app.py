
import streamlit as st

from src.prediction import load_model, predict_email


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 850px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -1px;
        margin-bottom: 0.3rem;
    }

    .subtitle {
        color: #777;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .result-card {
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.3);
        margin-top: 1rem;
    }

    .result-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .small-note {
        color: #888;
        font-size: 0.85rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Phishing Email Detector</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
        Analisis email untuk mengidentifikasi indikasi
        pesan phishing menggunakan Machine Learning.
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# MODEL STATUS
# ==========================================

try:
    model = get_model()
    st.success("Model berhasil dimuat.")
except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()


# ==========================================
# INPUT FORM
# ==========================================

st.subheader("Email Analysis")

with st.form("email_detection_form"):

    subject = st.text_input(
        "Subject",
        placeholder="Masukkan subjek email...",
    )

    body = st.text_area(
        "Email Content",
        placeholder="Tempelkan isi email yang ingin dianalisis...",
        height=250,
    )

    submitted = st.form_submit_button(
        "Analyze Email",
        use_container_width=True,
    )


# ==========================================
# PREDICTION
# ==========================================

if submitted:

    if not subject.strip() and not body.strip():
        st.warning(
            "Masukkan subjek atau isi email terlebih dahulu."
        )

    else:
        try:
            with st.status(
                "Sedang menganalisis email...",
                expanded=True
            ) as status:

                st.write("Memproses teks email...")

                result = predict_email(
                    subject=subject,
                    body=body,
                    model=model,
                )

                st.write("Menghitung probabilitas phishing...")

                status.update(
                    label="Analisis berhasil diselesaikan.",
                    state="complete",
                    expanded=False
                )            
            

            st.divider()
            st.subheader("Analysis Result")

            score = result["phishing_score"]
            threshold = result["threshold"]
            
            if result["prediction"] == 1:

                st.error("Indikasi phishing/spam terdeteksi")

                st.markdown(
                    """
                    <div class="result-card">
                        <div class="result-title" style="color:#F87171;">
                            POSITIVE CLASS DETECTED
                        </div>
                        <div class="result-description">
                            Email ini memiliki karakteristik yang
                            sesuai dengan kelas positif pada dataset
                            eksperimen (phishing/spam).
                            Periksa pengirim, tautan, dan permintaan
                            informasi sensitif sebelum mengambil tindakan.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.success("Diprediksi sebagai benign/legitimate")

                st.markdown(
                    """
                    <div class="result-card">
                        <div class="result-title" style="color:#4ADE80;">
                            BENIGN / LEGITIMATE
                        </div>
                        <div class="result-description">
                            Email ini tidak melewati threshold kelas
                            positif model. Hasil ini bukan jaminan
                            bahwa email sepenuhnya aman.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("### Prediction Confidence")

            score = result["phishing_score"]
            threshold = result["threshold"]

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    label="Positive-Class Score (Phishing/Spam)",
                    value=f"{score * 100:.2f}%"
                )

            with col2:
                st.metric(
                    label="Classification Threshold",
                    value=f"{threshold * 100:.2f}%"
                )

            st.progress(
                min(max(score, 0.0), 1.0),
                text="Phishing probability"
            )

            st.caption(
                f"Raw score: {score:.6f} | "
                f"Threshold: {threshold:.6f}"
            )

            st.info(
                "Hasil ini merupakan indikasi berdasarkan model "
                "eksperimental, bukan jaminan keamanan email. "
                "Email yang dinyatakan Non-Phishing tetap perlu "
                "diperiksa jika memiliki tanda mencurigakan."
            )

        except Exception as error:
            st.error(f"Terjadi kesalahan saat prediksi: {error}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="small-note">
        Phishing Email Detection Prototype
        <br>
        Machine Learning • TF-IDF • Information Gain • Random Forest
    </div>
    """,
    unsafe_allow_html=True,
)
