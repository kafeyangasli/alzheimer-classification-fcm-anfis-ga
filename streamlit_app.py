import numpy as np
import pandas as pd
import streamlit as st

from anfis_inference import EXAMPLE_PATH, LABELS, MODEL_NAMES, Model, read_expression
from anfis_plots import gaussian_figure, membership_figure, pca_figure


@st.cache_resource
def load_model():
    return Model.load()


def format_number(value, decimals=4):
    return f"{value:.{decimals}f}".replace(".", ",")


def main():
    st.set_page_config(page_title="Sistem Klasifikasi Alzheimer", layout="wide")
    st.title("Sistem Klasifikasi Alzheimer")
    st.caption("Klasifikasi penyakit Alzheimer berdasarkan ekspresi gen darah menggunakan FCM–ANFIS.")

    try:
        model = load_model()
    except (OSError, ValueError, KeyError):
        st.error("Parameter model belum tersedia. Jalankan python prepare_streamlit_data.py.")
        return
    example = EXAMPLE_PATH.read_bytes() if EXAMPLE_PATH.is_file() else None

    source_options = ["Unggah file", "Contoh GSE63060"] if example is not None else ["Unggah file"]
    mode = st.radio("Sumber ekspresi", source_options, horizontal=True)
    with st.expander("Format masukan"):
        st.write(
            "Gunakan ekspresi yang sudah dinormalisasi pada skala yang sebanding dengan GSE63060 "
            "dan ID probe Illumina GPL6947. Sertakan 800 ID probe yang dipakai model. "
            "Letakkan ID probe di kolom pertama dan nilai tiap sampel di kolom berikutnya. "
            "Format dengan ID probe sebagai judul kolom juga didukung."
        )
        st.caption("CSV, TSV, TXT bertab, dan berkas gzip. Nilai kosong diisi dengan median data pengembangan.")
        if example is not None:
            st.download_button("Unduh contoh CSV", example, "contoh_ekspresi.csv", mime="text/csv")

    if mode == "Unggah file":
        uploaded = st.file_uploader("File ekspresi gen", type=["csv", "tsv", "txt", "gz"])
        if uploaded is None:
            st.info("Unggah file ekspresi atau pilih Contoh GSE63060 untuk melihat hasil inferensi.")
            return
        payload = uploaded.getvalue()
    else:
        payload = example

    try:
        expression = read_expression(payload, model.probes)
        result = model.predict(expression)
    except UnicodeDecodeError:
        st.error("Simpan file sebagai CSV atau TSV berformat UTF-8, lalu unggah kembali.")
        return
    except (OSError, EOFError):
        st.error("Berkas kompresi tidak dapat dibaca. Periksa file atau unggah CSV/TSV langsung.")
        return
    except ValueError as error:
        st.error(str(error))
        return

    selected, variant = st.columns(2)
    sample = selected.selectbox("Sampel", expression.index.tolist())
    picked_model = variant.selectbox("Varian model", MODEL_NAMES)
    i = expression.index.get_loc(sample)
    j = MODEL_NAMES.index(picked_model)
    rules = [f"R{k}" for k in range(1, len(model.centers) + 1)]
    membership = result.membership[i]
    dominant = int(membership.argmax())
    score = result.scores[i, j]
    predicted = int(score >= model.threshold)
    n_filled = int(expression.iloc[i].isna().sum())

    st.subheader("Hasil untuk sampel terpilih")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prediksi model", LABELS[predicted])
    c2.metric("Skor Sugeno", format_number(score))
    c3.metric("Klaster dominan", rules[dominant])
    c4.metric("Keanggotaan dominan", format_number(membership[dominant]))
    st.caption(
        f"Ambang klasifikasi {format_number(model.threshold, 2)} · "
        f"{len(model.probes) - n_filled}/{len(model.probes)} nilai probe tersedia · {n_filled} diisi median · "
        f"{len(result.pc[i])} skor PCA. Skor Sugeno adalah skor keputusan model."
    )

    details = pd.DataFrame({
        "Aturan": rules,
        "Jarak ke pusat": result.distances[i],
        "Keanggotaan FCM": membership,
        "Lebar Gaussian": model.widths[j],
        "Aktivasi Gaussian": result.activation[i, j],
        "Bobot ANFIS": result.rule_weights[i, j],
        "Skor lokal": result.local_scores[i, j],
        "Kontribusi": result.contributions[i, j],
    })

    clustering, activation, inference = st.tabs(["Klaster FCM", "Fungsi Gaussian", "Inferensi ANFIS"])
    with clustering:
        left, right = st.columns(2)
        left.markdown("**Derajat keanggotaan terhadap lima klaster**")
        left.pyplot(membership_figure(rules, membership, dominant), alt="Diagram batang keanggotaan FCM untuk lima klaster.")
        right.markdown("**Sampel dan pusat klaster pada PC1–PC2**")
        right.pyplot(
            pca_figure(model.centers, result.pc[i], rules, dominant),
            alt="Proyeksi sampel dan lima pusat klaster pada PC1 dan PC2.",
        )
        st.caption("Keanggotaan FCM dihitung pada seluruh ruang 10 komponen utama.")
        st.dataframe(details[["Aturan", "Jarak ke pusat", "Keanggotaan FCM"]].round(6), hide_index=True)

    with activation:
        st.pyplot(
            gaussian_figure(rules, result.distances[i], model.widths[j], result.activation[i, j]),
            width="content",
            alt="Lima kurva Gaussian dengan titik yang menandai aktivasi sampel pada tiap aturan.",
        )
        st.caption("Titik berwarna menunjukkan aktivasi tiap aturan pada jarak sampel ke pusat aturan tersebut.")
        st.dataframe(details[["Aturan", "Lebar Gaussian", "Aktivasi Gaussian", "Bobot ANFIS"]].round(6), hide_index=True)

    with inference:
        st.dataframe(details[["Aturan", "Bobot ANFIS", "Skor lokal", "Kontribusi"]].round(6), hide_index=True)
        st.caption("Jumlah kontribusi kelima aturan menghasilkan skor Sugeno yang ditampilkan di atas.")
        scores = pd.DataFrame({
            "Varian": MODEL_NAMES,
            "Skor Sugeno": result.scores[i].round(6),
            "Prediksi": LABELS[(result.scores[i] >= model.threshold).astype(int)],
        })
        st.dataframe(scores, hide_index=True)
        with st.expander("Skor komponen utama"):
            st.dataframe(pd.DataFrame(
                {"Komponen": [f"PC{k}" for k in range(1, result.pc.shape[1] + 1)], "Skor": result.pc[i]}
            ).round(6), hide_index=True)

    if len(expression) > 1:
        cluster_indices = result.membership.argmax(axis=1)
        all_labels = LABELS[(result.scores >= model.threshold).astype(int)]
        summary = pd.DataFrame({
            "Sampel": expression.index,
            "Klaster dominan": np.asarray(rules)[cluster_indices],
            "Derajat keanggotaan dominan": result.membership.max(axis=1),
            "Skor GA": result.scores[:, 0],
            "Prediksi GA": all_labels[:, 0],
            "Skor pembanding": result.scores[:, 1],
            "Prediksi pembanding": all_labels[:, 1],
        })
        st.subheader(f"Ringkasan {len(summary)} sampel")
        st.dataframe(summary.round(6), hide_index=True)
        st.download_button(
            "Unduh hasil CSV", summary.to_csv(index=False).encode("utf-8-sig"), "hasil_anfis.csv", mime="text/csv"
        )


if __name__ == "__main__":
    main()
