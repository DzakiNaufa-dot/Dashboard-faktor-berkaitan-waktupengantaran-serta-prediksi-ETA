import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analisis Waktu Pengantaran", layout="wide")
Y = "Time_taken(min)"


@st.cache_data
def baca(nama):
    return pd.read_csv(f"data/{nama}.csv")


def batang(data, x, y, judul_x, judul_y, urut="x"):
    return alt.Chart(data).mark_bar(color="#0F766E").encode(
        x=alt.X(x, title=judul_x, sort=None if urut == "x" else urut),
        y=alt.Y(y, title=judul_y))


order, hasil, fitur = (baca(n) for n in
                       ("dashboard_order", "dashboard_model", "dashboard_fitur"))

st.title("Analisis waktu pengantaran makanan")

st.sidebar.header("Filter")
st.sidebar.caption("Kategori masih berupa kode. Filter tidak mengubah halaman Model.")
df = order
for kolom, label in [("City", "Kota"), ("Road_traffic_density", "Kemacetan"),
                     ("Weatherconditions", "Cuaca"),
                     ("Type_of_vehicle", "Kendaraan")]:
    pilihan = st.sidebar.multiselect(label, sorted(order[kolom].unique()))
    if pilihan:  # kosong berarti semua
        df = df[df[kolom].isin(pilihan)]

ringkas, faktor, model = st.tabs(["Ringkasan", "Faktor operasional", "Model"])

if df.empty:
    ringkas.info("Tidak ada order untuk kombinasi filter ini. Kurangi filternya.")
    faktor.info("Tidak ada data untuk ditampilkan.")
else:
    with ringkas:
        a, b, c = st.columns(3)
        a.metric("Jumlah order", f"{len(df):,}")
        b.metric("Median waktu antar", f"{df[Y].median():.0f} menit")
        c.metric("Median jarak", f"{df['jarak_km'].median():.1f} km")
        st.subheader("Sebaran waktu antar")
        sebaran = df[Y].value_counts().rename_axis("menit").reset_index(name="order")
        st.altair_chart(batang(sebaran.sort_values("menit"), "menit:O", "order:Q",
                               "Menit", "Jumlah order"), width="stretch")
        st.subheader("Order per jam")
        per_jam = df.groupby("jam_order").size().reset_index(name="order")
        st.altair_chart(batang(per_jam, "jam_order:O", "order:Q",
                               "Jam", "Jumlah order"), width="stretch")

    with faktor:
        nama = {"Road_traffic_density": "Kemacetan", "Weatherconditions": "Cuaca",
                "multiple_deliveries": "Antar ganda"}
        k = st.selectbox("Faktor", list(nama), format_func=nama.get)
        tabel = df.groupby(k)[Y].agg(["median", "count"]).reset_index()
        st.altair_chart(batang(tabel, f"{k}:O", "median:Q",
                               f"{nama[k]} (kode)", "Median waktu antar (menit)"),
                        width="stretch")
        st.dataframe(tabel.rename(columns={k: nama[k], "median": "Median (menit)",
                                           "count": "Jumlah order"}), hide_index=True)
        st.subheader("Jarak dan waktu antar")
        st.scatter_chart(df, x="jarak_km", y=Y, x_label="Jarak garis lurus (km)",
                         y_label="Menit")

with model:
    error = hasil["aktual"] - hasil["prediksi"]
    a, b, c = st.columns(3)
    a.metric("MAE validasi", f"{error.abs().mean():.2f} menit")
    b.metric("RMSE validasi", f"{(error ** 2).mean() ** 0.5:.2f} menit")
    total = ((hasil["aktual"] - hasil["aktual"].mean()) ** 2).sum()
    c.metric("R² validasi", f"{1 - (error ** 2).sum() / total:.3f}")
    st.subheader("Aktual dan prediksi")
    st.scatter_chart(hasil, x="aktual", y="prediksi", x_label="Aktual (menit)",
                     y_label="Prediksi (menit)")
    st.subheader("Fitur yang paling membantu prediksi")
    st.altair_chart(alt.Chart(fitur).mark_bar(color="#0F766E").encode(
        x=alt.X("kenaikan_mae:Q", title="Kenaikan MAE jika diacak (menit)"),
        y=alt.Y("fitur:N", sort="-x", title=None)), width="stretch")
    st.caption("Kontribusi pada prediksi, bukan bukti sebab-akibat.")
