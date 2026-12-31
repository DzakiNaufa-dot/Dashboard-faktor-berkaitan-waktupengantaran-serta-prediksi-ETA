# Analisis Waktu Pengantaran Makanan dan Prediksi ETA

Dashboard Streamlit untuk melihat faktor yang berkaitan dengan waktu pengantaran.

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py

Untuk membuat ulang data: letakkan `updated.csv` di folder ini, lalu `python prepare_data.py`.

## Hasil model (Random Forest, data validasi 20%)
MAE 3,71 menit, RMSE 4,72 menit, R² 0,743.

## Keterbatasan
- Data observasional, sehingga tidak membuktikan sebab-akibat.
- Arti kode kategori belum diketahui.
- Jarak dihitung garis lurus (Haversine).
- Titik awal `Time_taken(min)` belum dipastikan.

## Sumber data
TODO: isi nama sumber, tautan, dan lisensinya.
