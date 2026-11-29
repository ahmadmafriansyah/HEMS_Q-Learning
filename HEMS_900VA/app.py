"""Dashboard HEMS batas VA yang dipilih. Jalankan dengan python -m streamlit run app.py."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import Appliance, HomeEnvironment, QLearningAgent, clock_label


st.set_page_config(page_title="HEMS · batas VA yang dipilih", page_icon="⚡", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {font-family: 'DM Sans', sans-serif;}
.stApp {background: #f5f7f9; color: #172c3b;}
[data-testid="stSidebar"] {background: #edf1f4;}
[data-testid="stMetric"] {background: #fff; padding: 16px; border: 1px solid #dce4e9; border-radius: 12px;}
[data-testid="stExpander"] {background: #fff; border-radius: 12px;}
.block-container {padding-top: 2rem; max-width: 1500px;}
</style>
""", unsafe_allow_html=True)


DEFAULTS = [
    ("Kipas", 45.0, 0.80, 3, False, (480, 720), (1080, 1380)),
    ("TV", 60.0, 0.90, 2, False, (420, 480), (1080, 1200)),
    ("Rice cooker", 300.0, 1.00, 5, True, (360, 420), (1050, 1110)),
    ("Lampu", 36.0, 0.90, 5, False, (300, 360), (1080, 1380)),
    ("Charger laptop", 65.0, 0.90, 4, False, (540, 660), (1140, 1260)),
    ("Charger HP", 15.0, 0.80, 2, False, (360, 420), (1200, 1320)),
    ("AC ½ PK", 450.0, 0.85, 1, False, (720, 900), (1080, 1320)),
]
COLORS = {"Tanpa optimasi (permintaan)": "#8696a6", "Q-learning": "#008a75"}


def rupiah(value):
    return "Rp " + f"{value:,.0f}".replace(",", ".")


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def chart_layout(figure, y_title):
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, sans-serif", color="#172c3b"),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=-0.22),
        xaxis_title="Waktu", yaxis_title=y_title,
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="#e7edf0")
    return figure


def input_interval(label, defaults, key):
    start_col, end_col = st.columns(2)
    with start_col:
        start = st.selectbox(
            f"Mulai {label}", list(range(0, 1440, 15)),
            index=defaults[0] // 15, format_func=clock_label, key=f"{key}_start",
        )
    with end_col:
        end = st.selectbox(
            f"Selesai {label}", list(range(0, 1441, 15)),
            index=defaults[1] // 15, format_func=clock_label, key=f"{key}_end",
        )
    return (start, end)


st.title("HEMS batas VA yang dipilih")
st.write("Atur kebutuhan listrik rumah tangga, latih Q-learning, lalu periksa layanan beban dan biaya energinya.")

with st.sidebar:
    st.header("Pengaturan simulasi")
    capacity_va = st.number_input("Batas daya semu (VA)", min_value=1.0, value=900.0, step=50.0,)
    tariff = st.number_input("Tarif energi (Rp/kWh)", min_value=0.0, value=1352.0, step=1.0)
    days = st.number_input("Hari dalam estimasi bulanan", min_value=1, max_value=31, value=30, step=1)
    st.caption("Estimasi bulanan mengulang satu profil harian sebanyak jumlah hari yang dipilih.")
    extra = st.number_input("Jumlah jenis beban tambahan", min_value=0, max_value=3, value=0, step=1)
    st.divider()
    st.subheader("Pelatihan Q-learning")
    episodes = st.number_input("Episode pelatihan", min_value=100, max_value=50000, value=2000, step=100)
    seed = st.number_input("Seed", min_value=0, max_value=2147483647, value=42, step=1)
    learning_rate = st.slider("Learning rate α", 0.01, 1.0, 0.15, 0.01)
    gamma = st.slider("Discount factor γ", 0.0, 1.0, 0.95, 0.01)
    st.caption("Resolusi waktu 15 menit. Eksplorasi ε turun dari 1,00 ke 0,02. Evaluasi memakai aksi greedy.")

with st.expander("Cara membaca model dan hasil"):
    st.markdown("""
    - Jadwal input menjadi acuan permintaan. Agen boleh membatasi beban dalam jadwal itu ketika permintaan melebihi batas VA yang dipilih.
    - Prioritas 5 memiliki bobot tertinggi. Pilihan **Wajib ON** menjadikan layanan beban sebagai batas keras.
    - Beban di luar rentang permintaan tetap OFF. Ketika seluruh permintaan muat dalam kapasitas, semuanya dilayani.
    - Daya input dan faktor daya dianggap konstan selama ON. Perhitungan kapasitas memakai jumlah W/PF tiap unit sebagai pendekatan VA konservatif.
    - Tarif tetap membuat biaya mengikuti energi yang terpakai. Pengurangan biaya ditampilkan bersama durasi layanan yang berkurang.
    - Profil awal yang melewati batas VA yang dipilih adalah permintaan teoretis. Grafik menandai pelanggaran kapasitasnya.
    - Model ini menggunakan kondisi tunak per slot. Arus awal motor, termostat AC, serta perbedaan mode memasak dan menghangatkan rice cooker belum dimodelkan.
    """)

st.subheader("Beban dan jadwal permintaan")
st.info("Angka daya, faktor daya, prioritas, dan jadwal awal adalah contoh simulasi. Ubah sesuai data peralatan Anda. Masukkan daya listrik input dalam watt, termasuk untuk AC ½ PK.")
st.caption("Dua interval digabung tanpa menghitung tumpang tindih dua kali. Jam selesai bersifat eksklusif. Contoh 22:00–06:00 melintasi tengah malam dan 00:00–24:00 berarti sehari penuh.")

defaults = DEFAULTS + [
    (f"Beban tambahan {i + 1}", 50.0, 1.0, 2, False, (480, 600), (1080, 1200))
    for i in range(extra)
]
appliances = []
columns = st.columns(2)
for index, default in enumerate(defaults):
    name_default, watts_default, pf_default, priority_default, protected_default, first, second = default
    with columns[index % 2]:
        with st.expander(name_default, expanded=index == 0):
            active = st.checkbox("Gunakan beban ini", value=True, key=f"active_{index}")
            name = st.text_input("Nama beban", value=name_default, key=f"name_{index}")
            left, middle, right = st.columns(3)
            with left:
                watts = st.number_input("Daya/unit (W)", min_value=1.0, max_value=10000.0, value=watts_default, step=1.0, key=f"watts_{index}")
            with middle:
                quantity = st.number_input("Jumlah unit", min_value=1, max_value=30, value=1, step=1, key=f"quantity_{index}")
            with right:
                pf = st.number_input("Faktor daya", min_value=0.1, max_value=1.0, value=pf_default, step=0.01, key=f"pf_{index}")
            st.caption(f"Total beban saat ON · {watts * quantity:.1f} W · {watts * quantity / pf:.1f} VA (pendekatan konservatif)")
            priority = st.select_slider("Prioritas (5 tertinggi)", options=[1, 2, 3, 4, 5], value=priority_default, key=f"priority_{index}")
            protected = st.checkbox("Wajib ON selama jadwal", value=protected_default, key=f"protected_{index}", help="Beban ini wajib dilayani pada semua slot permintaan. Kombinasi wajib yang melebihi kapasitas akan ditolak.")
            first_interval = input_interval("interval 1", first, f"interval1_{index}")
            use_second = st.checkbox("Gunakan interval kedua", value=True, key=f"second_{index}")
            intervals = [first_interval]
            if use_second:
                intervals.append(input_interval("interval 2", second, f"interval2_{index}"))
            if active:
                appliances.append(Appliance(name.strip(), watts, pf, int(quantity), priority, tuple(intervals), protected))

settings = {
    "appliances": [asdict(a) for a in appliances], "tariff": tariff,
    "capacity_va": capacity_va, "days": int(days), "episodes": int(episodes),
    "seed": int(seed), "learning_rate": learning_rate, "gamma": gamma,
}
signature = json.dumps(settings, sort_keys=True)
try:
    environment = HomeEnvironment(appliances, capacity_va=capacity_va, tariff=tariff)
except ValueError as error:
    st.error(str(error))
    st.stop()

baseline_va = environment.requested @ environment.va
overload_hours = float(np.sum(baseline_va > capacity_va + 1e-9) * environment.dt)
baseline_kwh = float(np.sum(environment.requested @ environment.powers) / 1000 * environment.dt)
preview_left, preview_mid, preview_right = st.columns(3)
preview_left.metric("Energi permintaan / hari", f"{baseline_kwh:.3f} kWh")
preview_mid.metric("Puncak permintaan", f"{baseline_va.max():.1f} VA")
preview_right.metric( f"Durasi permintaan > {capacity_va:.0f} VA", f"{overload_hours:.2f} jam/hari", )
if overload_hours == 0:
    st.success("Seluruh jadwal muat dalam batas VA yang dipilih. Semua permintaan akan dilayani dan biaya Q-learning akan sama dengan biaya awal.")
else:
    st.warning("Jadwal awal melebihi kapasitas pada sebagian waktu. Biaya awal merupakan biaya teoretis apabila seluruh permintaan dilayani. Periksa durasi layanan yang berkurang setelah optimasi.")

if st.button("Jalankan Q-learning", type="primary"):
    progress_bar = st.progress(0.0, text="Melatih kebijakan beban…")
    agent = QLearningAgent(environment, learning_rate, gamma, int(seed))
    history = agent.train(int(episodes), progress=lambda value: progress_bar.progress(value, text="Melatih kebijakan beban…"))
    results = agent.evaluate()
    results.update({"history": history, "settings": settings, "signature": signature, "states": len(agent.q_table)})
    st.session_state["results"] = results
    progress_bar.empty()

if "results" not in st.session_state:
    st.stop()

results = st.session_state["results"]
if results["signature"] != signature:
    st.warning("Konfigurasi telah berubah. Hasil di bawah masih memakai konfigurasi pelatihan sebelumnya. Klik Jalankan Q-learning untuk memperbarui hasil.")

profile = results["profile"]
saved = results["settings"]
days_result = saved["days"]
baseline_cost = float(profile["Biaya awal (Rp)"].sum())
optimized_cost = float(profile["Biaya Q-learning (Rp)"].sum())
cost_reduction = baseline_cost - optimized_cost
total_requested = float(results["duration"]["Diminta (jam/hari)"].sum())
total_served = float(results["duration"]["ON (jam/hari)"].sum())
service_percent = 100 * total_served / total_requested if total_requested else 100

st.divider()
st.subheader("Hasil evaluasi kebijakan")
st.caption(f"Tarif {rupiah(saved['tariff'])}/kWh · estimasi {days_result} hari · {saved['episodes']} episode · seed {saved['seed']} · {saved['capacity_va']:.0f} VA")
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Biaya awal / bulan", rupiah(baseline_cost * days_result))
metric2.metric("Biaya Q-learning / bulan", rupiah(optimized_cost * days_result))
metric3.metric("Pengurangan biaya / bulan", rupiah(cost_reduction * days_result))
metric4.metric("Durasi layanan terpenuhi", f"{service_percent:.1f}%")
st.caption("Persentase layanan memakai jumlah jam ON seluruh jenis beban dibanding jam yang diminta. Detail tiap beban tersedia pada tabel layanan. Biaya mencakup komponen energi saja.")

tab_cost, tab_schedule, tab_service, tab_training, tab_method = st.tabs([
    "Daya & biaya", "Jadwal ON/OFF", "Layanan tiap beban", "Pelatihan", "Metode & unduhan"
])

with tab_cost:
    st.write("**Daya semu sepanjang hari**")
    fig_power = go.Figure()
    for column, label, color in [
        ("VA awal", "Tanpa optimasi (permintaan)", COLORS["Tanpa optimasi (permintaan)"]),
        ("VA Q-learning", "Q-learning", COLORS["Q-learning"]),
    ]:
        fig_power.add_trace(go.Scatter(x=profile["Mulai"], y=profile[column], name=label, mode="lines", line=dict(color=color, shape="hv")))
    fig_power.add_hline( y=saved["capacity_va"], line_dash="dash", line_color="#c74b45", annotation_text=f"Batas {saved['capacity_va']:.0f} VA", )
    st.plotly_chart(chart_layout(fig_power, "Daya semu konservatif (VA)"), width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Biaya kumulatif harian**")
        cumulative = go.Figure()
        for column, label, color in [
            ("Biaya awal (Rp)", "Tanpa optimasi (permintaan)", COLORS["Tanpa optimasi (permintaan)"]),
            ("Biaya Q-learning (Rp)", "Q-learning", COLORS["Q-learning"]),
        ]:
            cumulative.add_trace(go.Scatter(x=["00:00"] + profile["Selesai"].tolist(), y=np.r_[0, profile[column].cumsum()], name=label, line=dict(color=color)))
        st.plotly_chart(chart_layout(cumulative, "Biaya kumulatif (Rp)"), width="stretch")
    with col2:
        st.write(f"**Perbandingan biaya {days_result} hari**")
        comparison = pd.DataFrame({"Metode": list(COLORS), "Biaya (Rp)": [baseline_cost * days_result, optimized_cost * days_result]})
        bar = px.bar(comparison, x="Metode", y="Biaya (Rp)", color="Metode", color_discrete_map=COLORS, text_auto=".0f")
        chart_layout(bar, "Biaya energi (Rp)")
        bar.update_layout(xaxis_title=None, showlegend=False)
        st.plotly_chart(bar, width="stretch")
    st.write("**Biaya dan energi setiap 15 menit**")
    st.dataframe(profile.round(3), hide_index=True, width="stretch")

with tab_schedule:
    st.write("**Status beban setiap 15 menit**")
    st.caption("ON berarti dilayani. OFF · dibatasi berarti ada permintaan yang diputus. OFF · di luar jadwal berarti beban memang tidak diminta.")
    st.dataframe(results["schedule"].round(3), hide_index=True, width="stretch")
    st.write("**Rentang waktu beban hidup setelah optimasi**")
    st.dataframe(results["intervals"], hide_index=True, width="stretch")
    st.caption("Rentang yang melintasi batas hari ditampilkan sebagai dua bagian pada 00:00 dan 24:00.")
    st.download_button("Unduh tabel ON/OFF (CSV)", csv_bytes(results["schedule"]), "jadwal_on_off.csv", "text/csv")

with tab_service:
    duration = results["duration"].copy()
    duration["Diminta (jam/bulan)"] = duration["Diminta (jam/hari)"] * days_result
    duration["ON (jam/bulan)"] = duration["ON (jam/hari)"] * days_result
    duration["Tidak terlayani (jam/bulan)"] = duration["Tidak terlayani (jam/hari)"] * days_result
    st.write("**Durasi permintaan dan layanan aktual**")
    st.dataframe(duration.round(3), hide_index=True, width="stretch")
    st.download_button("Unduh layanan beban (CSV)", csv_bytes(duration), "layanan_beban.csv", "text/csv")
    service_chart = duration.melt(id_vars="Beban", value_vars=["Diminta (jam/hari)", "ON (jam/hari)"], var_name="Jenis", value_name="Jam")
    fig = px.bar(service_chart, x="Beban", y="Jam", color="Jenis", barmode="group", color_discrete_sequence=["#8696a6", "#008a75"])
    chart_layout(fig, "Durasi (jam/hari)")
    fig.update_layout(xaxis_title=None)
    st.plotly_chart(fig, width="stretch")

with tab_training:
    history = results["history"]
    window = min(50, len(history))
    reward_plot = go.Figure()
    reward_plot.add_trace(go.Scatter(x=history["Episode"], y=history["Reward"], name="Reward tiap episode", line=dict(color="#b8c9d4", width=1)))
    reward_plot.add_trace(go.Scatter(x=history["Episode"], y=history["Reward"].rolling(window, min_periods=1).mean(), name=f"Rata-rata {window} episode", line=dict(color="#008a75", width=2)))
    chart_layout(reward_plot, "Reward")
    reward_plot.update_layout(xaxis_title="Episode")
    st.plotly_chart(reward_plot, width="stretch")
    st.caption("Kurva pelatihan mencakup eksplorasi. Grafik biaya dan tabel jadwal memakai evaluasi greedy sesudah pelatihan. Kurva yang stabil belum menjamin solusi optimum global.")

with tab_method:
    st.markdown("""
    **Keadaan agen** memuat slot waktu dan kombinasi ON/OFF pada slot sebelumnya. Satu episode terdiri dari 96 slot.

    **Aksi agen** adalah kombinasi ON/OFF untuk beban yang diminta. Penyaring aksi menegakkan batas VA yang dipilih dan beban wajib ON. Saat kapasitas cukup, seluruh permintaan dipenuhi.

    **Reward** menggabungkan penalti layanan yang hilang, biaya energi ternormalisasi, dan pergantian status selama permintaan berlangsung. Bobot prioritas 1–5 adalah 1, 2, 4, 8, dan 16. Prioritas merupakan bobot penalti. Pilihan Wajib ON menyediakan jaminan layanan keras.
    """)
    st.latex(r"r_t=-10\Delta t\sum_i 2^{p_i-1}(d_{i,t}-u_{i,t})-0.1\frac{C_t}{C_{ref}}-0.25N_{switch,t}")
    st.caption("Δt = 0,25 jam. d = permintaan, u = status dilayani, p = prioritas. Cref adalah nilai acuan normalisasi biaya yang digunakan dalam model. Pergantian status hanya dihitung untuk permintaan yang berlanjut dari slot sebelumnya.")
    st.latex(r"E_t=\frac{\sum_i n_iP_i u_{i,t}}{1000}\Delta t,\qquad C_t=E_t\times tarif")
    st.latex( rf"\sum_i\frac{{n_iP_i}}{{PF_i}}u_{{i,t}}" rf"\leq {saved['capacity_va']:g}\;\mathrm{{VA}}" )
    st.markdown("""
    Beban memakai daya input konstan dan profil harian berulang. Jadwal masukan tetap menjadi acuan. Energi yang tidak dilayani tidak dipindahkan ke jam lain. Evaluasi menggunakan hari representatif yang sama dengan pelatihan, sehingga pengujian generalisasi memerlukan skenario tambahan.

    Dasar proyek berasal dari [Q-Learning-Smart-Home-Energy-Optimizer](https://github.com/Dhanshree017/Q-Learning-Smart-Home-Energy-Optimizer). Versi ini menggunakan konfigurasi manual tujuh beban dan keputusan ON/OFF per beban.
    """)
    st.download_button("Unduh konfigurasi (JSON)", json.dumps(saved, indent=2, ensure_ascii=False), "konfigurasi_hems.json", "application/json")
    st.download_button("Unduh profil daya dan biaya (CSV)", csv_bytes(profile), "perbandingan_daya_biaya.csv", "text/csv")
    st.download_button("Unduh riwayat pelatihan (CSV)", csv_bytes(results["history"]), "riwayat_q_learning.csv", "text/csv")
