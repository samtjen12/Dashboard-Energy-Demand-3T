"""Dashboard Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia.

Tahap Deployment (CRISP-DM) penelitian MBKM WP5 – Samuel Tjen, Sistem Informasi UMN.
Jalankan: streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import (F, FITUR, MODELS, beban_puncak_mw, data_model, fitur_tahun_depan,
                       latih_semua, siapkan_fitur)

ROOT = Path(__file__).parent
HASIL = ROOT / 'data' / 'hasil'
WARNA = {'Naive': '#9AA5B1', 'Ridge': '#1F77B4', 'Random Forest': '#2CA02C', 'XGBoost': '#FF7F0E'}
WARNA_3T, WARNA_NON = '#C0392B', '#B0BEC5'
PROV_3T = ['Maluku', 'Nusa Tenggara Timur', 'Papua', 'Papua Barat']

st.set_page_config(page_title='Dashboard Energi 3T – WP5', page_icon='⚡', layout='wide')
st.markdown("""<style>
  .block-container {padding-top: 2rem; padding-bottom: 2rem;}
  div[data-testid="stMetricValue"] {font-size: 1.7rem;}
  .catatan {color:#5f6b7a; font-size:0.9rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
@st.cache_data
def muat_data():
    mentah = pd.read_csv(ROOT / 'data' / 'dataset_WP5_model.csv')
    df = siapkan_fitur(mentah)
    baca = lambda f: pd.read_csv(HASIL / f)
    return dict(df=df, data=data_model(df), cv=baca('cv_prediksi.csv'), shap=baca('shap_values.csv'),
                pred=baca('prediksi_2026.csv'), kap=baca('kapasitas_baterai_2026.csv'), kab=baca('kabupaten_ntt_2026.csv'),
                uji=baca('uji_signifikansi.csv'), ext=baca('uji_pdrb_cuaca.csv'), hp=baca('hyperparameter_per_tahun.csv'))


@st.cache_resource
def muat_model(_data):
    return latih_semua(_data)


D = muat_data()
df, data, cv = D['df'], D['data'], D['cv']
cv['APE'] = (cv.pred_GWh - cv.aktual_GWh).abs() / cv.aktual_GWh * 100


def mape(d):
    return d.APE.mean()


def fmt(x, n=1):
    return f'{x:,.{n}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def gaya(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=30), template='plotly_white',
                      legend=dict(orientation='h', yanchor='top', y=-0.2, x=0, title_text=''), font=dict(size=13),
                      title=dict(x=0, xanchor='left', font=dict(size=16)))
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('## ⚡ Energi 3T')
    st.caption('Prediksi kebutuhan energi listrik wilayah 3T Indonesia')
    hal = st.radio('Halaman', ['Ringkasan', 'Eksplorasi Data', 'Evaluasi Model', 'Explainable AI (SHAP)',
                               'Prediksi 2026 & Kapasitas', 'Kabupaten NTT', 'Simulator Prediksi', 'Tentang'],
                   label_visibility='collapsed')
    st.divider()
    st.caption('Penelitian MBKM WP5 · Samuel Tjen (00000083345)\n\nSistem Informasi, Universitas Multimedia Nusantara · 2026')


# ================================================================ 1. Ringkasan
if hal == 'Ringkasan':
    st.title('Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia')
    st.markdown('Ridge Regression, Random Forest, dan XGBoost dengan *Explainable AI* (SHAP) · '
                'data Statistik PLN 2014–2025, 32 provinsi')
    gs = cv[cv.versi == 'Grid Search']
    m_all = gs.groupby('model').apply(mape).sort_values()
    m_3t = gs[gs.is_3T == 1].groupby('model').apply(mape).sort_values()
    p3 = D['pred'][D['pred'].is_3T == 1]
    c = st.columns(4)
    c[0].metric('MAPE terbaik – 32 provinsi', f'{fmt(m_all.iloc[0], 2)}%'); c[0].caption(f'Model: {m_all.index[0]}')
    c[1].metric('MAPE terbaik – provinsi 3T', f'{fmt(m_3t.iloc[0], 2)}%'); c[1].caption(f'Model: {m_3t.index[0]}')
    c[2].metric('Kebutuhan 3T 2026', f'{fmt(p3.GWh_2026.sum(), 0)} GWh',
                f'+{fmt((p3.GWh_2026.sum() / p3.GWh_2025.sum() - 1) * 100)}% dari 2025')
    c[3].metric('Kapasitas pembangkit 3T 2026', f'{fmt(p3.kapasitas_MW.sum(), 0)} MW'); c[3].caption('Termasuk cadangan 30%')

    kiri, kanan = st.columns([3, 2])
    with kiri:
        nas = df.groupby('tahun').terjual_GWh_total.sum().reset_index()
        t3 = df[df.is_3T == 1].groupby('tahun').terjual_GWh_total.sum().reset_index()
        fig = go.Figure()
        fig.add_bar(x=nas.tahun, y=nas.terjual_GWh_total / 1000, name='Nasional (TWh)', marker_color='#CFD8DC')
        fig.add_scatter(x=t3.tahun, y=t3.terjual_GWh_total, name='4 provinsi 3T (GWh)', yaxis='y2',
                        line=dict(color=WARNA_3T, width=3), mode='lines+markers')
        fig.update_layout(title='Konsumsi listrik terjual 2014–2025', yaxis=dict(title='TWh nasional'),
                          yaxis2=dict(title='GWh 3T', overlaying='y', side='right', showgrid=False))
        st.plotly_chart(gaya(fig), width='stretch')
    with kanan:
        t = pd.DataFrame({'32 provinsi': gs.groupby('model').apply(mape), 'Provinsi 3T': gs[gs.is_3T == 1].groupby('model').apply(mape)})
        nv = cv[cv.model == 'Naive']
        t.loc['Naive (pembanding)'] = [mape(nv), mape(nv[nv.is_3T == 1])]
        st.markdown('**MAPE uji *rolling-origin* 2021–2025 (setelah Grid Search)**')
        st.dataframe(t.style.highlight_min(axis=0, color='#D5F5E3').format('{:.2f}'), width='stretch')
        st.markdown('<p class="catatan">Ketiga model lebih akurat dari Naive dan setara secara statistik '
                    '(Friedman p = 0,031; tidak ada pasangan berbeda signifikan setelah koreksi Bonferroni).</p>',
                    unsafe_allow_html=True)

    st.subheader('Alur penelitian (CRISP-DM)')
    tahap = [('1. Business Understanding', 'Elektrifikasi 3T tertinggal; prakiraan RUPTL dapat meleset > 10%.'),
             ('2. Data Understanding', 'Statistik PLN, BPS, NASA POWER, Perpres 63/2020.'),
             ('3. Data Preparation', 'Target pertumbuhan kWh; 8 fitur lag-1; 312 baris.'),
             ('4. Modeling', 'Ridge, Random Forest, XGBoost; Grid Search bersarang.'),
             ('5. Evaluation', 'MAPE, Wilcoxon/Friedman, SHAP, uji PDRB & cuaca.'),
             ('6. Deployment', 'Dashboard ini: prediksi 2026, kapasitas, simulator.')]
    cols = st.columns(6)
    for col, (j, d) in zip(cols, tahap):
        col.markdown(f'**{j}**  \n<span class="catatan">{d}</span>', unsafe_allow_html=True)


# ================================================================ 2. Eksplorasi Data
elif hal == 'Eksplorasi Data':
    st.title('Eksplorasi Data')
    st.caption('Dataset: 32 provinsi × 2014–2025 (384 baris). Provinsi 3T = minimal 5 kabupaten tertinggal (Perpres 63/2020).')
    IND = {'Energi terjual (GWh)': 'terjual_GWh_total', 'Jumlah pelanggan': 'pelanggan_total',
           'Rasio elektrifikasi (%)': 'rasio_elektrifikasi_pct', 'kWh per pelanggan rumah tangga': 'kWh_per_pelanggan_RT',
           'Pertumbuhan kWh (%)': 'growth', 'Porsi rumah tangga (%)': 'share_RT', 'Porsi industri (%)': 'share_industri',
           'Suhu rata-rata (°C)': 'suhu_avg_C', 'Curah hujan (mm/hari)': 'curah_hujan_mm_hari'}
    c1, c2 = st.columns([1, 2])
    ind = c1.selectbox('Indikator', list(IND))
    semua = sorted(df.provinsi.unique())
    pilih = c2.multiselect('Provinsi', semua, default=PROV_3T)
    col = IND[ind]
    d = df[df.provinsi.isin(pilih)].copy()
    if col in ('growth', 'share_RT', 'share_industri'):
        d[col] = d[col] * 100
    fig = px.line(d, x='tahun', y=col, color='provinsi', markers=True, labels={col: ind, 'tahun': 'Tahun'},
                  title=f'{ind} per provinsi')
    st.plotly_chart(gaya(fig, 420), width='stretch')

    a, b = st.columns(2)
    with a:
        r = df[df.tahun == 2025].assign(Kelompok=lambda x: np.where(x.is_3T == 1, 'Provinsi 3T', 'Non-3T'))
        fig = px.bar(r.sort_values('rasio_elektrifikasi_pct'), x='rasio_elektrifikasi_pct', y='provinsi', color='Kelompok',
                     color_discrete_map={'Provinsi 3T': WARNA_3T, 'Non-3T': WARNA_NON}, orientation='h',
                     labels={'rasio_elektrifikasi_pct': 'Rasio elektrifikasi 2025 (%)', 'provinsi': ''},
                     title='Rasio elektrifikasi 2025')
        st.plotly_chart(gaya(fig, 720), width='stretch')
    with b:
        g = df[df.tahun >= 2016].assign(Kelompok=lambda x: np.where(x.is_3T == 1, 'Provinsi 3T', 'Non-3T'),
                                        pertumbuhan=lambda x: x.growth * 100)
        fig = px.box(g, x='tahun', y='pertumbuhan', color='Kelompok', color_discrete_map={'Provinsi 3T': WARNA_3T, 'Non-3T': WARNA_NON},
                     labels={'pertumbuhan': 'Pertumbuhan kWh (%)', 'tahun': 'Tahun'}, title='Sebaran pertumbuhan kWh per tahun')
        st.plotly_chart(gaya(fig, 360), width='stretch')
        corr = data[F + ['growth']].corr()['growth'].drop('growth').rename(index=FITUR).sort_values()
        fig = px.bar(corr, orientation='h', labels={'value': 'Korelasi dengan pertumbuhan', 'index': ''},
                     title='Korelasi fitur dengan target', color=corr.values > 0,
                     color_discrete_map={True: '#1F77B4', False: '#E67E22'})
        st.plotly_chart(gaya(fig, 340).update_layout(showlegend=False), width='stretch')
    with st.expander('Lihat data mentah'):
        st.dataframe(df[df.provinsi.isin(pilih)].iloc[:, :22], width='stretch')


# ================================================================ 3. Evaluasi Model
elif hal == 'Evaluasi Model':
    st.title('Evaluasi Model')
    st.caption('Validasi rolling-origin: model dilatih hanya dengan tahun sebelumnya, lalu diuji pada tahun 2021, 2022, …, 2025 '
               '(32 provinsi × 5 tahun = 160 prediksi per model).')
    cakupan = st.radio('Cakupan', ['32 provinsi', 'Provinsi 3T saja'], horizontal=True)
    c = cv if cakupan == '32 provinsi' else cv[cv.is_3T == 1]

    tab = (c.groupby(['model', 'versi']).apply(lambda d: pd.Series({
        'MAPE (%)': mape(d), 'MAE (GWh)': (d.pred_GWh - d.aktual_GWh).abs().mean(),
        'RMSE (GWh)': np.sqrt(((d.pred_GWh - d.aktual_GWh) ** 2).mean()), 'Galat < 5% (%)': (d.APE < 5).mean() * 100}))
        .reset_index())
    a, b = st.columns([3, 2])
    with a:
        fig = px.bar(tab, x='model', y='MAPE (%)', color='versi', barmode='group', text_auto='.2f',
                     category_orders={'model': ['Naive'] + MODELS}, color_discrete_sequence=['#B0BEC5', '#1F4E79'],
                     title=f'MAPE default vs Grid Search – {cakupan}')
        st.plotly_chart(gaya(fig), width='stretch')
    with b:
        st.markdown('**Ringkasan metrik**')
        st.dataframe(tab.round(2), hide_index=True, width='stretch')

    a, b = st.columns(2)
    with a:
        per = c[c.versi.eq('Grid Search') | c.model.eq('Naive')].groupby(['tahun_uji', 'model']).apply(mape).rename('MAPE').reset_index()
        fig = px.line(per, x='tahun_uji', y='MAPE', color='model', markers=True, color_discrete_map=WARNA,
                      labels={'tahun_uji': 'Tahun uji', 'MAPE': 'MAPE (%)'}, title='MAPE per tahun uji')
        st.plotly_chart(gaya(fig), width='stretch')
    with b:
        g = c[c.versi.eq('Grid Search') | c.model.eq('Naive')]
        fig = px.box(g, x='model', y='APE', color='model', color_discrete_map=WARNA, points='outliers',
                     category_orders={'model': ['Naive'] + MODELS}, hover_data=['provinsi', 'tahun_uji'],
                     labels={'APE': 'Galat absolut (%)', 'model': ''}, title='Sebaran galat per prediksi')
        st.plotly_chart(gaya(fig).update_layout(showlegend=False), width='stretch')

    st.subheader('Aktual vs prediksi per provinsi')
    p = st.selectbox('Provinsi', sorted(cv.provinsi.unique()), index=sorted(cv.provinsi.unique()).index('Nusa Tenggara Timur'))
    d = cv[(cv.provinsi == p) & (cv.versi.eq('Grid Search') | cv.model.eq('Naive'))]
    fig = go.Figure()
    akt = df[(df.provinsi == p) & (df.tahun >= 2018)]
    fig.add_scatter(x=akt.tahun, y=akt.terjual_GWh_total, name='Aktual', mode='lines+markers', line=dict(color='black', width=3))
    for m in ['Naive'] + MODELS:
        dm = d[d.model == m]
        fig.add_scatter(x=dm.tahun_uji, y=dm.pred_GWh, name=m, mode='lines+markers',
                        line=dict(color=WARNA[m], dash='dot' if m == 'Naive' else 'solid'))
    fig.update_layout(title=f'{p}: energi terjual aktual vs prediksi (GWh)', xaxis_title='Tahun', yaxis_title='GWh')
    st.plotly_chart(gaya(fig, 400), width='stretch')
    st.dataframe(d.pivot_table(index='tahun_uji', columns='model', values='APE').round(2)
                 .rename_axis('Galat (%)'), width='stretch')

    a, b = st.columns(2)
    with a:
        st.subheader('Uji signifikansi')
        u = D['uji'].rename(columns={'uji': 'Uji', 'p_value': 'p-value', 'alpha': 'α', 'signifikan': 'Signifikan'})
        st.dataframe(u, hide_index=True, width='stretch')
        st.markdown('<p class="catatan">Wilcoxon untuk 2 model, Friedman untuk 3 model; α dikoreksi Bonferroni (0,05/3 ≈ 0,0167).</p>',
                    unsafe_allow_html=True)
    with b:
        st.subheader('Hyperparameter terbaik per tahun uji')
        st.dataframe(D['hp'], hide_index=True, width='stretch')
    st.subheader('Uji tambahan: apakah PDRB atau cuaca menambah akurasi?')
    e = D['ext']
    fig = px.bar(e, x='konfigurasi', y='MAPE_%', color='model', barmode='group', color_discrete_map=WARNA, text_auto='.2f',
                 category_orders={'konfigurasi': ['8 fitur (utama)', '+ PDRB tahun lalu', '+ PDRB tahun sama', '+ cuaca tahun lalu',
                                                  '+ perubahan cuaca tahun berjalan']},
                 labels={'MAPE_%': 'MAPE (%)', 'konfigurasi': ''})
    fig.update_yaxes(range=[2.6, 3.2])
    st.plotly_chart(gaya(fig, 360), width='stretch')
    st.markdown('<p class="catatan">PDRB tidak signifikan (p terkecil 0,145). Perubahan suhu & hujan tahun berjalan signifikan '
                '(p 0,003–0,016), tetapi belum diketahui saat memprediksi, sehingga dipakai sebagai skenario.</p>',
                unsafe_allow_html=True)


# ================================================================ 4. SHAP
elif hal == 'Explainable AI (SHAP)':
    st.title('Explainable AI (SHAP)')
    st.caption('SHAP menghitung kontribusi tiap fitur terhadap prediksi pertumbuhan kWh. SHAP menjelaskan pola model, bukan sebab-akibat.')
    sh = D['shap']
    imp = sh.assign(a=sh.shap.abs()).groupby(['model', 'fitur']).a.mean().reset_index()
    imp['porsi_%'] = imp.a / imp.groupby('model').a.transform('sum') * 100
    urut = imp[imp.model == 'XGBoost'].sort_values('porsi_%').fitur.tolist()
    fig = px.bar(imp, x='porsi_%', y='fitur', color='model', barmode='group', orientation='h', color_discrete_map=WARNA,
                 category_orders={'fitur': urut[::-1]}, labels={'porsi_%': 'Porsi kepentingan (% dari total |SHAP|)', 'fitur': ''},
                 title='Kepentingan fitur – tiga model teroptimasi')
    st.plotly_chart(gaya(fig, 460), width='stretch')

    a, b = st.columns([1, 2])
    m = a.selectbox('Model', MODELS, index=2)
    s = sh[sh.model == m].copy()
    s['nilai_norm'] = s.groupby('fitur').nilai_fitur.transform(lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12))
    rng = np.random.default_rng(0)
    s['y'] = s.fitur.map({f: i for i, f in enumerate(urut)}) + rng.uniform(-0.3, 0.3, len(s))
    fig = px.scatter(s, x='shap', y='y', color='nilai_norm', color_continuous_scale='RdBu_r',
                     hover_data={'provinsi': True, 'tahun': True, 'fitur': True, 'nilai_fitur': ':.3f', 'y': False, 'nilai_norm': False},
                     labels={'shap': 'Nilai SHAP (dampak ke pertumbuhan)', 'nilai_norm': 'Nilai fitur'},
                     title=f'Sebaran SHAP – {m} (merah = nilai fitur tinggi)')
    fig.update_yaxes(tickvals=list(range(len(urut))), ticktext=urut, title='')
    fig.update_traces(marker=dict(size=6, opacity=0.75))
    with b:
        st.plotly_chart(gaya(fig, 460), width='stretch')
    with a:
        st.markdown('**Temuan utama**')
        st.markdown('- Tiga faktor terpenting di ketiga model: **log kWh per pelanggan RT**, **porsi rumah tangga**, '
                    'dan **pertumbuhan tahun lalu**.\n- Konsumsi per rumah tangga rendah → pertumbuhan lebih tinggi '
                    '(masih ada ruang tumbuh, khas 3T).\n- Kesepakatan peringkat: RF–XGBoost ρ = 0,95; Ridge 0,76–0,83.')

    st.subheader('Penjelasan satu prediksi')
    c1, c2 = st.columns(2)
    pv = c1.selectbox('Provinsi', sorted(sh.provinsi.unique()), index=sorted(sh.provinsi.unique()).index('Nusa Tenggara Timur'))
    th = c2.selectbox('Tahun', sorted(sh[sh.provinsi == pv].tahun.unique())[::-1])
    w = s[(s.provinsi == pv) & (s.tahun == th)].sort_values('shap')
    fig = px.bar(w, x='shap', y='fitur', orientation='h', color=w.shap > 0, color_discrete_map={True: '#C0392B', False: '#2471A3'},
                 hover_data={'nilai_fitur': ':.4f'}, labels={'shap': 'Kontribusi ke pertumbuhan (poin)', 'fitur': ''},
                 title=f'{m}: kontribusi fitur untuk {pv} {th}')
    st.plotly_chart(gaya(fig, 360).update_layout(showlegend=False), width='stretch')


# ================================================================ 5. Prediksi 2026
elif hal == 'Prediksi 2026 & Kapasitas':
    st.title('Prediksi 2026 & Kebutuhan Kapasitas Pembangkit')
    st.caption('Prediksi 2026 = rata-rata tiga model teroptimasi. Beban puncak = GWh × 1000 / (faktor beban × 8760); '
               'kapasitas = beban puncak + cadangan.')
    p = D['pred'].copy()
    c1, c2 = st.columns([1, 2])
    cak = c1.radio('Tampilkan', ['Provinsi 3T', 'Semua 32 provinsi'], horizontal=True)
    cad = c2.slider('Cadangan kapasitas (%)', 0, 50, 30, 5)
    p['beban_puncak_MW'] = beban_puncak_mw(p.GWh_2026, p['faktor_beban_%'])
    p['kapasitas_MW'] = p.beban_puncak_MW * (1 + cad / 100)
    v = p[p.is_3T == 1] if cak == 'Provinsi 3T' else p
    if cak == 'Provinsi 3T':
        cols = st.columns(4)
        for col, (_, r) in zip(cols, v.sort_values('GWh_2026', ascending=False).iterrows()):
            col.metric(r.provinsi, f'{fmt(r.GWh_2026)} GWh', f'+{fmt(r["tumbuh_rata2_%"])}%')
            col.caption(f'Puncak {fmt(r.beban_puncak_MW)} MW · kapasitas {fmt(r.kapasitas_MW)} MW')
    a, b = st.columns(2)
    with a:
        w = v.sort_values('GWh_2026')
        fig = go.Figure()
        fig.add_bar(y=w.provinsi, x=w.GWh_2025, name='2025 (aktual)', orientation='h', marker_color='#CFD8DC')
        fig.add_bar(y=w.provinsi, x=w.GWh_2026, name='2026 (prediksi)', orientation='h',
                    marker_color=[WARNA_3T if i else '#1F4E79' for i in w.is_3T])
        fig.update_layout(barmode='group', title='Energi terjual (GWh)', xaxis_title='GWh')
        st.plotly_chart(gaya(fig, 380 if len(w) < 10 else 900), width='stretch')
    with b:
        g = v.melt(id_vars='provinsi', value_vars=['tumbuh_Ridge_%', 'tumbuh_RF_%', 'tumbuh_XGBoost_%'], var_name='model', value_name='tumbuh')
        g['model'] = g.model.map({'tumbuh_Ridge_%': 'Ridge', 'tumbuh_RF_%': 'Random Forest', 'tumbuh_XGBoost_%': 'XGBoost'})
        fig = px.bar(g, y='provinsi', x='tumbuh', color='model', barmode='group', orientation='h', color_discrete_map=WARNA,
                     labels={'tumbuh': 'Pertumbuhan 2026 (%)', 'provinsi': ''}, title='Prediksi pertumbuhan per model')
        st.plotly_chart(gaya(fig, 380 if len(v) < 10 else 900), width='stretch')
    tampil = v[['provinsi', 'GWh_2025', 'GWh_2026', 'tumbuh_rata2_%', 'faktor_beban_%', 'beban_puncak_MW', 'kapasitas_MW']]
    st.dataframe(tampil.sort_values('GWh_2026', ascending=False).round(1), hide_index=True, width='stretch')
    st.download_button('Unduh tabel (CSV)', tampil.to_csv(index=False).encode(), 'prediksi_2026.csv', 'text/csv')

    st.subheader('Penghematan kapasitas dengan baterai')
    st.caption('Baterai mengisi saat beban rendah dan melepas saat puncak, sehingga pembangkit cukup mengikuti beban rata-rata harian '
               'tertinggi. Dihitung dari pola beban harian sintetis (perkiraan awal), cadangan 30%, efisiensi baterai 90%.')
    k = D['kap'] if cak == 'Semua 32 provinsi' else D['kap'][D['kap'].is_3T == 1]
    a, b = st.columns([3, 2])
    with a:
        w = k.sort_values('pembangkit_tanpa_baterai_MW')
        fig = go.Figure()
        fig.add_bar(y=w.provinsi, x=w.pembangkit_tanpa_baterai_MW, name='Tanpa baterai', orientation='h', marker_color='#CFD8DC')
        fig.add_bar(y=w.provinsi, x=w.pembangkit_dengan_baterai_MW, name='Dengan baterai', orientation='h', marker_color='#1F77B4')
        fig.update_layout(barmode='group', title='Kapasitas pembangkit 2026 (MW)', xaxis_title='MW')
        st.plotly_chart(gaya(fig, 380 if len(w) < 10 else 900), width='stretch')
    with b:
        st.dataframe(k.drop(columns='is_3T').rename(columns={'beban_puncak_MW': 'Puncak (MW)', 'baterai_energi_MWh': 'Baterai (MWh)',
                     'baterai_daya_MW': 'Baterai (MW)', 'pembangkit_tanpa_baterai_MW': 'Tanpa baterai (MW)',
                     'pembangkit_dengan_baterai_MW': 'Dengan baterai (MW)', 'hemat_%': 'Hemat (%)'}),
                     hide_index=True, width='stretch')


# ================================================================ 6. Kabupaten NTT
elif hal == 'Kabupaten NTT':
    st.title('Turun ke Tingkat Kabupaten – Nusa Tenggara Timur')
    st.caption('Prediksi NTT 2026 dibagi ke kelompok kabupaten induk memakai porsi konsumsi kWh rata-rata 2019–2020 (BPS NTT). '
               'NTT dipilih karena hanya provinsi ini yang memiliki data listrik per kabupaten yang terbuka.')
    k = D['kab'].copy()
    k['memuat 3T'] = np.where(k.kabupaten_3T_di_dalamnya != '-', 'Memuat kabupaten 3T', 'Tidak memuat')
    c = st.columns(3)
    k3 = k[k['memuat 3T'] == 'Memuat kabupaten 3T']
    c[0].metric('Total NTT 2026', f'{fmt(k.GWh_2026_prediksi.sum())} GWh')
    c[1].metric('Kelompok berisi kabupaten 3T', f'{fmt(k3.GWh_2026_prediksi.sum())} GWh')
    c[1].caption(f'{fmt(k3.GWh_2026_prediksi.sum() / k.GWh_2026_prediksi.sum() * 100)}% dari kebutuhan NTT')
    c[2].metric('Kapasitas per kelompok 3T', f'{fmt(k3.kapasitas_disarankan_MW.min(), 0)}–{fmt(k3.kapasitas_disarankan_MW.max(), 0)} MW')
    c[2].caption('Skala yang cocok untuk microgrid')
    w = k.sort_values('GWh_2026_prediksi')
    fig = px.bar(w, x='GWh_2026_prediksi', y='kelompok_kabupaten', color='memuat 3T', orientation='h',
                 color_discrete_map={'Memuat kabupaten 3T': WARNA_3T, 'Tidak memuat': WARNA_NON},
                 hover_data=['kabupaten_3T_di_dalamnya', 'porsi_%', 'kapasitas_disarankan_MW'],
                 labels={'GWh_2026_prediksi': 'Prediksi 2026 (GWh)', 'kelompok_kabupaten': ''},
                 title='Prediksi kebutuhan energi 2026 per kelompok kabupaten')
    st.plotly_chart(gaya(fig, 560), width='stretch')
    st.dataframe(k.drop(columns='memuat 3T').round(1), hide_index=True, width='stretch')


# ================================================================ 7. Simulator
elif hal == 'Simulator Prediksi':
    st.title('Simulator Prediksi')
    st.caption('Model dilatih ulang dari dataset dengan hyperparameter terbaik. Pilih provinsi untuk mengisi nilai 2025, '
               'lalu ubah nilai fitur untuk melihat dampaknya pada prediksi 2026.')
    model = muat_model(data)
    dasar = fitur_tahun_depan(df).set_index('provinsi')
    lf = df.groupby('provinsi').faktor_beban_dipakai_pct.first()
    c1, c2 = st.columns([1, 1])
    p = c1.selectbox('Provinsi', sorted(dasar.index), index=sorted(dasar.index).index('Nusa Tenggara Timur'))
    r = dasar.loc[p]
    st.markdown('---')
    a, b = st.columns([1, 1])
    with a:
        st.markdown('**Nilai fitur (tahun 2025)**')
        x = {}

        def isian(widget, label, asli, skala=1.0, nd=2, **kw):
            """Isi awal = nilai asli; bila tidak diubah, pakai nilai asli tanpa pembulatan."""
            tampil = round(asli * skala, nd)
            v = widget(label, value=tampil, **kw)
            return asli if abs(v - tampil) < 1e-9 else v / skala

        x['growth_lag1'] = isian(st.number_input, 'Pertumbuhan kWh tahun lalu (%)', r.growth_lag1, 100, step=0.5)
        x['cust_growth_l1'] = isian(st.number_input, 'Pertumbuhan pelanggan (%)', r.cust_growth_l1, 100, step=0.5)
        x['rasio_gap_l1'] = 100 - isian(st.number_input, 'Rasio elektrifikasi (%)', 100 - r.rasio_gap_l1, 1, min_value=0.0, max_value=100.0, step=0.5)
        x['share_RT_l1'] = isian(st.slider, 'Porsi rumah tangga (%)', r.share_RT_l1, 100, 1, min_value=0.0, max_value=100.0, step=0.5)
        x['share_industri_l1'] = isian(st.slider, 'Porsi industri (%)', r.share_industri_l1, 100, 1, min_value=0.0, max_value=100.0, step=0.5)
        x['log_kwh_RT_l1'] = np.log(isian(st.number_input, 'kWh per pelanggan rumah tangga', float(np.exp(r.log_kwh_RT_l1)), 1, 0, step=10.0))
        x['kva_per_cust_l1'] = isian(st.number_input, 'kVA per pelanggan', r.kva_per_cust_l1, 1, 3, step=0.05, format='%.3f')
        x['is_3T'] = int(st.toggle('Wilayah 3T', value=bool(r.is_3T)))
        lf_p = st.number_input('Faktor beban (%)', 20.0, 95.0, float(round(lf[p], 1)), 0.5)
        cad = st.slider('Cadangan kapasitas (%)', 0, 50, 30, 5)
    with b:
        X = pd.DataFrame([x])[F]
        g = {m: float(model[m].predict(X)[0]) for m in MODELS}
        rata = np.mean(list(g.values()))
        gwh25 = r.terjual_GWh_total
        gwh26 = gwh25 * (1 + rata)
        puncak = beban_puncak_mw(gwh26, lf_p)
        st.markdown('**Hasil prediksi 2026**')
        m1, m2 = st.columns(2)
        m1.metric('Kebutuhan energi 2026', f'{fmt(gwh26)} GWh', f'{"+" if rata >= 0 else ""}{fmt(rata * 100, 2)}% dari 2025 ({fmt(gwh25)} GWh)')
        m2.metric('Kapasitas pembangkit', f'{fmt(puncak * (1 + cad / 100))} MW'); m2.caption(f'Beban puncak {fmt(puncak)} MW + cadangan {cad}%')
        fig = go.Figure(go.Bar(x=list(g) + ['Rata-rata'], y=[v * 100 for v in g.values()] + [rata * 100],
                               marker_color=[WARNA[m] for m in g] + ['#34495E'],
                               text=[f'{v * 100:.2f}%' for v in list(g.values()) + [rata]], textposition='outside'))
        fig.update_layout(title='Prediksi pertumbuhan 2026 per model', yaxis_title='Pertumbuhan (%)')
        st.plotly_chart(gaya(fig, 360), width='stretch')
        awal = float(np.mean([model[m].predict(dasar.loc[[p], F])[0] for m in MODELS]))
        if abs(rata - awal) > 1e-9:
            st.info(f'Dibanding nilai asli 2025, prediksi pertumbuhan berubah {(rata - awal) * 100:+.2f} poin persen '
                    f'({fmt(gwh25 * (rata - awal))} GWh).')
        st.markdown('<p class="catatan">Model hanya andal di sekitar rentang data latih (2016–2025). '
                    'Nilai ekstrem di luar rentang tersebut menghasilkan ekstrapolasi yang kurang andal, '
                    'terutama untuk Random Forest dan XGBoost yang tidak bisa memprediksi di luar nilai yang pernah dilihat.</p>',
                    unsafe_allow_html=True)


# ================================================================ 8. Tentang
else:
    st.title('Tentang Dashboard')
    st.markdown("""
Dashboard ini adalah tahap **Deployment** (CRISP-DM) dari penelitian MBKM
**"Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia Menggunakan Ridge Regression, Random Forest, dan XGBoost
dengan Explainable AI (SHAP)"**, bagian dari paket kerja WP5 penelitian *microgrid* panel surya wilayah 3T.

**Peneliti:** Samuel Tjen (00000083345) – Sistem Informasi, Universitas Multimedia Nusantara
**Pembimbing:** Ahmad Faza, S.Kom., M.T.I.

**Sumber data**
- Statistik PLN 2014–2025 (energi terjual, pelanggan, daya tersambung, rasio elektrifikasi, faktor beban)
- Badan Pusat Statistik (PDRB, porsi konsumsi kabupaten NTT)
- NASA POWER (suhu dan curah hujan ibu kota provinsi)
- Perpres No. 63 Tahun 2020 (daerah tertinggal 2020–2024)

**Metode singkat**
- Target: pertumbuhan kWh terjual; 8 fitur lag-1; 312 baris data model (32 provinsi, 2016–2025).
- Model: Ridge Regression, Random Forest, XGBoost; pembanding Naive.
- Validasi *rolling-origin* 2021–2025; Grid Search bersarang (GroupKFold per provinsi).
- Evaluasi: MAPE, MAE, RMSE; uji Wilcoxon/Friedman dengan koreksi Bonferroni; SHAP.

**Keterbatasan**
Data tahunan (± 10 titik per provinsi); perubahan basis data PLN; beban harian sintetis sehingga ukuran baterai
merupakan perkiraan awal; data kabupaten hanya tersedia untuk NTT.
""")
    st.markdown('Kode sumber dan notebook lengkap tersedia di repositori GitHub proyek ini.')
