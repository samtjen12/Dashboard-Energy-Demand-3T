"""Peta Kebutuhan Energi Listrik 2026 – wilayah 3T Indonesia.

Tahap deployment (CRISP-DM) penelitian MBKM WP5, Samuel Tjen, Sistem Informasi UMN.
Jalankan: streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import F, MODELS, beban_puncak_mw, data_model, fitur_tahun_depan, latih_semua, siapkan_fitur
from src.rekomendasi import KAB_TERTINGGAL, angka, plts_mwp, rekomendasi_provinsi

ROOT = Path(__file__).parent
HASIL, PETA = ROOT / 'data' / 'hasil', ROOT / 'data' / 'peta'
BIRU, MERAH, ABU = '#1F4E79', '#B03A2E', '#C9D1D9'
URL_REPO = 'https://github.com/samtjen12/Dashboard-Energy-Demand-3T'

st.set_page_config(page_title='Peta Kebutuhan Energi 2026', layout='wide')
st.markdown("""<style>
.block-container {padding-top: 3.2rem; max-width: 1280px;}
h1 {font-size: 1.9rem !important; font-weight: 650 !important;}
h2, h3 {font-weight: 600 !important;}
div[data-testid="stMetricValue"] {font-size: 1.45rem;}
.ket {color: #5b6672; font-size: 0.88rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def muat():
    df = siapkan_fitur(pd.read_csv(ROOT / 'data' / 'dataset_WP5_model.csv'))
    pred = pd.read_csv(HASIL / 'prediksi_2026.csv')
    kap = pd.read_csv(HASIL / 'kapasitas_baterai_2026.csv').drop(columns=['is_3T', 'beban_puncak_MW'])
    akhir = df[df.tahun == 2025].set_index('provinsi')
    prof = pred.merge(kap, on='provinsi', how='left').rename(columns={
        'faktor_beban_%': 'faktor_beban_pct', 'tumbuh_rata2_%': 'tumbuh_pct', 'hemat_%': 'hemat_baterai_pct',
        'baterai_daya_MW': 'baterai_MW', 'baterai_energi_MWh': 'baterai_MWh'})
    prof['rasio_elektrifikasi'] = prof.provinsi.map(akhir.rasio_elektrifikasi_pct)
    prof['pelanggan'] = prof.provinsi.map(akhir.pelanggan_total)
    prof['radiasi'] = prof.provinsi.map(df[df.tahun >= 2016].groupby('provinsi').radiasi_kWh_m2_hari.mean())
    prof['tumbuh_min'] = prof[['tumbuh_Ridge_%', 'tumbuh_RF_%', 'tumbuh_XGBoost_%']].min(axis=1)
    prof['tumbuh_max'] = prof[['tumbuh_Ridge_%', 'tumbuh_RF_%', 'tumbuh_XGBoost_%']].max(axis=1)
    prof['wilayah'] = np.where(prof.is_3T == 1, 'Provinsi 3T', 'Non-3T')

    kab = pd.read_csv(HASIL / 'kabupaten_ntt_2026.csv')
    # peta kabupaten memakai batas kabupaten induk lama
    kab['poligon'] = kab.kelompok_kabupaten.replace({'Manggarai Barat': 'Manggarai', 'Sumba Barat Daya': 'Sumba Barat'})
    cv = pd.read_csv(HASIL / 'cv_prediksi.csv')
    geo_p = json.loads((PETA / 'provinsi.geojson').read_text())
    geo_k = json.loads((PETA / 'kabupaten_ntt.geojson').read_text())
    return df, prof, kab, cv, geo_p, geo_k


@st.cache_resource
def model_final(_data):
    return latih_semua(_data)


df, prof, kab, cv, GEO_P, GEO_K = muat()
PROV = prof.set_index('provinsi')


def rapikan(fig, h=420):
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=10, b=0), template='plotly_white', font=dict(size=13),
                      legend=dict(orientation='h', yanchor='top', y=-0.12, x=0, title_text=''))
    return fig


def peta(geo, data, lokasi, nilai, label, sorot=None, h=470, fmt=',.0f', log=False, pilih=None, fokus=None):
    """Peta choropleth digambar sebagai poligon biasa (tanpa peta dasar online)."""
    from plotly.colors import sample_colorscale
    semua = data.set_index(lokasi)[nilai]
    val = semua if fokus is None else semua[semua.index.isin(fokus)]
    tr = np.log10 if log else (lambda v: v)
    lo, hi = float(tr(val.min())), float(tr(val.max()))
    norm = lambda v: 0.12 + 0.88 * (v - lo) / (hi - lo if hi > lo else 1)
    sorot = set(sorot or [])
    fig, cx, cy, nama, bx, by = go.Figure(), [], [], [], [], []
    feats = sorted(geo['features'], key=lambda f: (f['id'] == pilih, f['id'] in sorot))   # garis merah digambar terakhir
    for f in feats:
        k = f['id']
        if k not in semua.index:
            continue
        polys = f['geometry']['coordinates'] if f['geometry']['type'] == 'MultiPolygon' else [f['geometry']['coordinates']]
        xs, ys, luas = [], [], []
        for poly in polys:
            ring = poly[0]
            xs += [c[0] for c in ring] + [None]
            ys += [c[1] for c in ring] + [None]
            luas.append((len(ring), np.mean([c[0] for c in ring]), np.mean([c[1] for c in ring])))
        if k not in val.index:   # di luar fokus: abu-abu sebagai konteks
            fig.add_scatter(x=xs, y=ys, mode='lines', fill='toself', hoverinfo='skip', fillcolor='#ECEFF2',
                            showlegend=False, line=dict(color='white', width=0.7))
            continue
        bx += [v for v in xs if v is not None]; by += [v for v in ys if v is not None]
        teks = f'<b>{k}</b><br>{label}: {val[k]:{fmt}}'.replace(',', '#').replace('.', ',').replace('#', '.')
        fig.add_scatter(x=xs, y=ys, mode='lines', fill='toself', hoveron='fills', text=teks, hoverinfo='text',
                        fillcolor=sample_colorscale('Blues', [norm(tr(val[k]))])[0], showlegend=False,
                        line=dict(color='#111111' if k == pilih else (MERAH if k in sorot else 'white'),
                                  width=3 if k == pilih else (2 if k in sorot else 0.7)))
        _, mx, my = max(luas)
        cx.append(mx); cy.append(my); nama.append(k)
    fig.add_scatter(x=cx, y=cy, mode='markers', customdata=nama, showlegend=False,
                    marker=dict(size=9, color='rgba(255,255,255,0.85)', line=dict(color='#34495E', width=1),
                                cmin=lo, cmax=hi, colorscale=[[0, sample_colorscale('Blues', [0.12])[0]], [1, sample_colorscale('Blues', [1.0])[0]]],
                                showscale=True, colorbar=dict(title=dict(text=label, side='right'), thickness=12, len=0.75,
                                                                 **(dict(tickvals=[t for t in np.arange(1, 6) if lo <= t <= hi + 0.01] or None,
                                                                         ticktext=[f'{10 ** t:,.0f}'.replace(',', '.') for t in np.arange(1, 6) if lo <= t <= hi + 0.01] or None) if log else {}))),
                    hovertemplate='<b>%{customdata}</b><br>klik untuk melihat rincian<extra></extra>')
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True, scaleanchor='x', scaleratio=1)
    if fokus is not None and bx:
        fig.update_xaxes(range=[min(bx) - 1.5, max(bx) + 1.5])
        fig.update_yaxes(range=[min(by) - 1, max(by) + 1])
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor='rgba(0,0,0,0)',
                      paper_bgcolor='rgba(0,0,0,0)', dragmode=False, hoverlabel=dict(bgcolor='white'))
    return fig


def pilih_dari_peta(key_peta, key_box):
    """Callback klik peta: dijalankan sebelum widget dibuat, jadi aman mengubah pilihan."""
    def cb():
        try:
            pts = st.session_state[key_peta].selection.points
        except (KeyError, AttributeError):
            return
        if pts:
            loc = pts[0].get('customdata')
            loc = loc[0] if isinstance(loc, list) else loc
            if loc:
                st.session_state[key_box] = loc
    return cb


# ================================================================== halaman 1
def halaman_provinsi():
    TIGA = prof[prof.is_3T == 1].provinsi.tolist()
    if 'prov' not in st.session_state:
        st.session_state.prov = 'Nusa Tenggara Timur'
    if 'cakupan' not in st.session_state:
        st.session_state.cakupan = 'Fokus 3T'
    if st.session_state.cakupan == 'Fokus 3T' and st.session_state.prov not in TIGA:
        st.session_state.prov = 'Nusa Tenggara Timur'
    fokus3t = st.session_state.cakupan == 'Fokus 3T'

    st.title('Kebutuhan Energi Listrik 2026 di Wilayah 3T' if fokus3t else 'Kebutuhan Energi Listrik 2026 per Provinsi')
    st.markdown('<p class="ket">' + ('Prediksi kebutuhan energi tahun 2026 dan rekomendasi kapasitas pembangkit, baterai, dan PLTS '
                'untuk empat provinsi 3T: Papua, Nusa Tenggara Timur, Papua Barat, dan Maluku. ' if fokus3t else
                'Prediksi kebutuhan energi tahun 2026 dan rekomendasi kapasitas pembangkit, baterai, dan PLTS untuk 32 wilayah provinsi. ')
                + 'Pilih provinsi di peta atau di daftar untuk melihat rinciannya.</p>', unsafe_allow_html=True)

    IND = {'Prediksi energi 2026 (GWh)': ('GWh_2026', ',.0f'), 'Pertumbuhan 2026 (%)': ('tumbuh_pct', '.1f'),
           'Kapasitas pembangkit disarankan (MW)': ('kapasitas_MW', ',.0f'),
           'Penghematan kapasitas dengan baterai (%)': ('hemat_baterai_pct', '.1f'),
           'Rasio elektrifikasi 2025 (%)': ('rasio_elektrifikasi', '.1f'),
           'Radiasi matahari (kWh/m²/hari)': ('radiasi', '.2f')}
    c0, c1, c2 = st.columns([1.5, 2.2, 2.2])
    if hasattr(st, 'segmented_control'):
        c0.segmented_control('Wilayah', ['Fokus 3T', 'Semua provinsi'], key='cakupan', required=True)
    else:
        c0.radio('Wilayah', ['Fokus 3T', 'Semua provinsi'], key='cakupan', horizontal=True)
    ind = c1.selectbox('Warna peta', list(IND))
    pilihan = sorted(TIGA) if fokus3t else sorted(prof.provinsi)
    c2.selectbox('Provinsi', pilihan, key='prov')
    kol, f = IND[ind]
    fig = peta(GEO_P, prof, 'provinsi', kol, ind.split(' (')[0], None if fokus3t else TIGA, fmt=f,
               log=(kol in ('GWh_2026', 'kapasitas_MW')) and not fokus3t, pilih=st.session_state.prov,
               fokus=TIGA if fokus3t else None, h=420 if fokus3t else 470)
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False}, on_select=pilih_dari_peta('peta_prov', 'prov'),
                    selection_mode='points', key='peta_prov')
    st.markdown('<p class="ket">' + ('Wilayah abu-abu adalah provinsi non-3T. ' if fokus3t else 'Garis merah: provinsi 3T. ')
                + 'Garis hitam: provinsi yang sedang dipilih.</p>', unsafe_allow_html=True)

    if fokus3t:
        t3 = prof[prof.is_3T == 1]
        st.subheader('Total empat provinsi 3T')
        m = st.columns(4)
        m[0].metric('Prediksi 2026', f'{angka(t3.GWh_2026.sum(), 0)} GWh',
                    f'+{angka((t3.GWh_2026.sum() / t3.GWh_2025.sum() - 1) * 100)}% dari 2025')
        m[1].metric('Kapasitas disarankan', f'{angka(t3.kapasitas_MW.sum(), 0)} MW')
        m[2].metric('Kapasitas dengan baterai', f'{angka(t3.pembangkit_dengan_baterai_MW.sum(), 0)} MW')
        m[3].metric('PLTS untuk 20% energi', f'{angka(sum(plts_mwp(r.GWh_2026, 0.2, r.radiasi) for r in t3.itertuples()), 0)} MWp')
        b = t3.sort_values('kapasitas_MW')
        fig = go.Figure()
        fig.add_bar(y=b.provinsi, x=b.pembangkit_tanpa_baterai_MW, name='Tanpa baterai', orientation='h', marker_color=ABU,
                    text=[f'{angka(v, 0)} MW' for v in b.pembangkit_tanpa_baterai_MW], textposition='outside', cliponaxis=False)
        fig.add_bar(y=b.provinsi, x=b.pembangkit_dengan_baterai_MW, name='Dengan baterai', orientation='h', marker_color=BIRU,
                    text=[f'{angka(v, 0)} MW' for v in b.pembangkit_dengan_baterai_MW], textposition='outside', cliponaxis=False)
        fig.update_layout(barmode='group', xaxis_title='Kapasitas pembangkit 2026 (MW)', yaxis_title='')
        fig.update_xaxes(range=[0, b.pembangkit_tanpa_baterai_MW.max() * 1.15])
        st.plotly_chart(rapikan(fig, 300), width='stretch', config={'displayModeBar': False})
        st.divider()

    p = st.session_state.prov
    r = PROV.loc[p].copy()
    r['provinsi'] = p
    judul = p + (f' · provinsi 3T, {KAB_TERTINGGAL[p]} kabupaten tertinggal' if r.is_3T == 1 else '')
    st.subheader(judul)
    m = st.columns(4)
    m[0].metric('Energi terjual 2025', f'{angka(r.GWh_2025)} GWh')
    m[1].metric('Prediksi 2026', f'{angka(r.GWh_2026)} GWh', f'+{angka(r.tumbuh_pct)}%')
    m[2].metric('Beban puncak 2026', f'{angka(r.beban_puncak_MW)} MW')
    m[3].metric('Kapasitas disarankan', f'{angka(r.kapasitas_MW)} MW')

    kiri, kanan = st.columns([1.05, 1])
    with kiri:
        st.markdown('#### Rekomendasi')
        for t in rekomendasi_provinsi(r):
            st.markdown(t)
        st.markdown(f'<p class="ket">Tiga model memprediksi pertumbuhan {angka(r.tumbuh_min)}–{angka(r.tumbuh_max)}%; '
                    'angka di atas memakai rata-ratanya. Perkiraan baterai memakai pola beban harian sintetis dan '
                    'perkiraan PLTS memakai performance ratio 0,75, jadi keduanya bersifat perkiraan awal.</p>',
                    unsafe_allow_html=True)
    with kanan:
        st.markdown('#### Tren dan prediksi')
        h = df[df.provinsi == p]
        fig = go.Figure()
        fig.add_scatter(x=h.tahun, y=h.terjual_GWh_total, mode='lines+markers', name='Aktual',
                        line=dict(color=BIRU, width=2.5), hovertemplate='%{x}: %{y:,.1f} GWh<extra></extra>')
        lo, hi = r.GWh_2025 * (1 + r.tumbuh_min / 100), r.GWh_2025 * (1 + r.tumbuh_max / 100)
        fig.add_scatter(x=[2025, 2026], y=[r.GWh_2025, r.GWh_2026], mode='lines+markers', name='Prediksi 2026',
                        line=dict(color=MERAH, dash='dash', width=2.5),
                        error_y=dict(type='data', array=[0, hi - r.GWh_2026], arrayminus=[0, r.GWh_2026 - lo], color=MERAH),
                        hovertemplate='%{x}: %{y:,.1f} GWh<extra></extra>')
        fig.update_yaxes(title='GWh', rangemode='tozero')
        fig.update_xaxes(dtick=2)
        st.plotly_chart(rapikan(fig, 330), width='stretch', config={'displayModeBar': False})

        b = pd.DataFrame({'Skenario': ['Tanpa baterai', 'Dengan baterai'],
                          'MW': [r.pembangkit_tanpa_baterai_MW, r.pembangkit_dengan_baterai_MW]})
        fig = px.bar(b, x='MW', y='Skenario', orientation='h', text='MW', color='Skenario',
                     color_discrete_map={'Tanpa baterai': ABU, 'Dengan baterai': BIRU})
        fig.update_traces(texttemplate='%{x:,.0f} MW', textposition='outside', cliponaxis=False)
        fig.update_layout(showlegend=False, yaxis_title='', xaxis_title='Kapasitas pembangkit 2026 (MW)')
        fig.update_xaxes(range=[0, b.MW.max() * 1.18])
        st.plotly_chart(rapikan(fig, 170), width='stretch', config={'displayModeBar': False})

    st.markdown('#### Provinsi 3T' if fokus3t else '#### Semua provinsi')
    t = (prof[prof.is_3T == 1] if fokus3t else prof)[['provinsi', 'wilayah', 'GWh_2025', 'GWh_2026', 'tumbuh_pct', 'beban_puncak_MW', 'kapasitas_MW',
              'pembangkit_dengan_baterai_MW', 'hemat_baterai_pct', 'rasio_elektrifikasi']].sort_values('GWh_2026', ascending=False)
    t.columns = ['Provinsi', 'Wilayah', 'Energi 2025 (GWh)', 'Prediksi 2026 (GWh)', 'Pertumbuhan (%)', 'Beban puncak (MW)',
                 'Kapasitas disarankan (MW)', 'Kapasitas dengan baterai (MW)', 'Hemat baterai (%)', 'Rasio elektrifikasi (%)']
    st.dataframe(t, hide_index=True, width='stretch', height=210 if fokus3t else 360,
                 column_config={c: st.column_config.NumberColumn(format='%.1f') for c in t.columns[2:]})
    st.download_button('Unduh tabel (CSV)', t.to_csv(index=False).encode('utf-8'), 'kebutuhan_energi_2026.csv', 'text/csv')


# ================================================================== halaman 2
def halaman_ntt():
    st.title('Kabupaten di Nusa Tenggara Timur')
    st.markdown('<p class="ket">Prediksi NTT 2026 (1.669,8 GWh) dibagi ke kabupaten berdasarkan porsi konsumsi listrik '
                '2019–2020 dari BPS NTT. NTT dipakai karena hanya provinsi ini yang datanya tersedia per kabupaten. '
                'Batas di peta memakai kabupaten induk, sehingga Manggarai Barat digabung dengan Manggarai dan '
                'Sumba Barat Daya dengan Sumba Barat.</p>', unsafe_allow_html=True)
    rasio_bat = 1 - PROV.loc['Nusa Tenggara Timur', 'hemat_baterai_pct'] / 100
    rad = PROV.loc['Nusa Tenggara Timur', 'radiasi']
    g = kab.groupby('poligon').agg(GWh=('GWh_2026_prediksi', 'sum'), MW=('kapasitas_disarankan_MW', 'sum'),
                                   porsi=('porsi_%', 'sum'), kelompok=('kelompok_kabupaten', ', '.join)).reset_index()
    tiga = kab[kab.kabupaten_3T_di_dalamnya != '-'].poligon.unique().tolist()

    c1, c2 = st.columns([1.6, 1])
    with c1:
        if 'kab' not in st.session_state:
            st.session_state.kab = 'Sumba Timur'
        fig = peta(GEO_K, g, 'poligon', 'GWh', 'GWh 2026', tiga, h=430, log=True, pilih=st.session_state.kab)
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False}, on_select=pilih_dari_peta('peta_kab', 'kab'),
                        selection_mode='points', key='peta_kab')
        st.markdown('<p class="ket">Garis merah: wilayah yang memuat kabupaten tertinggal (Perpres 63/2020).</p>',
                    unsafe_allow_html=True)
    with c2:
        k = st.selectbox('Kabupaten', sorted(g.poligon), key='kab')
        bar = kab[kab.poligon == k]
        gwh, mw = bar.GWh_2026_prediksi.sum(), bar.kapasitas_disarankan_MW.sum()
        isi3t = ', '.join(x for x in bar.kabupaten_3T_di_dalamnya if x != '-') or 'tidak ada'
        st.subheader(k)
        if len(bar) > 1:
            st.caption('Gabungan: ' + ', '.join(bar.kelompok_kabupaten))
        a, b = st.columns(2)
        a.metric('Prediksi 2026', f'{angka(gwh)} GWh')
        b.metric('Kapasitas disarankan', f'{angka(mw)} MW')
        st.markdown(f'Porsi dari kebutuhan NTT: **{angka(bar["porsi_%"].sum())}%**  \nKabupaten tertinggal di wilayah ini: **{isi3t}**')
        st.markdown('#### Rekomendasi')
        st.markdown(f'- Kapasitas pembangkit sekitar **{angka(mw)} MW** (termasuk cadangan 30%).\n'
                    f'- Dengan baterai, pembangkit dapat turun ke sekitar **{angka(mw * rasio_bat)} MW**, '
                    f'memakai rasio penghematan NTT ({angka(100 - rasio_bat * 100)}%).\n'
                    f'- PLTS untuk 20% kebutuhan energi: sekitar **{angka(plts_mwp(gwh, 0.2, rad), 1)} MWp**.')
        if mw < 40:
            st.markdown('<p class="ket">Skala di bawah 40 MW cocok untuk sistem microgrid PLTS dan baterai per pulau '
                        'atau per klaster kecamatan.</p>', unsafe_allow_html=True)

    w = kab.sort_values('GWh_2026_prediksi')
    fig = px.bar(w, x='GWh_2026_prediksi', y='kelompok_kabupaten', orientation='h',
                 color=np.where(w.kabupaten_3T_di_dalamnya != '-', 'Memuat kabupaten tertinggal', 'Lainnya'),
                 color_discrete_map={'Memuat kabupaten tertinggal': MERAH, 'Lainnya': ABU},
                 labels={'GWh_2026_prediksi': 'Prediksi 2026 (GWh)', 'kelompok_kabupaten': ''},
                 hover_data={'kapasitas_disarankan_MW': ':.1f', 'porsi_%': ':.1f'},
                 category_orders={'kelompok_kabupaten': w.kelompok_kabupaten.tolist()[::-1]})
    st.plotly_chart(rapikan(fig, 480), width='stretch', config={'displayModeBar': False})


# ================================================================== halaman 3
def halaman_simulasi():
    st.title('Simulasi Skenario')
    st.markdown('<p class="ket">Ubah asumsi untuk satu provinsi dan lihat pengaruhnya pada kebutuhan energi dan kapasitas '
                '2026. Prediksi dihitung ulang langsung oleh tiga model (Ridge Regression, Random Forest, XGBoost).</p>',
                unsafe_allow_html=True)
    model = model_final(data_model(df))
    dasar = fitur_tahun_depan(df).set_index('provinsi')
    c1, c2 = st.columns([1, 1.25])
    with c1:
        urut = sorted(dasar.index, key=lambda k: (dasar.loc[k, 'is_3T'] != 1, k))
        p = st.selectbox('Provinsi (provinsi 3T di urutan atas)', urut, index=urut.index('Nusa Tenggara Timur'), key='sim_prov')
        r = dasar.loc[p]
        x = r[F].astype(float).to_dict()
        rasio0, cust0 = 100 - r.rasio_gap_l1, r.cust_growth_l1 * 100
        rasio = st.slider('Rasio elektrifikasi 2025 (%)', 50.0, 100.0, float(round(rasio0, 1)), 0.5,
                          help='Naikkan untuk mensimulasikan program penyambungan rumah tangga.')
        cust = st.slider('Pertumbuhan pelanggan 2025 (%)', 0.0, 15.0, float(round(cust0, 1)), 0.1)
        if abs(rasio - round(rasio0, 1)) > 1e-9:
            x['rasio_gap_l1'] = 100 - rasio
        if abs(cust - round(cust0, 1)) > 1e-9:
            x['cust_growth_l1'] = cust / 100
        cad = st.slider('Cadangan kapasitas (%)', 0, 50, 30, 5)
        pv = st.slider('Target porsi energi dari PLTS (%)', 0, 60, 20, 5)
        lf = st.slider('Faktor beban (%)', 40.0, 85.0, float(round(PROV.loc[p, 'faktor_beban_pct'], 1)), 0.5)
    with c2:
        X = pd.DataFrame([x])[F]
        g = {m: float(model[m].predict(X)[0]) for m in MODELS}
        rata = float(np.mean(list(g.values())))
        gwh25 = r.terjual_GWh_total
        gwh = gwh25 * (1 + rata)
        puncak = beban_puncak_mw(gwh, lf)
        rad = PROV.loc[p, 'radiasi']
        a, b, c = st.columns(3)
        a.metric('Kebutuhan 2026', f'{angka(gwh)} GWh', f'{"+" if rata >= 0 else ""}{angka(rata * 100, 2)}%')
        b.metric('Kapasitas pembangkit', f'{angka(puncak * (1 + cad / 100))} MW')
        c.metric('PLTS', f'{angka(plts_mwp(gwh, pv / 100, rad), 0)} MWp')
        selisih = gwh - PROV.loc[p, 'GWh_2026']
        if abs(selisih) >= 0.05:
            st.markdown(f'Dibanding prediksi dasar ({angka(PROV.loc[p, "GWh_2026"])} GWh), skenario ini '
                        f'{"menambah" if selisih > 0 else "mengurangi"} kebutuhan **{angka(abs(selisih))} GWh**.')
        fig = go.Figure(go.Bar(x=list(g), y=[v * 100 for v in g.values()], marker_color=[ABU, ABU, ABU],
                               text=[f'{angka(v * 100, 2)}%' for v in g.values()], textposition='inside', insidetextanchor='end'))
        fig.add_hline(y=rata * 100, line_dash='dash', line_color=MERAH,
                      annotation_text=f'rata-rata {angka(rata * 100, 2)}%', annotation_position='top right')
        fig.update_layout(yaxis_title='Pertumbuhan 2026 (%)', showlegend=False)
        st.plotly_chart(rapikan(fig, 300), width='stretch', config={'displayModeBar': False})
        st.markdown('<p class="ket">Model paling andal untuk nilai yang masih dekat dengan data 2016–2025. Random Forest dan '
                    'XGBoost tidak bisa memprediksi di luar rentang yang pernah mereka lihat, jadi skenario yang terlalu '
                    'ekstrem akan terlihat datar pada kedua model tersebut.</p>', unsafe_allow_html=True)


# ================================================================== halaman 4
def halaman_tentang():
    st.title('Tentang Data dan Model')
    cv['APE'] = (cv.pred_GWh - cv.aktual_GWh).abs() / cv.aktual_GWh * 100
    u = cv[cv.versi.eq('Grid Search') | cv.model.eq('Naive')]
    t = pd.DataFrame({'Semua provinsi': u.groupby('model').APE.mean(), 'Provinsi 3T': u[u.is_3T == 1].groupby('model').APE.mean()})
    t = t.loc[['Naive'] + MODELS].rename(index={'Naive': 'Naive (pembanding)'}).rename_axis('Model')
    a, b = st.columns([1, 1.2])
    with a:
        st.markdown('#### Akurasi (MAPE, uji 2021–2025)')
        st.dataframe(t.style.format('{:.2f}%'), width='stretch')
        st.markdown('Ketiga model lebih akurat dari model Naive dan tidak berbeda signifikan satu sama lain '
                    '(uji Friedman dan Wilcoxon dengan koreksi Bonferroni). Karena itu prediksi 2026 memakai rata-rata ketiganya.')
    with b:
        st.markdown('#### Faktor yang paling memengaruhi prediksi')
        sh = pd.read_csv(HASIL / 'shap_values.csv')
        imp = sh.assign(a=sh.shap.abs()).groupby('fitur').a.mean()
        imp = (imp / imp.sum() * 100).sort_values()
        fig = px.bar(imp, orientation='h', labels={'value': 'Porsi pengaruh rata-rata tiga model (%)', 'fitur': ''})
        fig.update_traces(marker_color=[BIRU if v >= imp.iloc[-3] else ABU for v in imp.values])
        st.plotly_chart(rapikan(fig, 300).update_layout(showlegend=False), width='stretch', config={'displayModeBar': False})
    st.markdown("""
#### Data
- Statistik PLN 2014–2025: energi terjual, pelanggan, daya tersambung, rasio elektrifikasi, faktor beban (32 wilayah provinsi)
- BPS: PDRB dan porsi konsumsi listrik kabupaten di NTT
- NASA POWER: suhu, curah hujan, dan radiasi matahari di ibu kota provinsi
- Perpres No. 63 Tahun 2020: daftar daerah tertinggal. Provinsi 3T di sini adalah provinsi dengan paling sedikit 5 kabupaten tertinggal.

#### Cara menghitung
- Model memprediksi pertumbuhan energi terjual dari 8 indikator tahun sebelumnya, lalu dikalikan dengan energi 2025.
- Beban puncak (MW) = energi (GWh) × 1000 / (faktor beban × 8760 jam). Kapasitas disarankan = beban puncak + cadangan 30%.
- Baterai: pembangkit cukup mengikuti beban rata-rata harian tertinggi; baterai menutup selisih saat puncak (efisiensi 90%).
- PLTS: 1 MWp menghasilkan radiasi × 365 × 0,75 MWh per tahun.

#### Keterbatasan
Data tahunan hanya sekitar 10 titik per provinsi. Pola beban harian bersifat sintetis, sehingga angka baterai merupakan
perkiraan awal. Lonjakan konsumsi industri besar seperti smelter tidak dapat diprediksi dari data historis.
""")
    st.markdown(f'Kode sumber dan notebook: [{URL_REPO}]({URL_REPO})')
    st.markdown('<p class="ket">Penelitian MBKM WP5 · Samuel Tjen (00000083345) · Sistem Informasi, Universitas Multimedia '
                'Nusantara · Pembimbing: Ahmad Faza, S.Kom., M.T.I.</p>', unsafe_allow_html=True)


nav = st.navigation([st.Page(halaman_provinsi, title='Peta provinsi', default=True),
                     st.Page(halaman_ntt, title='Kabupaten NTT', url_path='kabupaten-ntt'),
                     st.Page(halaman_simulasi, title='Simulasi skenario', url_path='simulasi'),
                     st.Page(halaman_tentang, title='Tentang data dan model', url_path='tentang')],
                    position='top')
nav.run()
