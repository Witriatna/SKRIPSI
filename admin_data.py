"""Halaman Admin, hanya dapat dipanggil setelah autentikasi."""
from datetime import datetime
from io import BytesIO
import json
import pandas as pd
import streamlit as st
from PIL import Image
from dataset_store import WIB, STATUSES
from storage import open_store


def image_ext(raw):
    with Image.open(BytesIO(raw)) as img:
        return {'JPEG': '.jpg', 'PNG': '.png'}[img.format]


def metadata_fields(prefix, record=None):
    record = record or {}
    now = datetime.now(WIB)
    sky = datetime.fromisoformat(record['waktu_langit']) if 'waktu_langit' in record else now
    aqi = datetime.fromisoformat(record['waktu_aqi']) if 'waktu_aqi' in record else now
    a,b = st.columns(2)
    wilayah = a.text_input('Wilayah pengambilan', value=record.get('wilayah',''), key=prefix+'wilayah')
    titik = b.text_input('Titik lokasi (nama/identitas)', value=record.get('titik_lokasi',''), key=prefix+'titik')
    perangkat = a.text_input('Perangkat pengambilan foto', value=record.get('perangkat',''), key=prefix+'device')
    sumber = b.text_input('Sumber AQI aktual (mis. AccuWeather)', value=record.get('sumber_aqi',''), key=prefix+'source')
    sd = a.date_input('Tanggal foto langit (WIB)', value=sky.date(), max_value=now.date(), key=prefix+'sd')
    stime = a.time_input('Jam foto langit (WIB)', value=sky.time().replace(second=0,microsecond=0), key=prefix+'st')
    ad = b.date_input('Tanggal referensi AQI (WIB)', value=aqi.date(), max_value=now.date(), key=prefix+'ad')
    atime = b.time_input('Jam referensi AQI (WIB)', value=aqi.time().replace(second=0,microsecond=0), key=prefix+'at')
    value = st.number_input('AQI aktual (0–500)', min_value=0., max_value=500., value=float(record['aqi']) if 'aqi' in record else None, step=1., key=prefix+'aqi')
    note = st.text_area('Catatan kondisi cuaca / pengambilan (opsional)', value=record.get('catatan',''), key=prefix+'note', max_chars=2000)
    return dict(wilayah=wilayah,titik_lokasi=titik,perangkat=perangkat,sumber_aqi=sumber,
                waktu_langit=datetime.combine(sd,stime,tzinfo=WIB).isoformat(),waktu_aqi=datetime.combine(ad,atime,tzinfo=WIB).isoformat(),aqi=value,catatan=note)


def render_admin(*, data_dir, research_loader, dataset_summary, decode, detector, features, sky_valid, show_validation, config):
    if not st.session_state.get('logged_in',False):
        st.error('Akses ditolak. Silakan login.')
        return
    st.title('Dashboard Admin — Manajemen Dataset')
    st.info('Dataset penelitian dan model dikunci. Data tambahan tidak digunakan untuk prediksi atau retraining otomatis. Gunakan halaman Retraining untuk membuat kandidat.')
    try:
        store = open_store(data_dir)
    except Exception as exc:
        st.error('Penyimpanan tidak dapat dibuka. Periksa konfigurasi dan koneksi database.')
        return
    if (data_dir/'dataset_baru_masked.csv').exists():
        st.warning('CSV data tambahan versi lama terdeteksi. File itu tetap aman, tetapi tidak diimpor otomatis karena belum mempunyai pasangan foto AQI dan metadata lengkap.')
        st.download_button('Unduh CSV lama', (data_dir/'dataset_baru_masked.csv').read_bytes(), 'dataset_baru_masked.csv', 'text/csv')
    tab0, tab1, tab2 = st.tabs(['Dataset penelitian', 'Tambah pasangan foto', 'Kelola & review'])
    with tab0:
        try:
            research = research_loader()
            if research is None:
                st.error('Dataset penelitian tidak tersedia.')
            else:
                dataset_summary(research)
                st.download_button('Unduh snapshot penelitian', (data_dir/'dataset_fitur_aqi.csv').read_bytes(), 'dataset_fitur_aqi.csv', 'text/csv')
                st.download_button('Unduh split manifest', (data_dir/'split_manifest.csv').read_bytes(), 'split_manifest.csv', 'text/csv')
        except Exception as exc:
            st.error(f'Dataset penelitian tidak dapat dibaca: {exc}')
    with tab1:
        st.caption('Unggah foto langit dan tangkapan layar nilai AQI dari waktu pengamatan yang sama. Nilai AQI diisi manual dan perlu diverifikasi terhadap bukti.')
        with st.form('new_pair',clear_on_submit=False):
            c1,c2=st.columns(2)
            sky_file=c1.file_uploader('Foto langit', type=['jpg','jpeg','png'], key='new_upload_sky')
            aqi_file=c2.file_uploader('Foto bukti AQI', type=['jpg','jpeg','png'], key='new_upload_aqi')
            meta=metadata_fields('new_')
            submitted=st.form_submit_button('Validasi & simpan data',type='primary')
        if submitted:
            try:
                if sky_file is None or aqi_file is None or meta['aqi'] is None:
                    raise ValueError('Kedua foto dan nilai AQI wajib diisi.')
                from dataset_store import validate_metadata
                validate_metadata(meta)
                research=research_loader()
                if research is None or 'sha256_langit' not in research:
                    raise ValueError('Dataset penelitian atau hash foto tidak tersedia; duplikasi tidak dapat diperiksa.')
                sky_raw,aqi_raw=sky_file.getvalue(),aqi_file.getvalue()
                bgr=decode(sky_raw)
                decode(aqi_raw) # bukti AQI diperiksa formatnya saja, bukan disegmentasi
                with st.spinner('Memeriksa dan mengekstraksi area langit...'):
                    fraction,mask=detector(bgr)
                show_validation(bgr,fraction,mask)
                if not sky_valid(fraction):
                    raise ValueError('Foto langit tidak memenuhi ambang aplikasi.')
                sid=store.add(sky_raw,aqi_raw,image_ext(sky_raw),image_ext(aqi_raw),meta,
                    features(bgr,mask),fraction*100,
                    {'feature_mode':'sky','model_id':config['segformer_model_id'],'revision':config['segformer_revision'],
                     'image_size':config['image_size'],'mask_grid_size':config['mask_grid_size'],
                     'sky_id':config['sky_id'],'original_sky_name':sky_file.name,'original_aqi_name':aqi_file.name},
                    set(research['sha256_langit'].dropna().astype(str)))
                st.success(f'Data {sid} disimpan dengan status Menunggu review.')
            except Exception as exc:
                st.error(f'Data tidak disimpan: {exc}')
    with tab2:
        try:
            df=store.table()
            if df.empty:
                st.info('Belum ada data tambahan.')
                return
            c1,c2,c3=st.columns(3)
            for col,status in zip((c1,c2,c3),STATUSES):
                col.metric(status,int(df.status_review.eq(status).sum()))
            statuses=st.multiselect('Filter status',list(STATUSES),default=list(STATUSES))
            query=st.text_input('Cari ID atau wilayah',key='search_new').strip()
            filtered=df[df.status_review.isin(statuses)]
            if query:
                filtered=filtered[filtered.Id_foto.str.contains(query,case=False,regex=False)|filtered.wilayah.str.contains(query,case=False,regex=False)]
            st.dataframe(filtered[['Id_foto','wilayah','aqi','waktu_langit','selisih_menit','sky_coverage_pct','status_review']],hide_index=True,use_container_width=True)
            st.download_button('Unduh semua metadata & fitur (CSV)',df.to_csv(index=False).encode('utf-8-sig'),'dataset_baru_masked.csv','text/csv')
            approved=df[df.status_review.eq('Disetujui')]
            st.download_button('Unduh data disetujui (CSV)',approved.to_csv(index=False).encode('utf-8-sig'),'dataset_baru_disetujui.csv','text/csv',disabled=approved.empty)
            if filtered.empty:
                st.info('Tidak ada data yang sesuai dengan filter.')
                return
            sid=st.selectbox('Pilih sampel',filtered.Id_foto.tolist())
            record,sky,aqi=store.get(sid)
            prefix=f'{sid}_{record["version"]}_'
            a,b=st.columns(2)
            a.image(sky,caption='Foto langit asli',use_container_width=True)
            b.image(aqi,caption='Bukti AQI asli',use_container_width=True)
            st.write(f"**AQI:** {record['aqi']} | **Area langit:** {record['sky_coverage_pct']:.1f}% | **Selisih waktu:** {record['selisih_menit']:.1f} menit")
            st.caption('Bukti, kesesuaian waktu dan hasil segmentasi harus diperiksa manusia. Persetujuan bukan jaminan bahwa label benar.')
            st.download_button('Unduh pasangan foto & metadata (ZIP)',store.backup_record(sid),sid+'.zip','application/zip')
            with st.expander('Edit metadata'):
                with st.form(prefix+'edit_form'):
                    updated=metadata_fields(prefix,record)
                    save=st.form_submit_button('Simpan perubahan (reset status review)')
                if save:
                    store.edit(sid,record['version'],updated)
                    st.rerun()
            with st.form(prefix+'review_form'):
                status=st.selectbox('Status review',list(STATUSES),index=STATUSES.index(record['status_review']))
                note=st.text_area('Catatan hasil review',value=record['catatan_review'],max_chars=2000)
                review=st.form_submit_button('Simpan hasil review')
            if review:
                store.review(sid,record['version'],status,note)
                st.rerun()
            with st.expander('Hapus data tambahan'):
                confirm=st.checkbox('Saya sudah mencadangkan data dan memahami kedua foto ikut dihapus.',key=prefix+'confirm')
                if st.button('Hapus sampel',disabled=not confirm,key=prefix+'delete'):
                    store.delete(sid,record['version'])
                    st.rerun()
        except Exception as exc:
            st.error(f'Pengelolaan data gagal: {exc}')
    st.caption('Untuk melatih kandidat, buka menu Retraining.')
