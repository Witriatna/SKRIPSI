"""UI admin untuk eksperimen retraining dan unduhan kandidat."""
import pandas as pd
import streamlit as st
from retraining import prepare,train_candidate,snapshot_hashes
from storage import open_store


def render_training(data_dir,model_dir,config,research_loader):
    if not st.session_state.get('logged_in'):
        st.error('Akses ditolak.'); return
    st.title('Retraining & versi kandidat')
    st.info('Model penelitian tetap aktif untuk publik. Data disetujui dari wilayah latih asli saja yang dapat dipakai. Kandidat hanya untuk eksperimen Admin.')
    st.caption('Nested GroupKFold membandingkan kontrol dan kandidat pada baris validasi asli yang sama. Scaling dan tuning terjadi di dalam fold. Data uji lama ditampilkan hanya sebagai audit retrospektif, bukan dasar promosi.')
    try:
        store=open_store(data_dir)
        research=research_loader()
        manifest=pd.read_csv(data_dir/'split_manifest.csv')
        train,test,new,audit=prepare(research,manifest,store.table(),config)
        for c,label,n in zip(st.columns(3),['Latih asli','Tambahan layak','Uji terkunci'],[len(train),len(new),len(test)]): c.metric(label,n)
        if not audit.empty:
            st.dataframe(audit,hide_index=True,use_container_width=True)
        if new.empty:
            st.warning('Belum ada data tambahan yang memenuhi syarat retraining.')
        else:
            st.bar_chart(new.group_lokasi.value_counts())
        st.caption('Proses berjalan sinkron pada CPU, gunakan VS Code untuk pelatihan; hosting dengan batas CPU/memori dapat gagal. Grid ringkas tahap pengembangan berbeda dari grid penelitian asli.')
        confirm=st.checkbox('Saya memahami bahwa kandidat tidak mengganti model penelitian dan uji lama bukan uji independen baru.')
        if st.button('Latih kandidat SVR & XGBoost',type='primary',disabled=new.empty or not confirm):
            status=st.empty()
            try:
                with st.spinner('Nested GroupKFold dan fit final berjalan...'):
                    cid,report,bundle=train_candidate(train,new,test,config,snapshot_hashes(data_dir,model_dir),progress=status.info)
                    store.save_candidate(cid,report,bundle)
                status.success('Kandidat tersimpan: '+cid)
            except Exception as exc:
                status.error('Pelatihan gagal. Model asli tidak berubah. '+str(exc))
        st.divider(); st.subheader('Riwayat kandidat')
        versions=store.candidates()
        if not versions:
            st.info('Belum ada kandidat tersimpan.'); return
        cid=st.selectbox('Versi kandidat',[v['id'] for v in versions])
        report,bundle=store.candidate(cid)
        st.caption(f"Latih asli {report['n_original_train']} + tambahan {report['n_new']} | Uji lama {report['n_original_test']}")
        cv=pd.DataFrame(report['cv']); st.subheader('Nested CV — validasi asli yang sama')
        st.dataframe(cv.round(4),hide_index=True,use_container_width=True)
        st.bar_chart(cv.pivot(index='Model',columns='Versi',values='MAE'))
        st.subheader('Audit data uji lama (retrospektif)')
        st.dataframe(pd.DataFrame(report['holdout_retrospective']).round(4),hide_index=True,use_container_width=True)
        st.warning('Jangan memilih atau mempromosikan kandidat berdasarkan uji lama. Untuk klaim generalisasi baru, siapkan data uji independen yang belum pernah dipakai.')
        with st.expander('Parameter, provenance dan fold'):
            st.json({k:report[k] for k in ['params','grid','source_hashes','added_samples','folds']})
        st.download_button('Unduh kandidat dan laporan (ZIP)',bundle,cid+'.zip','application/zip')
    except Exception as exc:
        st.error('Retraining tidak tersedia. Periksa snapshot, konfigurasi penyimpanan, serta koneksi database.')
