"""Pilih penyimpanan. Jika PostgreSQL dikonfigurasi, jangan fallback diam-diam."""
import os
from dataset_store import DatasetStore


def open_store(data_dir):
    import streamlit as st
    url=os.getenv('SKYAIR_DATABASE_URL','')
    if not url:
        try:
            url=st.secrets.get('storage',{}).get('database_url','')
        except FileNotFoundError:
            pass
    return DatasetStore(data_dir/'tambahan'/'dataset_baru.sqlite3',database_url=url or None)
