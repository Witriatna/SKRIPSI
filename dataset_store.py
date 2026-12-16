"""Penyimpanan lokal data tambahan. Data/model penelitian tidak pernah ditulis."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import json
import math
import sqlite3
import uuid
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
from sky_features import FEATURE_COLUMNS

WIB = ZoneInfo('Asia/Jakarta')
STATUSES = ('Menunggu review', 'Disetujui', 'Ditolak')
META_KEYS = ('wilayah', 'titik_lokasi', 'perangkat', 'sumber_aqi', 'waktu_langit', 'waktu_aqi', 'aqi', 'catatan')


def now():
    return datetime.now(WIB).isoformat(timespec='seconds')


def validate_metadata(meta):
    result = {k: str(meta.get(k, '')).strip() for k in META_KEYS if k != 'aqi'}
    for k in ('wilayah', 'titik_lokasi', 'perangkat', 'sumber_aqi'):
        if not result[k]:
            raise ValueError(f'Kolom {k} wajib diisi.')
        if len(result[k]) > 250:
            raise ValueError(f'Kolom {k} terlalu panjang.')
    if len(result['catatan']) > 2000:
        raise ValueError('Catatan maksimal 2000 karakter.')
    aqi = float(meta['aqi'])
    if not math.isfinite(aqi) or not 0 <= aqi <= 500:
        raise ValueError('AQI aktual harus 0–500.')
    result['aqi'] = aqi
    times = []
    for k in ('waktu_langit', 'waktu_aqi'):
        dt = datetime.fromisoformat(result[k])
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=WIB)
        dt = dt.astimezone(WIB)
        if dt > datetime.now(WIB):
            raise ValueError('Waktu pengambilan tidak boleh berada di masa depan.')
        result[k] = dt.isoformat(timespec='seconds')
        times.append(dt)
    result['selisih_menit'] = abs((times[0] - times[1]).total_seconds()) / 60
    return result


class DatasetStore:
    def __init__(self, path, database_url=None):
        self.database_url = database_url
        self.integrity_errors = (sqlite3.IntegrityError,)
        if database_url:
            import psycopg
            self.integrity_errors += (psycopg.IntegrityError,)
        self.path = Path(path)
        if not self.database_url:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY, sky_hash TEXT NOT NULL UNIQUE, aqi_hash TEXT NOT NULL UNIQUE,
                sky_name TEXT NOT NULL, aqi_name TEXT NOT NULL,
                sky_blob BLOB NOT NULL, aqi_blob BLOB NOT NULL,
                metadata TEXT NOT NULL, features TEXT NOT NULL, coverage REAL NOT NULL,
                provenance TEXT NOT NULL, status TEXT NOT NULL, review_note TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS model_candidates (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, manifest TEXT NOT NULL, bundle BLOB NOT NULL
            )''')

    @contextmanager
    def connect(self):
        if self.database_url:
            import psycopg
            from psycopg.rows import dict_row
            with psycopg.connect(self.database_url, connect_timeout=10, row_factory=dict_row) as conn:
                yield _PostgresAdapter(conn)
            return
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, sky_raw, aqi_raw, sky_ext, aqi_ext, meta, features, coverage, provenance,
            existing_sky_hashes=()):
        meta = validate_metadata(meta)
        if not sky_raw or not aqi_raw or max(len(sky_raw), len(aqi_raw)) > 20*1024*1024:
            raise ValueError('Kedua gambar wajib tersedia, maksimal 20 MB per gambar.')
        if sky_ext not in ('.jpg', '.png') or aqi_ext not in ('.jpg', '.png'):
            raise ValueError('Ekstensi gambar tidak valid.')
        sh, ah = (hashlib.sha256(x).hexdigest() for x in (sky_raw, aqi_raw))
        if sh == ah:
            raise ValueError('Foto langit dan bukti AQI tidak boleh identik.')
        if sh in existing_sky_hashes or ah in existing_sky_hashes:
            raise ValueError('Foto identik dengan foto langit pada dataset penelitian.')
        if set(features) != set(FEATURE_COLUMNS):
            raise ValueError('Fitur tidak lengkap.')
        f = {k: float(features[k]) for k in FEATURE_COLUMNS}
        if not all(math.isfinite(v) and v >= 0 for v in f.values()):
            raise ValueError('Fitur tidak valid.')
        if not all(f[k] <= 1 for k in FEATURE_COLUMNS[:-1]):
            raise ValueError('Fitur normalisasi di luar 0–1.')
        if not math.isclose(f['contrast_brightness_ratio'], f['contrast']/(f['brightness']+1e-8), rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError('Rasio fitur tidak sesuai.')
        if not math.isfinite(coverage) or not 0 <= coverage <= 100:
            raise ValueError('Persentase langit tidak valid.')
        sid = 'NEW_' + uuid.uuid4().hex
        stamp = now()
        try:
            with self.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                if db.execute('SELECT 1 FROM samples WHERE sky_hash IN (?,?) OR aqi_hash IN (?,?)', (sh,ah,sh,ah)).fetchone():
                    raise ValueError('Salah satu foto sudah digunakan pada data tambahan.')
                db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (sid, sh, ah, sid+'_Langit'+sky_ext, sid+'_AQI'+aqi_ext, sky_raw, aqi_raw,
                            json.dumps(meta, ensure_ascii=False), json.dumps(f), coverage,
                            json.dumps(provenance, ensure_ascii=False), STATUSES[0], '', stamp, stamp, 1))
        except self.integrity_errors as exc:
            raise ValueError('Foto duplikat atau konflik penyimpanan.') from exc
        return sid

    def table(self):
        with self.connect() as db:
            rows = db.execute('SELECT id,sky_hash,aqi_hash,sky_name,aqi_name,metadata,features,coverage,provenance,status,review_note,created_at,updated_at,version FROM samples ORDER BY created_at DESC,id').fetchall()
        records = []
        for row in rows:
            records.append(self.flatten(row))
        return pd.DataFrame(records)

    @staticmethod
    def flatten(row):
        return {'Id_foto': row['id'], 'Filename_Langit': row['sky_name'], 'Filename_AQI': row['aqi_name'],
                **json.loads(row['metadata']), 'sky_coverage_pct': row['coverage'],
                'sha256_langit': row['sky_hash'], 'sha256_aqi': row['aqi_hash'],
                'status_review': row['status'], 'catatan_review': row['review_note'],
                'split': 'pending', 'created_at': row['created_at'], 'updated_at': row['updated_at'],
                'version': row['version'], 'provenance': row['provenance'], **json.loads(row['features'])}

    def get(self, sid):
        with self.connect() as db:
            row = db.execute('SELECT * FROM samples WHERE id=?', (sid,)).fetchone()
        if row is None:
            raise ValueError('Data tidak ditemukan.')
        return self.flatten(row), bytes(row['sky_blob']), bytes(row['aqi_blob'])

    def edit(self, sid, version, meta):
        meta = validate_metadata(meta)
        with self.connect() as db:
            cur = db.execute('UPDATE samples SET metadata=?,status=?,review_note=?,updated_at=?,version=version+1 WHERE id=? AND version=?',
                             (json.dumps(meta, ensure_ascii=False), STATUSES[0], '', now(), sid, int(version)))
            if cur.rowcount != 1:
                raise ValueError('Data telah berubah. Muat ulang halaman sebelum mengedit.')

    def review(self, sid, version, status, note):
        if status not in STATUSES:
            raise ValueError('Status tidak valid.')
        if not note.strip() or len(note) > 2000:
            raise ValueError('Catatan review wajib diisi (maksimal 2000 karakter).')
        with self.connect() as db:
            cur = db.execute('UPDATE samples SET status=?,review_note=?,updated_at=?,version=version+1 WHERE id=? AND version=?',
                             (status, note.strip(), now(), sid, int(version)))
            if cur.rowcount != 1:
                raise ValueError('Data telah berubah. Muat ulang halaman.')

    def delete(self, sid, version):
        with self.connect() as db:
            cur = db.execute('DELETE FROM samples WHERE id=? AND version=?', (sid, int(version)))
            if cur.rowcount != 1:
                raise ValueError('Data telah berubah atau tidak ditemukan.')

    def backup_record(self, sid):
        record, sky, aqi = self.get(sid)
        out = BytesIO()
        with ZipFile(out, 'w', ZIP_DEFLATED) as z:
            z.writestr('metadata.json', json.dumps(record, indent=2, ensure_ascii=False))
            z.writestr('foto_langit/'+record['Filename_Langit'], sky)
            z.writestr('foto_aqi/'+record['Filename_AQI'], aqi)
        return out.getvalue()

    def save_candidate(self, candidate_id, manifest, bundle):
        if not bundle or len(bundle) > 50 * 1024 * 1024:
            raise ValueError('Paket kandidat kosong atau terlalu besar.')
        with self.connect() as db:
            db.execute('INSERT INTO model_candidates VALUES (?,?,?,?)',
                       (candidate_id, now(), json.dumps(manifest, ensure_ascii=False, allow_nan=False), bundle))

    def candidates(self):
        with self.connect() as db:
            rows = db.execute('SELECT id,created_at,manifest FROM model_candidates ORDER BY created_at DESC,id').fetchall()
        return [dict(id=r['id'], created_at=r['created_at'], manifest=json.loads(r['manifest'])) for r in rows]

    def candidate(self, candidate_id):
        with self.connect() as db:
            r = db.execute('SELECT manifest,bundle FROM model_candidates WHERE id=?', (candidate_id,)).fetchone()
        if r is None:
            raise ValueError('Kandidat tidak ditemukan.')
        return json.loads(r['manifest']), bytes(r['bundle'])


class _PostgresAdapter:
    """SQL internal tetap sama; parameter ditangani driver, bukan interpolasi."""
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        if sql == 'BEGIN IMMEDIATE':
            # Serialisasi pengecekan hash lintas dua kolom pada PostgreSQL.
            return self.conn.execute('LOCK TABLE samples IN SHARE ROW EXCLUSIVE MODE')
        return self.conn.execute(sql.replace('?', '%s').replace(' BLOB', ' BYTEA').replace(' REAL', ' DOUBLE PRECISION'), params)
