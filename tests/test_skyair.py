import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import tempfile
from datetime import datetime, timedelta
import unittest
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from dataset_store import DatasetStore,WIB
from sky_features import extract_features,FEATURE_COLUMNS
from retraining import prepare, train_candidate, load_candidate, metrics,snapshot_hashes

BASE=Path(__file__).resolve().parents[1]
CONFIG=json.loads((BASE/'models/konfigurasi_model.json').read_text())
RESEARCH=pd.read_csv(BASE/'data/dataset_fitur_aqi.csv')
SPLIT=pd.read_csv(BASE/'data/split_manifest.csv')
PROV={'feature_mode':'sky','model_id':CONFIG['segformer_model_id'],'revision':CONFIG['segformer_revision'],'image_size':CONFIG['image_size'],'mask_grid_size':CONFIG['mask_grid_size'],'sky_id':CONFIG['sky_id']}

class SkyAirTests(unittest.TestCase):
    def test_mask(self):
        bgr=np.zeros((256,256,3),np.uint8); bgr[:128,:,2]=255
        mask=np.zeros((256,256),bool); mask[:128]=True
        f=extract_features(bgr,mask)
        self.assertEqual(list(f),FEATURE_COLUMNS)
        self.assertEqual(f['R_mean'],1)
        self.assertEqual(f['R_std'],0)
        with self.assertRaises(ValueError): extract_features(bgr,np.zeros_like(mask))

    def test_original_models(self):
        tr,te,_,_=prepare(RESEARCH,SPLIT,pd.DataFrame(),CONFIG)
        self.assertEqual((len(tr),len(te)),(414,105))
        svr=joblib.load(BASE/'models/model_svr_aqi.joblib')
        scaler=joblib.load(BASE/'models/scaler_xgboost_aqi.joblib')
        xgb=XGBRegressor(); xgb.load_model(BASE/'models/model_xgboost_aqi.json')
        ref=pd.read_csv(BASE/'evaluasi/evaluasi_data_uji_wilayah.csv').set_index('Model')
        for name,p in [('SVR',svr.predict(te[FEATURE_COLUMNS])),('XGBoost',xgb.predict(scaler.transform(te[FEATURE_COLUMNS])))]:
            for k,v in metrics(te.aqi,p).items(): self.assertAlmostEqual(v,ref.loc[name,k],places=4)

    def test_storage_and_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=DatasetStore(Path(tmp)/'test.sqlite3')
            t=(datetime.now(WIB)-timedelta(days=1)).isoformat()
            meta=dict(wilayah='Cileungsi',titik_lokasi='test',perangkat='test',sumber_aqi='test',waktu_langit=t,waktu_aqi=t,aqi=123,catatan='fixture')
            # fixture only: not a real uploaded image or genuine training sample
            f=RESEARCH.iloc[0][FEATURE_COLUMNS].to_dict()
            sid=store.add(b'fixture sky',b'fixture aqi','.jpg','.png',meta,f,75,PROV)
            with self.assertRaises(ValueError): store.add(b'fixture sky',b'new aqi','.jpg','.png',meta,f,75,PROV)
            store.review(sid,1,'Disetujui','Fixture review')
            other=store.add(b'other sky',b'other aqi','.jpg','.png',dict(meta,wilayah='Gunung Putri'),f,75,PROV)
            store.review(other,1,'Disetujui','Fixture review')
            tr,te,new,audit=prepare(RESEARCH,SPLIT,store.table(),CONFIG)
            self.assertEqual(len(new),1); self.assertEqual(new.iloc[0].Id_foto,sid)
            self.assertEqual(audit.set_index('Id_foto').loc[other,'alasan'],'Bukan wilayah latih asli')
            self.assertTrue(set(tr.group_lokasi).isdisjoint(te.group_lokasi))
            # small grid only for smoke test, not the real experiment
            grid={'SVR':{'model__C':[1],'model__epsilon':[.2],'model__gamma':[.01]},'XGBoost':{'model__n_estimators':[5],'model__max_depth':[2],'model__learning_rate':[.03]}}
            before=snapshot_hashes(BASE/'data',BASE/'models')
            cid,report,bundle=train_candidate(tr,new,te,CONFIG,before,grids=grid)
            self.assertEqual(len(report['folds']),16)
            self.assertEqual(report['n_new'],1)
            self.assertEqual(before,snapshot_hashes(BASE/'data',BASE/'models'))
            for fold in report['folds']:
                if fold['versi']=='Kandidat' and 'Cileungsi' in fold['grup_validasi']:
                    same=next(x for x in report['folds'] if x['fold']==fold['fold'] and x['model']==fold['model'] and x['versi']=='Kontrol')
                    self.assertEqual(fold['n_latih'],same['n_latih'])
            store.save_candidate(cid,report,bundle)
            r,b=store.candidate(cid); self.assertEqual(r['id'],cid)
            for model in load_candidate(b,CONFIG): self.assertTrue(np.isfinite(model.predict(te[FEATURE_COLUMNS])).all())
            self.assertEqual(len(store.candidates()),1)
            store.edit(sid,2,meta); self.assertEqual(store.get(sid)[0]['status_review'],'Menunggu review')
            with self.assertRaises(ValueError): store.delete(sid,2)
            self.assertTrue(store.backup_record(sid).startswith(b'PK'))
            store.delete(sid,3); self.assertEqual(len(store.table()),1)

if __name__=='__main__': unittest.main()
