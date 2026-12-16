"""Eksperimen kandidat; split penelitian dan model lama tidak pernah ditulis."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import re
import uuid
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from sky_features import FEATURE_COLUMNS as FEATURES

KEYS = ['Id_foto', 'Filename_Langit', 'group_lokasi', 'aqi']
DEFAULT_GRIDS = {
    'SVR': {'model__C':[1,10], 'model__epsilon':[0.1,0.2], 'model__gamma':[0.01,'scale']},
    'XGBoost': {'model__n_estimators':[100,200], 'model__max_depth':[2,4],
                'model__learning_rate':[0.03,0.1], 'model__subsample':[1.0], 'model__colsample_bytree':[0.8]},
}


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).casefold())


def validate_numeric(df):
    nums = df[FEATURES+['aqi']].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(nums.to_numpy()).all() or not nums.aqi.between(0,500).all():
        raise ValueError('Fitur/target tidak valid.')
    if not nums[FEATURES[:-1]].apply(lambda col: col.between(0,1)).all().all():
        raise ValueError('Fitur di luar rentang normalisasi.')
    if not np.isclose(nums[FEATURES[-1]],nums.contrast/(nums.brightness+1e-8),rtol=1e-4,atol=1e-5).all():
        raise ValueError('Rasio fitur tidak konsisten.')
    return nums


def prepare(research, manifest, additions, config):
    """Hanya wilayah latih asli; data uji tetap asli. Tidak menebak grup lokasi baru."""
    if research is None or research.Id_foto.duplicated().any() or manifest.Id_foto.duplicated().any():
        raise ValueError('Snapshot/split tidak valid.')
    if 'split' in research.columns:
        research = research.drop(columns='split')
    merged = research.merge(manifest[KEYS+['split']], on=KEYS, how='outer', indicator=True, validate='one_to_one')
    if not merged['_merge'].eq('both').all() or not merged.split.isin(['train','test']).all():
        raise ValueError('Snapshot tidak sesuai split manifest.')
    merged[FEATURES+['aqi']] = validate_numeric(merged)
    train = merged[merged.split.eq('train')].copy()
    test = merged[merged.split.eq('test')].copy()
    if train.empty or test.empty or set(train.group_lokasi)&set(test.group_lokasi):
        raise ValueError('Split wilayah tidak valid.')
    groups = {norm(g):g for g in train.group_lokasi.unique()}
    if set(groups) != {norm(g) for g in config['train_regions']} or len(groups)<3:
        raise ValueError('Wilayah latih tidak sesuai konfigurasi.')
    existing = set(merged.sha256_langit.dropna().astype(str))
    seen=set(existing)
    accepted=[]; audit=[]
    for r in additions.to_dict('records'):
        sid=r.get('Id_foto','?'); reason=''; g=groups.get(norm(r.get('wilayah','')))
        if r.get('status_review')!='Disetujui': reason='Belum disetujui'
        elif not g: reason='Bukan wilayah latih asli'
        elif r.get('sha256_langit') in seen or r.get('sha256_aqi') in seen: reason='Hash duplikat'
        else:
            try:
                prov=json.loads(r['provenance'])
                expected={'feature_mode':'sky','model_id':config['segformer_model_id'],'revision':config['segformer_revision'],
                          'image_size':config['image_size'],'mask_grid_size':config['mask_grid_size'],'sky_id':config['sky_id']}
                if any(prov.get(k)!=v for k,v in expected.items()): raise ValueError('Preprocessing berbeda')
                if not np.isfinite(float(r['sky_coverage_pct'])) or not 20 <= float(r['sky_coverage_pct']) <= 100:
                    raise ValueError('Coverage tidak valid')
                if not r.get('sha256_langit') or not r.get('sha256_aqi'): raise ValueError('Hash kosong')
                if sid in set(merged.Id_foto) or sid in {a['Id_foto'] for a in accepted}: raise ValueError('ID duplikat')
                numeric=validate_numeric(pd.DataFrame([r])).iloc[0].to_dict()
                accepted.append({**numeric,'Id_foto':sid,'group_lokasi':g,'version':int(r['version']),
                                 'sha256_langit':r['sha256_langit'],'sha256_aqi':r['sha256_aqi']})
                seen.update([r['sha256_langit'],r['sha256_aqi']])
            except (ValueError,KeyError,TypeError) as exc: reason=str(exc)
        audit.append({'Id_foto':sid,'wilayah':r.get('wilayah',''),'status':'Diterima' if not reason else 'Dikecualikan','alasan':reason})
    new=pd.DataFrame(accepted, columns=FEATURES+['aqi','Id_foto','group_lokasi','version','sha256_langit','sha256_aqi'])
    return train.reset_index(drop=True),test.reset_index(drop=True),new,pd.DataFrame(audit,columns=['Id_foto','wilayah','status','alasan'])


def estimators():
    return {'SVR':Pipeline([('scaler',MinMaxScaler()),('model',SVR(kernel='rbf'))]),
            'XGBoost':Pipeline([('scaler',MinMaxScaler()),('model',XGBRegressor(objective='reg:squarederror',random_state=42,n_jobs=1,verbosity=0))])}


def tune(estimator,grid,df):
    g=df.group_lokasi; n=g.nunique()
    if n<2: raise ValueError('GroupKFold perlu minimal dua grup.')
    search=GridSearchCV(clone(estimator),grid,cv=GroupKFold(n_splits=n),scoring='neg_mean_absolute_error',n_jobs=1,error_score='raise')
    search.fit(df[FEATURES],df.aqi,groups=g)
    return search.best_estimator_,search.best_params_


def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float); nz=y!=0
    return {'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'R2':float(r2_score(y,p)) if len(y)>1 and np.ptp(y)>0 else None,
            'MAPE (%)':float(np.mean(np.abs((y[nz]-p[nz])/y[nz]))*100) if nz.any() else None}


def train_candidate(train,new,test,config,source_hashes,grids=None,progress=lambda msg:None):
    if new.empty: raise ValueError('Tidak ada data tambahan yang layak.')
    grids=grids or DEFAULT_GRIDS
    specs=estimators(); groups=train.group_lokasi; n=groups.nunique()
    if n<3 or set(new.group_lokasi)-set(groups): raise ValueError('Grup tidak valid.')
    if set(groups)&set(test.group_lokasi): raise ValueError('Data uji bocor ke latih.')
    # Nested CV: validation rows always identical ORIGINAL training rows.
    oof={(version,name):np.full(len(train),np.nan) for version in ['Kontrol','Kandidat'] for name in ['Baseline_median',*specs]}
    folds=[]
    for fold,(ti,vi) in enumerate(GroupKFold(n_splits=n).split(train,groups=groups),1):
        orig=train.iloc[ti]; val=train.iloc[vi]; vg=set(val.group_lokasi)
        extra=new[~new.group_lokasi.isin(vg)]
        for version,fit in [('Kontrol',orig),('Kandidat',pd.concat([orig,extra],ignore_index=True))]:
            if set(fit.group_lokasi)&vg: raise ValueError('Kebocoran grup validasi.')
            oof[version,'Baseline_median'][vi]=fit.aqi.median()
            for name,est in specs.items():
                progress(f'Fold {fold}/{n} — {version} {name}')
                best,params=tune(est,grids[name],fit)
                pred=best.predict(val[FEATURES]); oof[version,name][vi]=pred
                folds.append({'fold':fold,'versi':version,'model':name,'grup_validasi':sorted(vg),'n_latih':len(fit),'n_validasi':len(val),'params':params,**metrics(val.aqi,pred)})
    cv=[{'Versi':v,'Model':m,**metrics(train.aqi,p)} for (v,m),p in oof.items()]
    # Final fit: test not used for model choice, tuning or scaling.
    full=pd.concat([train,new],ignore_index=True); models={}; params={}
    for name,est in specs.items():
        progress('Fit final '+name)
        models[name],params[name]=tune(est,grids[name],full)
    holdout=[{'Model':'Baseline_median',**metrics(test.aqi,np.full(len(test),full.aqi.median()))}]
    holdout += [{'Model':name,**metrics(test.aqi,model.predict(test[FEATURES]))} for name,model in models.items()]
    cid='candidate_'+uuid.uuid4().hex[:16]
    report={'id':cid,'purpose':'Eksperimen, bukan pengganti otomatis','features':FEATURES,'config':config,
            'source_hashes':source_hashes,'n_original_train':len(train),'n_new':len(new),'n_original_test':len(test),
            'groups':sorted(groups.unique()),'added_samples':new[['Id_foto','group_lokasi','version','sha256_langit']].to_dict('records'),
            'grid':grids,'params':params,'cv':cv,'folds':folds,'holdout_retrospective':holdout,
            'sklearn':sklearn.__version__,'xgboost':xgboost.__version__}
    out=BytesIO()
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        for name,model in models.items():
            b=BytesIO(); joblib.dump(model,b); z.writestr(name+'.joblib',b.getvalue())
        z.writestr('data_tambahan_latih.csv',new.to_csv(index=False))
    return cid,report,out.getvalue()


def load_candidate(bundle,config):
    """Hanya paket yang dibuat aplikasi dan tersimpan di database tepercaya."""
    with ZipFile(BytesIO(bundle)) as z:
        report=json.loads(z.read('manifest.json'))
        if report['features']!=FEATURES or report['config']!=config:
            raise ValueError('Konfigurasi kandidat berbeda.')
        if report['sklearn']!=sklearn.__version__ or report['xgboost']!=xgboost.__version__:
            raise ValueError('Versi library berbeda dari saat kandidat dilatih.')
        return [joblib.load(BytesIO(z.read(name+'.joblib'))) for name in ('SVR','XGBoost')]


def snapshot_hashes(data_dir,model_dir):
    paths=[data_dir/'dataset_fitur_aqi.csv',data_dir/'split_manifest.csv',model_dir/'konfigurasi_model.json',
           model_dir/'model_svr_aqi.joblib',model_dir/'model_xgboost_aqi.json',model_dir/'scaler_xgboost_aqi.joblib',model_dir/'feature_columns.joblib']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
