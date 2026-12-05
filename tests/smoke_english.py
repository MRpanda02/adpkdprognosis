import io, re, os, sys
from pathlib import Path
APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
import numpy as np
import pandas as pd
import app_en as en
from streamlit.testing.v1 import AppTest
b=en.core.load_xgb(); lr=en.core.load_lr()
values={f:en.core.FEATURE_META.get(f, en.core.MNAR_FEATURES.get(f, {})).get('default',0) for f in b['features']}
frame=pd.DataFrame([values]); english=frame.rename(columns=en.FEATURE_NAMES)
p1, sv, base, _=en.core.predict_single_xgb(b, values)
result=en.batch_predictions(b,lr,english)
assert np.isclose(p1,result['XGBoost probability'][0],atol=5e-5)
pd.testing.assert_frame_equal(result,en.batch_predictions(b,lr,frame))
loaded=pd.read_excel(io.BytesIO(en.excel_bytes(english)))
pd.testing.assert_frame_equal(result,en.batch_predictions(b,lr,loaded),check_dtype=False)
assert not re.search('[\u4e00-\u9fff]',en.formula_text(lr))
for mode in ('bad','missing','binary','duplicate','infinity'):
    bad=english.copy()
    if mode=='bad': bad['Creatinine']='bad'
    if mode=='missing': bad=bad.drop(columns=['Creatinine'])
    if mode=='binary': bad['Proteinuria']=2
    if mode=='duplicate': bad['肌酐']=80
    if mode=='infinity': bad['Creatinine']=float('inf')
    try: en.batch_predictions(b,lr,bad)
    except ValueError: pass
    else: raise AssertionError(mode)
blank=english.copy(); blank['Creatinine']=np.nan
assert en.batch_predictions(b,lr,blank)['XGBoost probability'].notna().all()
print('PREDICTION',p1,'SHAP',sv is not None,'SHAP count',None if sv is None else len(sv))
at=AppTest.from_file(str(APP_DIR / 'app_en.py'),default_timeout=60).run()
assert not at.exception,[e.message for e in at.exception]
assert len(at.tabs)==6
at.button[0].click().run()
assert not at.exception,[e.message for e in at.exception]
assert len(at.metric)>=1
# Check text and all rendered table cells for untranslated Chinese.
for group in (at.title,at.subheader,at.caption,at.markdown,at.info,at.warning):
    for item in group:
        assert not re.search('[\u4e00-\u9fff]',str(item.value)),item.value
for df in at.dataframe:
    assert not re.search('[\u4e00-\u9fff]',df.value.to_string()),df.value
print('UI TABS',len(at.tabs),'METRICS',[(x.label,x.value) for x in at.metric])
print('PASS: original/English prediction parity, Excel round trip, invalid/missing/ambiguous/binary/infinite rejection, median imputation, six tabs, prediction UI, English text/tables/formula')
