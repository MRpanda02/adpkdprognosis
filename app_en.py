"""English interface for the existing ADPKD models. Run: streamlit run app_en.py."""
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import app as core

# Keep serialized feature keys and preprocessing unchanged; translate at the boundary.
FEATURE_NAMES = {
    'CysC': 'Cystatin C', 'NLR': 'Neutrophil-to-lymphocyte ratio',
    'eGFR_实验室': 'eGFR', '二氧化碳': 'Carbon dioxide',
    '囊肿感染史': 'History of cyst infection',
    '多囊肾首次确诊年龄（岁）': 'Age at first ADPKD diagnosis',
    '尿比重': 'Urine specific gravity', '尿素': 'Urea',
    '尿红细胞计数': 'Urine red blood cell count', '尿酸': 'Uric acid',
    '总胆红素': 'Total bilirubin', '报告年龄': 'Age at laboratory assessment',
    '甘油三酯': 'Triglycerides', '白蛋白': 'Albumin',
    '白蛋白球蛋白比': 'Albumin-to-globulin ratio',
    '肉眼血尿史': 'History of gross hematuria', '肌酐': 'Creatinine',
    '胆固醇': 'Cholesterol', '蛋白尿': 'Proteinuria', '血磷': 'Serum phosphorus',
    '血红蛋白': 'Hemoglobin', '血钾': 'Serum potassium',
    '首次发现高血压年龄（岁）': 'Age at hypertension onset',
}
WEIGHT_COLUMNS = {
    '排名': 'Rank', 'Permutation重要性(AUC下降)': 'Permutation importance (AUC decrease)',
    'LR系数方向': 'LR coefficient direction',
    '特征': 'Feature', 'SHAP全局重要性': 'Global SHAP importance',
    'XGBoost_Gain重要性': 'XGBoost Gain importance',
    'GBM_Impurity重要性': 'GBM Impurity importance',
    'LR标准化系数 β': 'Standardized LR coefficient beta',
}


def english_name(feature):
    return FEATURE_NAMES[feature]


def excel_bytes(frame):
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    return buffer.getvalue()


def to_model_columns(frame, features):
    """Accept English templates and legacy headers, rejecting ambiguous duplicates."""
    if frame.columns.duplicated().any():
        raise ValueError('Duplicate column names are not supported.')
    rename = {}
    for feature in features:
        name = english_name(feature)
        if name != feature and name in frame.columns and feature in frame.columns:
            raise ValueError(f'Provide only one column for {name}.')
        if name in frame.columns:
            rename[name] = feature
    result = frame.rename(columns=rename)
    missing = [english_name(f) for f in features if f not in result.columns]
    if missing:
        raise ValueError('Missing feature columns: ' + ', '.join(missing))
    return result


def batch_predictions(bundle, lr_bundle, frame):
    features = bundle['features']
    internal = to_model_columns(frame, features)
    numeric = internal[features].apply(pd.to_numeric, errors='coerce')
    # Blank cells follow the original training-median imputation policy.
    invalid = internal[features].notna() & numeric.isna()
    if invalid.any().any():
        raise ValueError('Feature values must be numeric. Use 0/1 for binary history fields.')
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError('Infinite values are not supported.')
    for feature in features:
        meta = core.FEATURE_META.get(feature, {})
        if meta.get('type') == 'binary' and not numeric[feature].dropna().isin([0, 1]).all():
            raise ValueError(f'{english_name(feature)} must be 0 or 1.')
    X = numeric.fillna(bundle['medians'])
    model = bundle.get('xgb_model') or bundle.get('gbm_model')
    probabilities = model.predict_proba(bundle['scaler'].transform(X))[:, 1]
    # Export model inputs with English headers only; do not echo identifying extra columns.
    result = internal[features].rename(columns=FEATURE_NAMES).copy()
    result['XGBoost probability'] = np.round(probabilities, 4)
    result['Risk group'] = np.where(probabilities >= .5, 'High risk', 'Low risk')
    if lr_bundle is not None:
        lr_features = lr_bundle['features']
        lr_X = internal[lr_features].apply(pd.to_numeric, errors='coerce').fillna(lr_bundle['medians'])
        result['LR probability'] = np.round(lr_bundle['lr_model'].predict_proba(
            lr_bundle['scaler'].transform(lr_X))[:, 1], 4)
    return result


def formula_text(bundle):
    lr, scaler = bundle['lr_model'], bundle['scaler']
    lines = ['ADPKD: simplified logistic regression reference',
             'This is a separate model, not an exact formula for XGBoost.',
             'Missing values are filled with training medians before standardization.',
             'z_i = (x_i - mean_i) / scale_i',
             f'logit = {lr.intercept_[0]:.10g} + sum(beta_i * z_i)',
             'P = 1 / (1 + exp(-logit))',
             'P >= 0.5: High risk; P < 0.5: Low risk', '',
             'Feature | beta | mean | scale']
    for f, beta, mean, scale in zip(bundle['features'], lr.coef_[0], scaler.mean_, scaler.scale_):
        lines.append(f'{english_name(f)} | {beta:.10g} | {mean:.10g} | {scale:.10g}')
    return '\n'.join(lines)


def main():
    st.set_page_config(page_title='ADPKD Prognosis — English', page_icon='🏥', layout='wide')
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    st.title('ADPKD Rapid Progression Prediction')
    st.markdown('Autosomal Dominant Polycystic Kidney Disease · XGBoost with 23 selected features')
    st.caption('Research use. Model outputs support research interpretation and do not establish a diagnosis.')
    try:
        bundle, lr_bundle, weights = core.load_xgb(), core.load_lr(), core.load_weights()
    except Exception:
        st.error('Unable to load model resources. Check the models directory and Python package versions.')
        st.stop()
    features = bundle['features']
    if set(features) != set(FEATURE_NAMES):
        st.error('The model feature schema does not match this interface.')
        st.stop()
    tabs = st.tabs(['1. Individual prediction', '2. Batch Excel prediction',
                    '3. Feature importance', '4. Prediction formulas',
                    '5. About and access', '6. Model details'])
    with tabs[0]:
        st.subheader('Enter baseline measurements')
        st.caption('Defaults are example inputs. Replace all measurements with the intended values.')
        values = {}
        with st.form('individual_prediction'):
            columns = st.columns(3)
            for i, feature in enumerate(features):
                meta = core.FEATURE_META.get(feature, core.MNAR_FEATURES.get(feature, {}))
                with columns[i % 3]:
                    label = english_name(feature)
                    unit = 'years' if meta.get('unit') == '岁' else meta.get('unit', '')
                    if meta['type'] == 'binary':
                        values[feature] = int(st.selectbox(label, ['No', 'Yes'], key=feature) == 'Yes')
                    elif meta['type'] == 'conditional_age':
                        has = st.selectbox('History of hypertension', ['No', 'Yes'])
                        age = st.number_input(label + ' (years)', min_value=0., max_value=100., value=50.)
                        values[feature] = age if has == 'Yes' else meta['no_condition_value']
                        st.caption('If No is selected, the model uses the original sentinel value 99.')
                    else:
                        values[feature] = st.number_input(
                            f'{label} ({unit})' if unit else label,
                            min_value=float(meta['min']), max_value=float(meta['max']),
                            value=float(meta['default']), key=feature, format='%.3f' if feature == '尿比重' else '%.2f')
            submitted = st.form_submit_button('Predict', type='primary')
        if submitted:
            probability, shap_values, base, _ = core.predict_single_xgb(bundle, values)
            st.metric('XGBoost probability', f'{probability:.3f}')
            st.write('Risk group: ' + ('High risk (rapid progression)' if probability >= .5 else 'Low risk (slow progression)'))
            st.caption('Classification threshold: 0.5')
            if shap_values is not None:
                order = np.argsort(np.abs(shap_values))[::-1][:12]
                fig, ax = plt.subplots(figsize=(10, 7))
                ax.barh([english_name(features[i]) for i in order], shap_values[order],
                        color=['crimson' if v > 0 else 'forestgreen' for v in shap_values[order]])
                ax.invert_yaxis(); ax.axvline(0, color='black', linewidth=.6)
                ax.set_xlabel('SHAP value (positive values increase the model score)')
                ax.set_title('Individual SHAP explanation: top 12 features')
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                if base is not None:
                    st.caption(f'XGBoost logit = baseline ({base:.4f}) + SHAP sum ({shap_values.sum():.4f})')
            else:
                st.warning('SHAP explanation is unavailable. The prediction above is still available.')
            if lr_bundle is not None:
                lp, contributions, z = core.predict_single_lr(lr_bundle, values)
                with st.expander('Simplified logistic regression comparison'):
                    st.metric('LR probability', f'{lp:.3f}')
                    st.dataframe(pd.DataFrame({'Feature': [english_name(f) for f in lr_bundle['features']],
                        'Standardized value': z, 'Coefficient': lr_bundle['lr_model'].coef_[0],
                        'Contribution': contributions}), use_container_width=True)
    with tabs[1]:
        st.subheader('Batch prediction from Excel')
        st.info('Use the template headers. Binary fields: 0 = No, 1 = Yes. Blank cells use training medians. '
                'For age at hypertension onset, use 99 if there is no hypertension history.')
        example = {english_name(f): core.FEATURE_META.get(f, core.MNAR_FEATURES.get(f, {})).get('default', 0) for f in features}
        st.download_button('Download English Excel template', excel_bytes(pd.DataFrame([example])), 'adpkd_template_en.xlsx')
        upload = st.file_uploader('Upload Excel', type=['xlsx'])
        if upload is not None:
            try:
                frame = pd.read_excel(upload)
                if frame.empty:
                    raise ValueError('The workbook has no data rows.')
                result = batch_predictions(bundle, lr_bundle, frame)
                st.dataframe(result, use_container_width=True)
                st.download_button('Download prediction results', excel_bytes(result), 'adpkd_predictions_en.xlsx')
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error('Unable to process this workbook. Check its format and feature values.')
    with tabs[2]:
        st.subheader('Feature importance')
        st.markdown('Global SHAP importance summarizes mean absolute contributions. XGBoost Gain describes '
                    'split improvement. Standardized LR coefficients describe the separate logistic model.')
        if weights is None:
            st.warning('Feature importance data are unavailable.')
        else:
            display = weights.rename(columns=WEIGHT_COLUMNS).copy()
            display['Feature'] = display['Feature'].map(FEATURE_NAMES)
            if 'LR coefficient direction' in display:
                display['LR coefficient direction'] = np.where(
                    display['Standardized LR coefficient beta'] >= 0, 'Positive', 'Negative')
            st.dataframe(display, use_container_width=True)
            top = display.head(15)
            fig, ax = plt.subplots(figsize=(11, 7))
            positions = np.arange(len(top)); width = .26
            ax.barh(positions - width, top['Global SHAP importance'], height=width,
                    color='steelblue', label='Global SHAP')
            gain = next((c for c in top.columns if 'Gain' in c or 'Impurity' in c), None)
            if gain:
                ax.barh(positions, top[gain], height=width, color='darkorange', label=gain)
            coefficients = np.abs(top['Standardized LR coefficient beta'].to_numpy())
            normalized = coefficients / coefficients.max() * top['Global SHAP importance'].max() if coefficients.max() else coefficients
            ax.barh(positions + width, normalized, height=width, color='forestgreen',
                    label='Absolute LR coefficient (rescaled)')
            ax.set_yticks(positions, labels=top['Feature'])
            ax.invert_yaxis(); ax.set_xlabel('Relative importance (different measures)')
            ax.set_title('Top 15 features: three importance measures')
            ax.legend()
            st.caption('LR bars are rescaled to the maximum SHAP value for display; the table contains original coefficients.')
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with tabs[3]:
        st.subheader('Prediction formulas')
        st.markdown('### XGBoost: individual SHAP explanation')
        st.markdown('XGBoost adds boosted tree scores and applies a logistic transformation. '
                    'It has no simple linear coefficient formula. SHAP explains an individual model score:')
        st.latex(r'f_{\mathrm{XGB}}(x)=\phi_0+\sum_{i=1}^{23}\phi_i(x)')
        st.latex(r'P_{\mathrm{XGB}}(x)=\frac{1}{1+\exp\!\left[-f_{\mathrm{XGB}}(x)\right]}')
        st.caption('Here f_XGB is the model score in log-odds units, phi_0 is the SHAP baseline, '
                   'and phi_i is the contribution of feature i for this individual.')
        st.markdown('### Logistic regression: simplified reference model')
        st.markdown('The separate simplified logistic regression model uses the same feature set. '
                    'Its probabilities need not equal XGBoost probabilities:')
        st.markdown('**1. Standardize the inputs**')
        st.latex(r'z_i=\frac{x_i-\mu_i}{\sigma_i},\qquad i=1,\ldots,23')
        st.caption('Blank values are filled with training medians before standardization. '
                   'The table below gives the exact stored centering and scaling parameters.')
        st.markdown('**2. Calculate the linear predictor**')
        st.latex(r'\eta=\beta_0+\sum_{i=1}^{23}\beta_i z_i')
        st.markdown('**3. Convert the score to a probability**')
        st.latex(r'P_{\mathrm{LR}}=\frac{1}{1+\exp(-\eta)}')
        st.caption('P >= 0.5: High risk; P < 0.5: Low risk.')
        if lr_bundle is not None:
            text = formula_text(lr_bundle)
            st.markdown('### Logistic regression parameters')
            st.latex(r'\beta_0=' + f"{lr_bundle['lr_model'].intercept_[0]:.10g}")
            parameters = pd.DataFrame({
                'Feature': [english_name(f) for f in lr_bundle['features']],
                'Coefficient (beta)': lr_bundle['lr_model'].coef_[0],
                'Center (mu)': lr_bundle['scaler'].mean_,
                'Scale (sigma)': lr_bundle['scaler'].scale_,
            })
            st.dataframe(parameters.style.format({
                'Coefficient (beta)': '{:.6f}', 'Center (mu)': '{:.6f}',
                'Scale (sigma)': '{:.6f}',
            }), hide_index=True, use_container_width=True)
            st.caption('Displayed parameters are rounded to six decimal places. '
                       'Predictions use the original stored parameters. Download the text reference for more digits.')
            st.download_button('Download English formula', text, 'ADPKD_LR_formula_en.txt')
        else:
            st.warning('The simplified logistic model is unavailable.')
    with tabs[4]:
        st.subheader('About and access')
        st.markdown('The original application is hosted at https://adpkdprognosis.streamlit.app/. '
                    'This English entry point must be deployed separately or selected as the existing app entry point.')
        st.markdown('The browser sends inputs to the hosting server, where Python runs the model and generates results. '
                    'The interface does not save uploaded patient tables to disk. Cloud hosting still processes inputs '
                    'outside your local device; closing a tab is not a guarantee of immediate deletion.')
        st.markdown('Use synthetic or appropriately de-identified inputs for public demonstrations. '
                    'An institutional deployment can keep inference on an institutional server.')
    with tabs[5]:
        st.subheader('Model details')
        st.markdown('''The existing project describes an XGBoost classifier with 100 trees, maximum depth 3,
learning rate 0.01 and 23 features. Reported training AUC is approximately 0.87 and test AUC approximately 0.83;
these are inherited project results, not a new validation of this English interface.

Feature reduction: more than 60 candidates → 32 using LASSO, Boruta and RFECV → 27 after missingness filtering
→ 23 after SHAP-based reduction.

The project defines rapid progression as ESRD before age 60 (dialysis, transplantation or eGFR below 15),
or annual eGFR decline of at least 3 ml/min/year. The project reports CKD-EPI 2021 for eGFR calculation;
this interface takes eGFR as an input and does not calculate it from creatinine.

Classification: probability ≥ 0.5 indicates high risk. Age at hypertension onset uses the original sentinel
value 99 for no hypertension. The English interface preserves the original model and preprocessing.''')
        rows = []
        for i, f in enumerate(features, 1):
            meta = core.FEATURE_META.get(f, core.MNAR_FEATURES.get(f, {}))
            rows.append({'No.': i, 'Feature': english_name(f),
                         'Type': 'Binary (0/1)' if meta['type'] == 'binary' else 'Numeric',
                         'Unit': 'years' if meta.get('unit') == '岁' else meta.get('unit', '')})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == '__main__':
    main()
