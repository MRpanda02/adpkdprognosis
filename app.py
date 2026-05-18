#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ADPKD Prognosis — Rapid Progression Prediction Tool
====================================================
Online deployment of the XGBoost-23 model for predicting rapid progression
in autosomal dominant polycystic kidney disease (ADPKD).

URL : https://adpkdprognosis.streamlit.app/
Local: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, pickle, io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ═══════════════════════════════════════════════════════════════
# 路径 — 全部相对于 app.py
# ═══════════════════════════════════════════════════════════════
APP_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, 'models')
DATA_DIR   = os.path.join(APP_DIR, 'data')

XGB_FILE     = os.path.join(MODELS_DIR, 'xgb23_model.pkl')
LR_FILE      = os.path.join(MODELS_DIR, 'lr_simplified_model.pkl')
WEIGHTS_FILE = os.path.join(DATA_DIR, 'feature_weights.xlsx')
FORMULA_FILE = os.path.join(DATA_DIR, 'lr_formula.txt')


# ═══════════════════════════════════════════════════════════════
# 中文字体 — 兼容 macOS / Linux (Streamlit Cloud)
# ═══════════════════════════════════════════════════════════════
def _setup_chinese_font():
    candidates = [
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/Hiragino Sans GB.ttc',
        '/System/Library/Fonts/STHeiti Medium.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
                prop = font_manager.FontProperties(fname=fp)
                plt.rcParams['font.sans-serif'] = [prop.get_name(), 'Noto Sans CJK SC',
                                                    'WenQuanYi Micro Hei', 'PingFang SC',
                                                    'SimHei', 'DejaVu Sans']
                break
            except Exception:
                continue
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False


_setup_chinese_font()


# ═══════════════════════════════════════════════════════════════
# 特征元数据 — 覆盖 XGBoost-23 的全部 23 项
# ═══════════════════════════════════════════════════════════════
FEATURE_META = {
    'CysC':                    {'label': '胱抑素C (CysC)',          'type': 'numeric', 'unit': 'mg/L',   'min': 0.0,   'max': 20.0,    'default': 1.0},
    'NLR':                     {'label': 'NLR (中性粒/淋巴细胞比)',     'type': 'numeric', 'unit': '',       'min': 0.0,   'max': 50.0,    'default': 3.0},
    'eGFR_实验室':              {'label': 'eGFR (估算肾小球滤过率)',    'type': 'numeric', 'unit': 'ml/min', 'min': 0.0,   'max': 200.0,   'default': 90.0},
    '二氧化碳':                 {'label': '二氧化碳 (CO₂)',           'type': 'numeric', 'unit': 'mmol/L', 'min': 5.0,   'max': 50.0,    'default': 25.0},
    '囊肿感染史':                {'label': '囊肿感染史',                'type': 'binary',  'options': {'无': 0, '有': 1}},
    '多囊肾首次确诊年龄（岁）':   {'label': '多囊肾首次确诊年龄',         'type': 'numeric', 'unit': '岁',     'min': 0.0,   'max': 100.0,   'default': 35.0},
    '尿比重':                   {'label': '尿比重',                    'type': 'numeric', 'unit': '',       'min': 1.000, 'max': 1.040,   'default': 1.015},
    '尿素':                     {'label': '尿素',                      'type': 'numeric', 'unit': 'mmol/L', 'min': 0.0,   'max': 50.0,    'default': 5.0},
    '尿红细胞计数':              {'label': '尿红细胞计数',              'type': 'numeric', 'unit': '/μL',    'min': 0.0,   'max': 5000.0,  'default': 10.0},
    '尿酸':                     {'label': '尿酸',                      'type': 'numeric', 'unit': 'μmol/L', 'min': 0.0,   'max': 1000.0,  'default': 350.0},
    '总胆红素':                  {'label': '总胆红素',                  'type': 'numeric', 'unit': 'μmol/L', 'min': 0.0,   'max': 50.0,    'default': 12.0},
    '报告年龄':                  {'label': '报告年龄',                  'type': 'numeric', 'unit': '岁',     'min': 0.0,   'max': 100.0,   'default': 40.0},
    '甘油三酯':                  {'label': '甘油三酯',                  'type': 'numeric', 'unit': 'mmol/L', 'min': 0.0,   'max': 20.0,    'default': 1.5},
    '白蛋白':                    {'label': '白蛋白',                    'type': 'numeric', 'unit': 'g/L',    'min': 10.0,  'max': 60.0,    'default': 40.0},
    '白蛋白球蛋白比':            {'label': '白蛋白/球蛋白比',            'type': 'numeric', 'unit': '',       'min': 0.0,   'max': 5.0,     'default': 1.5},
    '肉眼血尿史':                {'label': '肉眼血尿史',                'type': 'binary',  'options': {'无': 0, '有': 1}},
    '肌酐':                      {'label': '肌酐',                      'type': 'numeric', 'unit': 'μmol/L', 'min': 0.0,   'max': 2000.0,  'default': 80.0},
    '胆固醇':                    {'label': '胆固醇',                    'type': 'numeric', 'unit': 'mmol/L', 'min': 0.0,   'max': 15.0,    'default': 4.5},
    '蛋白尿':                    {'label': '蛋白尿',                    'type': 'binary',  'options': {'无': 0, '有': 1}},
    '血磷':                      {'label': '血磷',                      'type': 'numeric', 'unit': 'mmol/L', 'min': 0.0,   'max': 5.0,     'default': 1.2},
    '血红蛋白':                  {'label': '血红蛋白',                  'type': 'numeric', 'unit': 'g/L',    'min': 30.0,  'max': 200.0,   'default': 130.0},
    '血钾':                      {'label': '血钾',                      'type': 'numeric', 'unit': 'mmol/L', 'min': 2.0,   'max': 8.0,     'default': 4.2},
}
MNAR_FEATURES = {
    '首次发现高血压年龄（岁）': {
        'label': '首次发现高血压年龄', 'type': 'conditional_age',
        'condition_label': '是否有高血压', 'unit': '岁',
        'min': 0.0, 'max': 100.0, 'default': 50.0,
        'no_condition_value': 99,
    },
}


# ═══════════════════════════════════════════════════════════════
# 加载 (cache)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_xgb():
    with open(XGB_FILE, 'rb') as f:
        return pickle.load(f)


@st.cache_resource
def load_lr():
    if not os.path.exists(LR_FILE):
        return None
    with open(LR_FILE, 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_weights():
    if not os.path.exists(WEIGHTS_FILE):
        return None
    # 兼容老/新两种 sheet 名
    xl = pd.ExcelFile(WEIGHTS_FILE)
    for name in ('三套权重(SHAP+Gain+LR)', '三套权重(SHAP+Impurity+LR)'):
        if name in xl.sheet_names:
            return pd.read_excel(WEIGHTS_FILE, sheet_name=name)
    return pd.read_excel(WEIGHTS_FILE, sheet_name=0)


@st.cache_data
def load_formula_text():
    if not os.path.exists(FORMULA_FILE):
        return None
    with open(FORMULA_FILE, encoding='utf-8') as f:
        return f.read()


# ═══════════════════════════════════════════════════════════════
# 预测
# ═══════════════════════════════════════════════════════════════
def predict_single_xgb(bundle, values):
    model   = bundle.get('xgb_model') or bundle.get('gbm_model')
    scaler  = bundle['scaler']
    medians = bundle['medians']
    feats   = bundle['features']
    X = pd.DataFrame([values], columns=feats)
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(medians)
    X_s = scaler.transform(X)
    prob = model.predict_proba(X_s)[0, 1]

    shap_vals, base = None, None
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_s)
        # 兼容 SHAP 不同版本
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
        shap_vals = np.asarray(sv[0]).flatten()
        base_arr = np.asarray(explainer.expected_value).flatten()
        if base_arr.size > 1:
            base = float(base_arr[1])
        elif base_arr.size == 1:
            base = float(base_arr[0])
    except Exception:
        shap_vals, base = None, None
    return prob, shap_vals, base, X_s[0]


def predict_single_lr(lr_bundle, values):
    lr      = lr_bundle['lr_model']
    scaler  = lr_bundle['scaler']
    feats   = lr_bundle['features']
    medians = lr_bundle['medians']
    X = pd.DataFrame([values], columns=feats).apply(pd.to_numeric, errors='coerce').fillna(medians)
    X_s = scaler.transform(X)
    prob = lr.predict_proba(X_s)[0, 1]
    contrib = lr.coef_[0] * X_s[0]
    return prob, contrib, X_s[0]


# ═══════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title="ADPKD Prognosis — Rapid Progression Prediction",
        page_icon="🏥", layout="wide",
        menu_items={
            'About': ('ADPKD Rapid Progression Prediction Tool.\n\n'
                      'Model: XGBoost with 23 selected features. Validation AUC ≈ 0.83.'),
        })

    st.title("🏥 ADPKD 快进展预测工具")
    st.markdown(
        "**Autosomal Dominant Polycystic Kidney Disease — Rapid Progression Prediction**  \n"
        "基于 XGBoost-23 特征精简模型"
    )
    st.markdown("---")

    try:
        bundle = load_xgb()
    except FileNotFoundError:
        st.error(f"模型文件不存在: {XGB_FILE}\n请检查 models/xgb23_model.pkl 是否已上传。")
        st.stop()
    features = bundle['features']
    lr_bundle    = load_lr()
    weights_df   = load_weights()
    formula_text = load_formula_text()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "① 手动输入预测", "② 批量Excel上传",
        "③ 特征权重", "④ 预测公式",
        "⑤ 关于本工具", "⑥ 模型说明",
    ])

    # ── Tab 1: 手动输入 ──
    with tab1:
        st.subheader("手动输入患者指标")
        st.caption("依次输入患者的 23 项基线指标, 点击「预测」获得 XGBoost 概率 + 风险等级 + SHAP 解释。")
        values = {}
        cols = st.columns(3); col_idx = 0
        for feat in features:
            if feat in FEATURE_META:
                meta = FEATURE_META[feat]
                with cols[col_idx]:
                    if meta['type'] == 'binary':
                        sel = st.selectbox(meta['label'], list(meta['options'].keys()), key=f'm1_{feat}')
                        values[feat] = meta['options'][sel]
                    else:
                        lbl = f"{meta['label']} ({meta.get('unit', '')})" if meta.get('unit') else meta['label']
                        values[feat] = st.number_input(
                            lbl, min_value=float(meta['min']), max_value=float(meta['max']),
                            value=float(meta['default']), key=f'm1_{feat}')
                col_idx = (col_idx + 1) % 3
            elif feat in MNAR_FEATURES:
                meta = MNAR_FEATURES[feat]
                with cols[col_idx]:
                    has = st.selectbox(meta['condition_label'], ['无', '有'], key=f'm1_c_{feat}')
                    if has == '无':
                        values[feat] = meta['no_condition_value']
                        st.caption(f'(自动填: {meta["no_condition_value"]})')
                    else:
                        values[feat] = st.number_input(
                            f"{meta['label']} ({meta.get('unit', '')})",
                            min_value=float(meta['min']), max_value=float(meta['max']),
                            value=float(meta['default']), key=f'm1_{feat}')
                col_idx = (col_idx + 1) % 3

        if st.button('🔍 预测', type='primary'):
            prob, shap_vals, base, _ = predict_single_xgb(bundle, values)
            risk = '🔴 高风险 (快进展)' if prob >= 0.5 else '🟢 低风险 (慢进展)'
            colA, colB = st.columns(2)
            colA.metric('XGBoost 预测概率', f'{prob:.3f}', delta='阈值 0.5')
            colB.markdown(f"### 风险等级\n# {risk}")

            if shap_vals is not None:
                fig, ax = plt.subplots(figsize=(10, 7))
                order = np.argsort(np.abs(shap_vals))[::-1][:12]
                disp = [features[i] for i in order]
                vals = shap_vals[order]
                colors = ['crimson' if v > 0 else 'forestgreen' for v in vals]
                ax.barh(range(len(vals)), vals, color=colors, edgecolor='black')
                ax.set_yticks(range(len(vals))); ax.set_yticklabels(disp)
                ax.invert_yaxis(); ax.axvline(0, color='black', lw=0.6)
                ax.set_xlabel('该患者 SHAP 值 (>0 推向高风险)')
                ax.set_title('该患者预测的 SHAP 解释 (Top-12)')
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                if base is not None:
                    st.caption(f'SHAP 加法公式: XGBoost_logit(该患者) ≈ φ₀({base:.4f}) '
                               f'+ Σ φᵢ (贡献和={float(np.sum(shap_vals)):.4f})')

            if lr_bundle is not None:
                lr_prob, contrib, z = predict_single_lr(lr_bundle, values)
                with st.expander('🔍 LR 简化版同步预测 (闭式公式版本, 供对比)'):
                    st.markdown(f"**LR 预测概率 = {lr_prob:.3f}**")
                    detail = pd.DataFrame({
                        '特征': features,
                        '该患者值 (z标准化)': np.round(z, 4),
                        'β': np.round(lr_bundle['lr_model'].coef_[0], 4),
                        '贡献 β·z': np.round(contrib, 4),
                    }).sort_values('贡献 β·z', key=lambda s: s.abs(), ascending=False)
                    st.dataframe(detail, use_container_width=True)
                    logit_sum = lr_bundle['lr_model'].intercept_[0] + contrib.sum()
                    st.caption(f"logit = β₀({lr_bundle['lr_model'].intercept_[0]:.4f}) "
                               f"+ Σβᵢzᵢ({contrib.sum():.4f}) = {logit_sum:.4f}  →  "
                               f"P = 1/(1+e^-logit) = {lr_prob:.4f}")

    # ── Tab 2: Excel 上传 ──
    with tab2:
        st.subheader("Excel 批量上传预测")
        st.info('Excel 需包含与模型同名的列。下方可下载模板。')
        templ = pd.DataFrame(columns=features)
        ex = {}
        for f in features:
            if f in FEATURE_META:    ex[f] = FEATURE_META[f].get('default', 0)
            elif f in MNAR_FEATURES: ex[f] = MNAR_FEATURES[f]['default']
            else:                    ex[f] = 0
        templ = pd.concat([templ, pd.DataFrame([ex])], ignore_index=True)
        buf = io.BytesIO()
        templ.to_excel(buf, index=False)
        st.download_button('📥 下载 Excel 模板', buf.getvalue(),
                           file_name='adpkd_template.xlsx')

        upload = st.file_uploader('上传 Excel', type=['xlsx'])
        if upload:
            df = pd.read_excel(upload)
            missing = [f for f in features if f not in df.columns]
            if missing:
                st.error(f'缺失特征列: {missing}')
            else:
                X = df[features].apply(pd.to_numeric, errors='coerce').fillna(bundle['medians'])
                model = bundle.get('xgb_model') or bundle.get('gbm_model')
                X_s = bundle['scaler'].transform(X)
                probs = model.predict_proba(X_s)[:, 1]
                df['XGBoost_预测概率'] = np.round(probs, 4)
                df['XGBoost_风险等级'] = ['高风险' if p >= 0.5 else '低风险' for p in probs]
                if lr_bundle is not None:
                    lr_probs = lr_bundle['lr_model'].predict_proba(X_s)[:, 1]
                    df['LR_预测概率'] = np.round(lr_probs, 4)
                st.dataframe(df, use_container_width=True)
                buf2 = io.BytesIO(); df.to_excel(buf2, index=False)
                st.download_button('📥 下载预测结果', buf2.getvalue(),
                                   file_name='adpkd_predictions.xlsx')

    # ── Tab 3: 特征权重 ──
    with tab3:
        st.subheader('③ 特征权重')
        st.markdown("""
        本工具提供 **三套** 特征权重供使用者参考:

        1. **SHAP 全局重要性** — 基于 Shapley 值, 反映特征在所有预测中的平均贡献绝对值
        2. **XGBoost Gain 重要性** — XGBoost 内部决策树每次分裂时的信息增益累计
        3. **LR 简化版标准化系数 β** — 一个透明的 Logistic 等价模型的可读权重
        """)
        if weights_df is not None:
            st.dataframe(weights_df, use_container_width=True)
            top = weights_df.head(15)
            # 字段名兼容 (XGBoost_Gain 或 GBM_Impurity)
            gain_col = next((c for c in top.columns if 'Gain' in c or 'Impurity' in c), None)
            fig, ax = plt.subplots(figsize=(12, 7))
            x = np.arange(len(top))
            w = 0.28
            ax.barh(x - w, top['SHAP全局重要性'].values, height=w, label='SHAP', color='steelblue')
            if gain_col:
                ax.barh(x, top[gain_col].values, height=w,
                        label=gain_col.replace('重要性', ''), color='darkorange')
            lr_abs = np.abs(top['LR标准化系数 β'].values)
            lr_n = (lr_abs / lr_abs.max() * top['SHAP全局重要性'].max()) if lr_abs.max() > 0 else lr_abs
            ax.barh(x + w, lr_n, height=w, label='|LR 系数| (归一化)', color='forestgreen')
            ax.set_yticks(x); ax.set_yticklabels(top['特征'].values)
            ax.invert_yaxis(); ax.legend(loc='lower right')
            ax.set_xlabel('权重值 (相对量纲)')
            ax.set_title('Top-15 三套特征权重对比')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning('权重表未找到 (data/feature_weights.xlsx)')

    # ── Tab 4: 预测公式 ──
    with tab4:
        st.subheader('④ 预测公式')
        st.markdown("""
        本研究最终模型 **XGBoost** 由 100 棵决策树投票组成, 是非线性集成模型,
        没有简单的闭式公式。本工具在两个层面提供"公式"参考:
        """)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("""
            ### 方案 A: SHAP 局部加法分解 (针对单个患者)
            对每个具体患者 x, SHAP 给出:

            $$\\text{logit}_\\text{XGB}(x) = \\phi_0 + \\sum_{i=1}^{23} \\phi_i(x)$$

            - $\\phi_0$ : 训练集基线 (平均预测的 logit)
            - $\\phi_i(x)$ : 第 i 个特征对该患者预测的贡献

            **使用方法**: 在 Tab ① 输入患者数据后, 该患者的 $\\phi_i$ 会以条形图显示。
            """)
        with col2:
            st.markdown("""
            ### 方案 B: Logistic 简化等价模型 (全局闭式)

            $$\\text{logit} = \\beta_0 + \\sum_{i=1}^{23} \\beta_i \\cdot \\frac{x_i - \\mu_i}{\\sigma_i}$$

            $$P(\\text{快进展}) = \\frac{1}{1 + e^{-\\text{logit}}}$$

            - 训练同样的 23 特征, 牺牲一些 AUC 换取闭式可读性
            - 完整的 βᵢ / μᵢ / σᵢ 表见下方文本
            """)

        st.markdown("---")
        st.subheader("完整公式文本 (可下载)")
        if formula_text:
            st.text(formula_text)
            st.download_button('📥 下载公式 TXT', formula_text,
                               file_name='ADPKD_LR_formula.txt')
        else:
            st.warning('公式文件未找到 (data/lr_formula.txt)')

    # ── Tab 5: 关于本工具 ──
    with tab5:
        st.subheader('⑤ 关于本工具')
        st.markdown("""
        ### 在线访问

        本工具部署在 **Streamlit Community Cloud**, 永久访问链接:

        🔗 **https://adpkdprognosis.streamlit.app/**

        ### 本地运行

        ```bash
        git clone https://github.com/MRpanda02/adpkdprognosis.git
        cd adpkdprognosis
        pip install -r requirements.txt
        streamlit run app.py
        ```

        ### 移动端 / 微信访问

        本应用基于 H5, 手机浏览器及微信内置浏览器均可直接打开上述链接使用。

        ### 院内 / 内网部署

        如需在医院内网或科室服务器部署 (避免数据出院):

        ```bash
        streamlit run app.py --server.port 8501 --server.address 0.0.0.0
        # 院内 PC 访问 http://<服务器IP>:8501
        ```

        ### 数据隐私

        - 本工具仅在浏览器与服务器之间传输您输入的数值
        - **不存储任何患者隐私数据**, 不上传到第三方
        - 模型推理在 Streamlit 容器内完成, 关闭页面即清除

        ### 引用

        如本工具对您的研究有帮助, 请联系作者获取引用信息。
        """)

    # ── Tab 6: 模型说明 ──
    with tab6:
        st.subheader('⑥ 模型说明')
        st.markdown("""
        ### XGBoost-23 特征精简模型

        **背景**: 常染色体显性多囊肾病 (ADPKD) 快进展预测

        **特征精简流程**:
        - 60+ 候选 → LASSO + Boruta + RFECV 三算法交集 → **32 核心特征**
        - 删除高缺失率(>30%) → **27 特征**
        - XGBoost SHAP 删除贡献≈0 的 4 项 (糖尿病/肾脏相关手术史/高血压/高血脂症) → **23 特征**

        **模型**:
        - XGBoost (`XGBClassifier`, `n_estimators=100, max_depth=3, lr=0.01`)
        - 训练 AUC ≈ 0.87, 测试 AUC ≈ 0.83

        **快进展定义**: 60 岁前进入 ESRD (透析/移植/eGFR<15) 或 eGFR 年下降 ≥ 3 ml/min/年

        **eGFR 计算**: CKD-EPI 2021 race-free 公式 (Inker LA et al., NEJM 2021)

        **风险阈值**: P ≥ 0.5 高风险, P < 0.5 低风险

        ---

        **23 个特征清单:**
        """)
        feat_table = []
        for i, f in enumerate(features):
            meta = FEATURE_META.get(f, MNAR_FEATURES.get(f, {}))
            feat_table.append({
                '序号': i + 1, '特征名': f,
                '说明': meta.get('label', f),
                '类型': '二分类' if meta.get('type') == 'binary' else '连续',
                '单位': meta.get('unit', ''),
            })
        st.dataframe(pd.DataFrame(feat_table), use_container_width=True)


if __name__ == '__main__':
    main()
