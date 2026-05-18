# ADPKD Prognosis — 快进展预测在线工具

> **常染色体显性多囊肾病 (ADPKD) 快进展预测**
> 基于 23 项实验室检查 + 病史指标的机器学习预测工具

🔗 **在线访问**: <https://adpkdprognosis.streamlit.app/>

---

## 模型

- **算法**: XGBoost (`xgboost.XGBClassifier`, n_estimators=100, max_depth=3, lr=0.01)
- **特征**: 23 项 (从 60+ 候选, 经 LASSO + Boruta + RFECV + SHAP 多重精简)
- **特征精简流程**: 60+ → 32 (三算法交集) → 27 (删除高缺失率) → **23** (XGBoost SHAP 删除贡献≈0)
- **样本**: 886 患者 (训练 620 / 测试 266)
- **性能**: 训练 AUC ≈ 0.87, 测试 AUC ≈ 0.83
- **快进展定义**: 60 岁前进入 ESRD (透析/移植/eGFR<15) 或 eGFR 年下降 ≥ 3 ml/min/年
- **eGFR**: 用 CKD-EPI 2021 race-free 公式 (Inker LA et al., NEJM 2021) 计算

## 功能 (6 个 Tab)

1. **手动输入预测** — 输入 23 项指标 → 输出预测概率 + 风险等级 + 该患者 SHAP 解释
2. **批量 Excel 上传** — 上传 Excel → 批量预测 → 下载结果
3. **特征权重** — 提供 SHAP / XGBoost Gain / LR 标准化系数 三套权重对比
4. **预测公式** — SHAP 局部加法分解 + Logistic 简化等价模型闭式公式
5. **关于本工具** — 在线访问/本地运行/院内部署/数据隐私
6. **模型说明** — 23 项特征清单 + 方法学

## 文件结构

```
adpkdprognosis/
├── app.py                          # Streamlit 主程序
├── requirements.txt                # Python 依赖
├── packages.txt                    # Linux apt 包 (中文字体)
├── README.md
├── .gitignore
├── .streamlit/config.toml          # Streamlit 主题/服务器配置
├── models/
│   ├── xgb23_model.pkl             # XGBoost 主模型 (含 scaler, medians, features)
│   └── lr_simplified_model.pkl     # Logistic 简化版 (用于显示闭式公式)
└── data/
    ├── feature_weights.xlsx        # 三套特征权重总表
    └── lr_formula.txt              # LR 简化版可读公式
```

## 本地运行

```bash
git clone https://github.com/MRpanda02/adpkdprognosis.git
cd adpkdprognosis
pip install -r requirements.txt
streamlit run app.py
# 浏览器打开 http://localhost:8501
```

## 部署到 Streamlit Community Cloud

详见 [DEPLOY.md](./DEPLOY.md) — 一份手把手指南。

## 院内 / 内网部署

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
# 院内 PC 访问 http://<服务器IP>:8501
```

## 数据隐私

- 本工具仅在浏览器与服务器之间传输您输入的数值
- 不存储任何患者隐私数据, 不上传到第三方
- 模型推理在 Streamlit 容器内完成, 关闭页面即清除

## License

学术研究用途, 引用请联系作者。
