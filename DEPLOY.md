# 部署到 Streamlit Community Cloud — 手把手指南

> **目标**: 把本项目部署到 Streamlit Community Cloud,
> 得到永久访问链接 **https://adpkdprognosis.streamlit.app/**

⏱️ **预计时间**: 5 - 10 分钟

---

## 前提

- 一个 **GitHub 账号** (免费即可)
- 一个 **Streamlit Cloud 账号** (用 GitHub 账号登录即可创建, 免费)

---

## 第 1 步: 创建 GitHub 仓库

### 方式 A: 通过 GitHub 网页 (推荐, 简单)

1. 打开 <https://github.com/new>
2. **Repository name**: `adpkdprognosis` ⚠️ 必须用这个名字, 否则 Streamlit URL 中的子域不一致
3. **Description** (可选): `ADPKD Rapid Progression Prediction Tool`
4. 选 **Public** (Streamlit Community Cloud 免费版要求仓库公开)
5. **不要**勾选 "Add a README" / ".gitignore" / "license" (本地已有这些文件)
6. 点 **Create repository**

创建后, 你会看到 GitHub 给出的命令, 类似:
```
git remote add origin https://github.com/<你的用户名>/adpkdprognosis.git
git branch -M main
git push -u origin main
```

### 方式 B: 通过 gh CLI (如果你已安装并登录 gh)

```bash
gh auth login              # 如果还没登录
gh repo create adpkdprognosis --public \
    --description "ADPKD Rapid Progression Prediction Tool" \
    --source=. --remote=origin --push
```

---

## 第 2 步: 把本目录推送到 GitHub

在本目录 (`adpkdprognosis/`) 下执行:

```bash
cd /Users/moondudu/moon/jiedan/lunwen/data1/盲审修改/盲审_输出/adpkdprognosis

git init
git add .
git commit -m "Initial commit: ADPKD prognosis prediction tool"

# 把 <你的用户名> 替换为你的 GitHub 用户名
git remote add origin https://github.com/<你的用户名>/adpkdprognosis.git
git branch -M main
git push -u origin main
```

⚠️ **第一次 push 会弹出 GitHub 登录窗口** — 用你的 GitHub 账号授权即可
(macOS 会用 Keychain 保存, 之后不再询问)。

---

## 第 3 步: 在 Streamlit Cloud 部署

1. 打开 <https://share.streamlit.io>
2. 点 **"Sign in with GitHub"**, 用你的 GitHub 账号登录, 授权
3. 首次登录会弹"Welcome"页, 点 **"New app"** 或 **"Create app"**
4. 在 "Deploy an app" 页面填:
   - **Repository**: `<你的用户名>/adpkdprognosis`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **App URL** ⭐ : 这里填 `adpkdprognosis`
     → 最终 URL 就是 `https://adpkdprognosis.streamlit.app/`

   > 💡 如果 `adpkdprognosis` 这个子域已被别人占用 (全球范围), 你需要换一个,
   > 例如 `adpkd-prognosis`, `adpkdprognosis-tool` 等。
   > Streamlit Cloud 会实时检查可用性。

5. 点 **"Deploy!"**
6. 等待 2-5 分钟初次构建 (会安装 requirements.txt 中的所有依赖)
7. 构建成功后, 浏览器自动跳到你的应用页面 🎉

---

## 第 4 步: 验证部署

打开 <https://adpkdprognosis.streamlit.app/>, 检查:

- ✅ 标题正常显示 "🏥 ADPKD 快进展预测工具"
- ✅ 6 个 Tab 都能切换
- ✅ Tab ① 输入数据 → 点击"预测" → 能看到概率 + SHAP 图
- ✅ Tab ③ 能看到三套权重对比表
- ✅ Tab ④ 能看到完整公式
- ✅ 中文显示正常 (不是方框)

如果中文显示为方框, 检查:
- `packages.txt` 中是否包含 `fonts-noto-cjk`
- 在 Streamlit Cloud 应用页面点 "Manage app" → "Reboot app"

---

## 常见问题

### Q: Streamlit Cloud 报错 `ModuleNotFoundError: No module named 'xxx'`
A: 检查 `requirements.txt` 是否包含该包。修改后 `git push`, Streamlit Cloud 会自动重新构建。

### Q: 应用变慢 / 超时
A: Streamlit Cloud 免费版应用闲置 7 天会被休眠, 第一次唤醒约 30 秒。
   付费版可以避免休眠。

### Q: 模型文件太大 push 不上去
A: 本项目模型只有 130 KB, 远低于 GitHub 100 MB 限制。如果将来模型变大, 用 Git LFS。

### Q: 如何更新部署的版本?
A: 修改本地代码 → `git commit` + `git push` → Streamlit Cloud 自动检测到更新并重新构建。

### Q: 如何为公司/医院定制访问 (非公开)?
A: 升级到 Streamlit Cloud Teams (付费), 可以设置密码/SSO/IP 白名单。
   或者改用 Render / Railway / 阿里云等 PaaS 平台。

### Q: 微信内打不开?
A: Streamlit Cloud 在中国大陆访问偶尔不稳定。备选:
   - HuggingFace Spaces (国内访问较稳)
   - 国内云服务 (阿里云/腾讯云) 自行部署

---

## 部署后维护

### 查看访问统计
登录 <https://share.streamlit.io>, 点你的应用 → "Manage app" → 看 Analytics

### 查看应用日志 (排查问题)
"Manage app" → "Logs"

### 删除/重新部署
"Manage app" → "Delete app", 然后重新走第 3 步即可。

---

**Good luck! 🚀**
