# Kronos Workspace - 設置指南

## 環境資訊
- **Python:** 3.10.11 (venv)
- **PyTorch:** 2.11.0 (CPU)
- **Device:** CPU (如有 NVIDIA GPU，安裝 CUDA 版 PyTorch 可大幅加速)
- **虛擬環境:** `.venv/`

## 啟動環境
```powershell
# 在 Kronos 目錄下
.venv\Scripts\activate
```

## 快速測試
```powershell
.venv\Scripts\python.exe run_test.py
```

## 安全檢查清單
- [x] 使用 venv 隔離環境
- [x] 模型通過 HuggingFace PyTorchModelHubMixin 載入（安全）
- [x] 無 torch.load 調用（已驗證）
- [x] pickle.load 僅在 finetune/ 目錄中（推理不涉及）
- [ ] 如需 fine-tune，自己生成 .pkl 文件
- [ ] 考慮安裝 CUDA 版 PyTorch 加速推理

## 目錄結構
```
Kronos/
├── .venv/              # Python 虛擬環境
├── model/              # 核心模型代碼
│   ├── kronos.py       # KronosTokenizer, Kronos, KronosPredictor
│   └── module.py       # Transformer blocks, BSQuantizer
├── examples/           # 範例腳本 + 測試數據
│   ├── data/           # 中國A股 5分鐘 K 線數據
│   └── prediction_result.csv  # 測試預測結果
├── finetune/           # 微調管線（Qlib 整合）
├── finetune_csv/       # CSV 格式微調管線
├── webui/              # Web 介面
├── tests/              # 測試
├── run_test.py         # 快速驗證腳本
└── WORKSPACE_SETUP.md  # 本文件
```

## 整合路線圖
1. [x] Clone + 環境設置
2. [x] 安裝依賴 (requirements.txt)
3. [x] 下載模型 (NeoQuasar/Kronos-small)
4. [x] 運行 example 驗證 ✅ 120 條預測成功
5. [ ] 選擇模型大小 (mini/small/base)
6. [ ] 整合到投資系統 Signal Engine
7. [ ] 用自己的標的做 fine-tune
