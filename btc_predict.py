"""
BTC/USDT K-Line Prediction using Kronos Foundation Model
=========================================================
Downloads real-time BTC data from Binance API, uses Kronos model to predict
future candlestick (K-line) data, and generates an interactive HTML visualization.

Usage:
    python btc_predict.py [--interval 1h] [--lookback 400] [--pred_len 24] [--sample_count 3]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import Kronos, KronosTokenizer, KronosPredictor


def download_btc_data(interval="1h", limit=500):
    """
    Download BTC/USDT kline data from Binance public API.
    
    Args:
        interval: Kline interval (1m, 5m, 15m, 30m, 1h, 4h, 1d)
        limit: Number of klines to download (max 1000)
    
    Returns:
        pd.DataFrame with columns: timestamps, open, high, low, close, volume, amount
    """
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": interval,
        "limit": limit
    }
    
    print(f"📡 Downloading BTC/USDT {interval} data from Binance...")
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Binance API failed: {e}")
        print("🔄 Trying backup API (Binance US)...")
        try:
            url = "https://api.binance.us/api/v3/klines"
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except:
            print("❌ Backup API also failed. Trying OKX...")
            url = "https://www.okx.com/api/v5/market/candles"
            okx_interval_map = {
                "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
                "1h": "1H", "4h": "4H", "1d": "1D"
            }
            params = {
                "instId": "BTC-USDT",
                "bar": okx_interval_map.get(interval, "1H"),
                "limit": str(limit)
            }
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            okx_data = response.json()["data"]
            # OKX returns data in reverse order
            okx_data.reverse()
            data = []
            for d in okx_data:
                data.append([
                    int(d[0]),  # timestamp
                    d[1],  # open
                    d[2],  # high
                    d[3],  # low
                    d[4],  # close
                    d[5],  # volume
                    0, 0, 0,
                    d[6],  # quote volume (amount)
                    0, 0
                ])
    
    # Parse Binance kline data
    records = []
    for kline in data:
        records.append({
            "timestamps": pd.Timestamp(kline[0], unit="ms", tz="UTC"),
            "open": float(kline[1]),
            "high": float(kline[2]),
            "low": float(kline[3]),
            "close": float(kline[4]),
            "volume": float(kline[5]),
            "amount": float(kline[7]) if len(kline) > 7 else float(kline[5]) * float(kline[4])
        })
    
    df = pd.DataFrame(records)
    # Remove timezone info for Kronos compatibility
    df["timestamps"] = df["timestamps"].dt.tz_localize(None)
    
    print(f"✅ Downloaded {len(df)} candles")
    print(f"   Time range: {df['timestamps'].iloc[0]} → {df['timestamps'].iloc[-1]}")
    print(f"   Latest price: ${df['close'].iloc[-1]:,.2f}")
    
    return df


def generate_future_timestamps(last_timestamp, interval, pred_len):
    """Generate future timestamps based on the interval."""
    interval_map = {
        "1m": timedelta(minutes=1),
        "5m": timedelta(minutes=5),
        "15m": timedelta(minutes=15),
        "30m": timedelta(minutes=30),
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }
    delta = interval_map.get(interval, timedelta(hours=1))
    
    future_times = []
    for i in range(1, pred_len + 1):
        future_times.append(last_timestamp + delta * i)
    
    return pd.Series(future_times)


def run_prediction(df, lookback, pred_len, interval, sample_count=3, temperature=0.8):
    """
    Run Kronos prediction on the BTC data.
    """
    print("\n🧠 Loading Kronos model...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    
    predictor = KronosPredictor(model, tokenizer, max_context=512)
    print(f"   Device: {predictor.device}")
    
    # Prepare data
    actual_lookback = min(lookback, len(df) - 1)
    start_idx = len(df) - actual_lookback
    
    x_df = df.loc[start_idx:len(df)-1, ['open', 'high', 'low', 'close', 'volume', 'amount']].reset_index(drop=True)
    x_timestamp = df.loc[start_idx:len(df)-1, 'timestamps'].reset_index(drop=True)
    
    # Generate future timestamps
    last_ts = df['timestamps'].iloc[-1]
    y_timestamp = generate_future_timestamps(last_ts, interval, pred_len)
    
    print(f"\n📊 Running prediction...")
    print(f"   Input: {actual_lookback} candles")
    print(f"   Predicting: {pred_len} future candles")
    print(f"   Temperature: {temperature}")
    print(f"   Sample count: {sample_count}")
    
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=temperature,
        top_p=0.9,
        sample_count=sample_count,
        verbose=True
    )
    
    print(f"\n✅ Prediction complete!")
    print(f"   Predicted time range: {y_timestamp.iloc[0]} → {y_timestamp.iloc[-1]}")
    print(f"   Predicted close range: ${pred_df['close'].min():,.2f} - ${pred_df['close'].max():,.2f}")
    
    return pred_df, x_df, x_timestamp, y_timestamp


def save_results(df, pred_df, x_timestamp, y_timestamp, interval, output_dir):
    """Save prediction results as JSON for the HTML visualization."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare historical data
    hist_data = []
    for i in range(len(x_timestamp)):
        ts = x_timestamp.iloc[i]
        row = df.iloc[i] if i < len(df) else None
        if row is not None:
            hist_data.append({
                "time": int(ts.timestamp()),
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
                "volume": round(float(row.get("volume", 0)), 2)
            })
    
    # Prepare prediction data
    pred_data = []
    for i in range(len(y_timestamp)):
        ts = y_timestamp.iloc[i]
        row = pred_df.iloc[i]
        pred_data.append({
            "time": int(ts.timestamp()),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": round(float(row.get("volume", 0)), 2)
        })
    
    # Metadata
    now = datetime.now(timezone.utc)
    meta = {
        "symbol": "BTC/USDT",
        "interval": interval,
        "prediction_time": now.isoformat(),
        "prediction_time_local": now.astimezone().isoformat(),
        "model": "Kronos-small (AAAI 2026)",
        "lookback_candles": len(hist_data),
        "prediction_candles": len(pred_data),
        "last_actual_price": hist_data[-1]["close"],
        "predicted_final_price": pred_data[-1]["close"],
        "predicted_price_change_pct": round(
            (pred_data[-1]["close"] - hist_data[-1]["close"]) / hist_data[-1]["close"] * 100, 2
        ),
    }
    
    result = {
        "meta": meta,
        "historical": hist_data,
        "predictions": pred_data
    }
    
    json_path = os.path.join(output_dir, "btc_prediction.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    print(f"\n💾 Results saved to {json_path}")
    return result


def generate_html(result, output_dir):
    """Generate a beautiful interactive HTML page with TradingView Lightweight Charts."""
    meta = result["meta"]
    hist = json.dumps(result["historical"])
    pred = json.dumps(result["predictions"])
    
    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BTC/USDT K線預測 - Kronos AI</title>
    <meta name="description" content="使用 Kronos AI 基礎模型預測 BTC/USDT 未來K線走勢">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        :root {{
            --bg-primary: #0a0e17;
            --bg-secondary: #111827;
            --bg-card: #1a1f2e;
            --bg-card-hover: #222840;
            --border: #2a3142;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-green: #22c55e;
            --accent-green-glow: rgba(34, 197, 94, 0.2);
            --accent-red: #ef4444;
            --accent-red-glow: rgba(239, 68, 68, 0.2);
            --accent-blue: #3b82f6;
            --accent-blue-glow: rgba(59, 130, 246, 0.15);
            --accent-purple: #a855f7;
            --accent-gold: #f59e0b;
            --gradient-main: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --gradient-green: linear-gradient(135deg, #22c55e, #10b981);
            --gradient-red: linear-gradient(135deg, #ef4444, #dc2626);
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }}

        /* Animated background */
        body::before {{
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: 
                radial-gradient(circle at 20% 20%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 80% 80%, rgba(168, 85, 247, 0.06) 0%, transparent 50%),
                radial-gradient(circle at 50% 50%, rgba(59, 130, 246, 0.04) 0%, transparent 50%);
            pointer-events: none;
            z-index: 0;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            position: relative;
            z-index: 1;
        }}

        /* Header */
        .header {{
            text-align: center;
            padding: 30px 0 20px;
            position: relative;
        }}

        .header-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
            border: 1px solid rgba(99, 102, 241, 0.3);
            padding: 6px 16px;
            border-radius: 50px;
            font-size: 12px;
            font-weight: 500;
            color: #a78bfa;
            margin-bottom: 16px;
            letter-spacing: 0.5px;
        }}

        .header-badge .pulse {{
            width: 8px;
            height: 8px;
            background: #22c55e;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }}

        @keyframes pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.5; transform: scale(1.3); }}
        }}

        h1 {{
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #f1f5f9 0%, #94a3b8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
            letter-spacing: -0.02em;
        }}

        h1 .btc-icon {{
            font-size: 2.2rem;
            -webkit-text-fill-color: #f59e0b;
        }}

        .subtitle {{
            color: var(--text-secondary);
            font-size: 15px;
            font-weight: 400;
        }}

        /* Stats Grid */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin: 24px 0;
        }}

        .stat-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 20px;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }}

        .stat-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: var(--gradient-main);
            opacity: 0;
            transition: opacity 0.3s ease;
        }}

        .stat-card:hover {{
            background: var(--bg-card-hover);
            border-color: rgba(99, 102, 241, 0.3);
            transform: translateY(-2px);
        }}

        .stat-card:hover::before {{
            opacity: 1;
        }}

        .stat-label {{
            font-size: 12px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
            margin-bottom: 8px;
        }}

        .stat-value {{
            font-size: 1.5rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
        }}

        .stat-value.positive {{ color: var(--accent-green); }}
        .stat-value.negative {{ color: var(--accent-red); }}

        .stat-sub {{
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 4px;
        }}

        /* Chart Container */
        .chart-section {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 20px;
            overflow: hidden;
            margin: 24px 0;
            box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
        }}

        .chart-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 16px 24px;
            border-bottom: 1px solid var(--border);
        }}

        .chart-title {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        .chart-title h2 {{
            font-size: 18px;
            font-weight: 600;
        }}

        .chart-legend {{
            display: flex;
            gap: 20px;
            align-items: center;
        }}

        .legend-item {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
            color: var(--text-secondary);
        }}

        .legend-dot {{
            width: 10px;
            height: 10px;
            border-radius: 3px;
        }}

        .legend-dot.actual {{ background: var(--accent-blue); }}
        .legend-dot.predicted {{ background: var(--accent-purple); border: 2px dashed var(--accent-purple); background: transparent; }}

        #chart-container {{
            width: 100%;
            height: 500px;
        }}

        /* Prediction Detail Cards */
        .prediction-section {{
            margin: 24px 0;
        }}

        .section-title {{
            font-size: 20px;
            font-weight: 700;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .prediction-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
            gap: 8px;
            max-height: 400px;
            overflow-y: auto;
            padding: 4px;
        }}

        .prediction-grid::-webkit-scrollbar {{
            width: 6px;
        }}

        .prediction-grid::-webkit-scrollbar-track {{
            background: transparent;
        }}

        .prediction-grid::-webkit-scrollbar-thumb {{
            background: var(--border);
            border-radius: 3px;
        }}

        .pred-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px;
            transition: all 0.2s ease;
        }}

        .pred-card:hover {{
            border-color: rgba(168, 85, 247, 0.4);
            background: var(--bg-card-hover);
        }}

        .pred-time {{
            font-size: 11px;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
            margin-bottom: 6px;
        }}

        .pred-price {{
            font-size: 14px;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }}

        .pred-change {{
            font-size: 11px;
            font-weight: 500;
            margin-top: 2px;
        }}

        .pred-change.up {{ color: var(--accent-green); }}
        .pred-change.down {{ color: var(--accent-red); }}

        /* Verification Section */
        .verify-section {{
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(168, 85, 247, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 20px;
            padding: 28px;
            margin: 24px 0;
        }}

        .verify-section h3 {{
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .verify-section p {{
            color: var(--text-secondary);
            font-size: 14px;
            line-height: 1.6;
            margin-bottom: 16px;
        }}

        #verify-btn {{
            background: var(--gradient-main);
            color: white;
            border: none;
            padding: 12px 28px;
            border-radius: 12px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            font-family: 'Inter', sans-serif;
        }}

        #verify-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4);
        }}

        #verify-result {{
            margin-top: 20px;
            display: none;
        }}

        .verify-stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin-top: 16px;
        }}

        .verify-stat {{
            background: rgba(0, 0, 0, 0.2);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
        }}

        .verify-stat-label {{
            font-size: 11px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }}

        .verify-stat-value {{
            font-size: 18px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
        }}

        /* Footer */
        .footer {{
            text-align: center;
            padding: 30px 0;
            color: var(--text-muted);
            font-size: 13px;
        }}

        .footer a {{
            color: var(--accent-blue);
            text-decoration: none;
        }}

        /* Responsive */
        @media (max-width: 768px) {{
            h1 {{ font-size: 1.8rem; }}
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
            #chart-container {{ height: 350px; }}
            .container {{ padding: 12px; }}
        }}

        /* Loading animation */
        .loading {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            padding: 40px;
            color: var(--text-secondary);
        }}

        .loading-spinner {{
            width: 20px;
            height: 20px;
            border: 2px solid var(--border);
            border-top-color: var(--accent-blue);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }}

        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}

        /* Tooltip */
        .info-tooltip {{
            position: relative;
            cursor: help;
        }}

        .countdown {{
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent-gold);
            font-size: 14px;
            font-weight: 500;
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <div class="header-badge">
                <span class="pulse"></span>
                Kronos AI Prediction Engine
            </div>
            <h1><span class="btc-icon">₿</span> BTC/USDT K線預測</h1>
            <p class="subtitle">
                Powered by Kronos Foundation Model (AAAI 2026) · 
                預測時間: <span id="pred-time">{meta['prediction_time_local']}</span>
            </p>
        </div>

        <!-- Stats Grid -->
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">當前價格</div>
                <div class="stat-value" id="current-price">${meta['last_actual_price']:,.2f}</div>
                <div class="stat-sub">最新K線收盤價</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">預測終點</div>
                <div class="stat-value {'positive' if meta['predicted_price_change_pct'] >= 0 else 'negative'}" id="pred-price">
                    ${meta['predicted_final_price']:,.2f}
                </div>
                <div class="stat-sub">最後一根預測K線</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">預測漲跌幅</div>
                <div class="stat-value {'positive' if meta['predicted_price_change_pct'] >= 0 else 'negative'}" id="pred-change">
                    {'+' if meta['predicted_price_change_pct'] >= 0 else ''}{meta['predicted_price_change_pct']}%
                </div>
                <div class="stat-sub">相對當前價格</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">預測範圍</div>
                <div class="stat-value" style="font-size: 1.2rem; color: var(--accent-purple);">
                    {meta['prediction_candles']} 根 ({meta['interval']})
                </div>
                <div class="stat-sub">歷史輸入 {meta['lookback_candles']} 根</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">驗證倒計時</div>
                <div class="stat-value countdown" id="countdown">--:--:--</div>
                <div class="stat-sub">距第一根預測K線結束</div>
            </div>
        </div>

        <!-- Chart -->
        <div class="chart-section">
            <div class="chart-header">
                <div class="chart-title">
                    <h2>📈 K線圖</h2>
                </div>
                <div class="chart-legend">
                    <div class="legend-item">
                        <div class="legend-dot actual"></div>
                        歷史數據
                    </div>
                    <div class="legend-item">
                        <div class="legend-dot predicted"></div>
                        Kronos 預測
                    </div>
                </div>
            </div>
            <div id="chart-container"></div>
        </div>

        <!-- Prediction Details -->
        <div class="prediction-section">
            <div class="section-title">🔮 預測詳情</div>
            <div class="prediction-grid" id="pred-grid"></div>
        </div>

        <!-- Verification Section -->
        <div class="verify-section">
            <h3>🔍 驗證預測準確度</h3>
            <p>
                幾個小時後回來，點擊下方按鈕即可自動獲取實際K線數據，
                與 Kronos 預測結果進行對比，計算方向準確率、MAPE、收盤價偏差等指標。
            </p>
            <button id="verify-btn" onclick="verifyPrediction()">📊 獲取實際數據 & 驗證</button>
            <div id="verify-result"></div>
        </div>

        <!-- Footer -->
        <div class="footer">
            <p>
                ⚠️ 免責聲明: 本預測僅供學術研究，不構成任何投資建議。加密貨幣市場風險極高。<br>
                Model: <a href="https://github.com/shiyu-coder/Kronos" target="_blank">Kronos</a> · 
                Data: Binance API · Built with ❤️
            </p>
        </div>
    </div>

    <script>
        // Data
        const historicalData = {hist};
        const predictionData = {pred};
        const meta = {json.dumps(meta)};
        const lastActualPrice = meta.last_actual_price;

        // Initialize Chart
        function initChart() {{
            const container = document.getElementById('chart-container');
            const chart = LightweightCharts.createChart(container, {{
                layout: {{
                    background: {{ type: 'solid', color: '#1a1f2e' }},
                    textColor: '#94a3b8',
                    fontFamily: "'Inter', sans-serif",
                    fontSize: 12,
                }},
                grid: {{
                    vertLines: {{ color: 'rgba(42, 49, 66, 0.5)' }},
                    horzLines: {{ color: 'rgba(42, 49, 66, 0.5)' }},
                }},
                crosshair: {{
                    mode: LightweightCharts.CrosshairMode.Normal,
                    vertLine: {{ color: 'rgba(99, 102, 241, 0.3)', width: 1, style: 2 }},
                    horzLine: {{ color: 'rgba(99, 102, 241, 0.3)', width: 1, style: 2 }},
                }},
                rightPriceScale: {{
                    borderColor: '#2a3142',
                    scaleMargins: {{ top: 0.08, bottom: 0.15 }},
                }},
                timeScale: {{
                    borderColor: '#2a3142',
                    timeVisible: true,
                    secondsVisible: false,
                }},
                handleScroll: {{ mouseWheel: true, pressedMouseMove: true }},
                handleScale: {{ mouseWheel: true, pinch: true }},
            }});

            // Historical candlesticks
            const histSeries = chart.addCandlestickSeries({{
                upColor: '#22c55e',
                downColor: '#ef4444',
                borderDownColor: '#ef4444',
                borderUpColor: '#22c55e',
                wickDownColor: '#ef4444',
                wickUpColor: '#22c55e',
            }});
            histSeries.setData(historicalData);

            // Predicted candlesticks (using different colors to distinguish)
            const predSeries = chart.addCandlestickSeries({{
                upColor: 'rgba(168, 85, 247, 0.7)',
                downColor: 'rgba(251, 146, 60, 0.7)',
                borderDownColor: '#fb923c',
                borderUpColor: '#a855f7',
                wickDownColor: '#fb923c',
                wickUpColor: '#a855f7',
            }});
            predSeries.setData(predictionData);

            // Add separator line marker
            if (historicalData.length > 0 && predictionData.length > 0) {{
                const lastHistItem = historicalData[historicalData.length - 1];
                histSeries.createPriceLine({{
                    price: lastHistItem.close,
                    color: 'rgba(59, 130, 246, 0.5)',
                    lineWidth: 1,
                    lineStyle: 2,
                    axisLabelVisible: true,
                    title: '預測起點',
                }});
            }}

            // Volume
            const volSeries = chart.addHistogramSeries({{
                color: '#3b82f6',
                priceFormat: {{ type: 'volume' }},
                priceScaleId: 'vol',
            }});
            chart.priceScale('vol').applyOptions({{
                scaleMargins: {{ top: 0.85, bottom: 0 }},
            }});

            const volData = historicalData.map(d => ({{
                time: d.time,
                value: d.volume,
                color: d.close >= d.open ? 'rgba(34, 197, 94, 0.3)' : 'rgba(239, 68, 68, 0.3)',
            }})).concat(predictionData.map(d => ({{
                time: d.time,
                value: d.volume,
                color: d.close >= d.open ? 'rgba(168, 85, 247, 0.25)' : 'rgba(251, 146, 60, 0.25)',
            }})));
            volSeries.setData(volData);

            // Show last 100 historical + all predictions
            const showFrom = historicalData.length > 100 ? historicalData[historicalData.length - 100].time : historicalData[0].time;
            const showTo = predictionData[predictionData.length - 1].time;
            chart.timeScale().setVisibleRange({{ from: showFrom, to: showTo }});

            // Resize handler
            const resizeObserver = new ResizeObserver(() => {{
                chart.applyOptions({{ width: container.clientWidth }});
            }});
            resizeObserver.observe(container);

            // Store for verification
            window.mainChart = chart;
            window.histSeries = histSeries;
            window.predSeries = predSeries;
        }}

        // Populate prediction grid
        function populatePredGrid() {{
            const grid = document.getElementById('pred-grid');
            predictionData.forEach((d, i) => {{
                const change = ((d.close - lastActualPrice) / lastActualPrice * 100).toFixed(2);
                const isUp = d.close >= d.open;
                const date = new Date(d.time * 1000);
                const timeStr = date.toLocaleString('zh-TW', {{ 
                    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false 
                }});
                
                const card = document.createElement('div');
                card.className = 'pred-card';
                card.innerHTML = `
                    <div class="pred-time">#${{i+1}} ${{timeStr}}</div>
                    <div class="pred-price" style="color: ${{isUp ? '#22c55e' : '#ef4444'}}">
                        $${{d.close.toLocaleString()}}
                    </div>
                    <div class="pred-change ${{change >= 0 ? 'up' : 'down'}}">
                        ${{change >= 0 ? '▲' : '▼'}} ${{Math.abs(change)}}%
                    </div>
                `;
                grid.appendChild(card);
            }});
        }}

        // Countdown timer
        function startCountdown() {{
            if (predictionData.length === 0) return;
            const targetTime = predictionData[0].time * 1000;
            
            function update() {{
                const now = Date.now();
                const diff = targetTime - now;
                
                if (diff <= 0) {{
                    document.getElementById('countdown').textContent = '✅ 可驗證';
                    document.getElementById('countdown').style.color = '#22c55e';
                    return;
                }}
                
                const hours = Math.floor(diff / 3600000);
                const mins = Math.floor((diff % 3600000) / 60000);
                const secs = Math.floor((diff % 60000) / 1000);
                document.getElementById('countdown').textContent = 
                    `${{String(hours).padStart(2,'0')}}:${{String(mins).padStart(2,'0')}}:${{String(secs).padStart(2,'0')}}`;
                
                requestAnimationFrame(update);
            }}
            update();
        }}

        // Verify prediction
        async function verifyPrediction() {{
            const btn = document.getElementById('verify-btn');
            const resultDiv = document.getElementById('verify-result');
            btn.textContent = '⏳ 正在獲取實際數據...';
            btn.disabled = true;

            try {{
                // Fetch actual data from Binance
                const startTime = predictionData[0].time * 1000;
                const endTime = predictionData[predictionData.length - 1].time * 1000;
                
                const url = `https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=${{meta.interval}}&startTime=${{startTime}}&endTime=${{endTime}}&limit=1000`;
                
                const response = await fetch(url);
                const data = await response.json();
                
                if (data.length === 0) {{
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = `
                        <div style="color: var(--accent-gold); padding: 16px; background: rgba(245, 158, 11, 0.1); border-radius: 12px; border: 1px solid rgba(245, 158, 11, 0.2);">
                            ⏰ 預測時間段尚未完全到達，請稍後再試。目前只能驗證已經過去的時間段。
                        </div>
                    `;
                    btn.textContent = '📊 重新驗證';
                    btn.disabled = false;
                    return;
                }}

                // Parse actual data
                const actualData = data.map(d => ({{
                    time: Math.floor(d[0] / 1000),
                    open: parseFloat(d[1]),
                    high: parseFloat(d[2]),
                    low: parseFloat(d[3]),
                    close: parseFloat(d[4]),
                    volume: parseFloat(d[5]),
                }}));

                // Add actual data to chart as a new series
                const actualSeries = window.mainChart.addCandlestickSeries({{
                    upColor: 'rgba(34, 197, 94, 0.5)',
                    downColor: 'rgba(239, 68, 68, 0.5)',
                    borderDownColor: 'rgba(239, 68, 68, 0.8)',
                    borderUpColor: 'rgba(34, 197, 94, 0.8)',
                    wickDownColor: 'rgba(239, 68, 68, 0.8)',
                    wickUpColor: 'rgba(34, 197, 94, 0.8)',
                }});
                // Offset actual data slightly to show side by side
                actualSeries.setData(actualData);

                // Calculate metrics
                let directionCorrect = 0;
                let totalCompared = 0;
                let mapeSum = 0;
                let mseSum = 0;
                let maxError = 0;
                const comparisons = [];

                predictionData.forEach(pred => {{
                    const actual = actualData.find(a => a.time === pred.time);
                    if (actual) {{
                        totalCompared++;
                        
                        // Direction accuracy
                        const predDir = pred.close >= pred.open ? 1 : -1;
                        const actDir = actual.close >= actual.open ? 1 : -1;
                        if (predDir === actDir) directionCorrect++;
                        
                        // MAPE
                        const ape = Math.abs((actual.close - pred.close) / actual.close) * 100;
                        mapeSum += ape;
                        
                        // MSE
                        const se = Math.pow(actual.close - pred.close, 2);
                        mseSum += se;
                        
                        // Max error
                        maxError = Math.max(maxError, ape);
                        
                        comparisons.push({{ pred, actual, ape }});
                    }}
                }});

                const dirAccuracy = totalCompared > 0 ? (directionCorrect / totalCompared * 100).toFixed(1) : 'N/A';
                const mape = totalCompared > 0 ? (mapeSum / totalCompared).toFixed(2) : 'N/A';
                const rmse = totalCompared > 0 ? Math.sqrt(mseSum / totalCompared).toFixed(2) : 'N/A';
                const lastActual = actualData[actualData.length - 1];
                const lastPred = predictionData[Math.min(predictionData.length - 1, actualData.length - 1)];
                const closeDiff = lastActual ? ((lastPred.close - lastActual.close) / lastActual.close * 100).toFixed(2) : 'N/A';

                resultDiv.style.display = 'block';
                resultDiv.innerHTML = `
                    <div style="margin-bottom: 12px; color: var(--text-secondary);">
                        ✅ 已對比 <strong>${{totalCompared}}</strong> 根K線 (共 ${{predictionData.length}} 根預測)
                    </div>
                    <div class="verify-stats">
                        <div class="verify-stat">
                            <div class="verify-stat-label">方向準確率</div>
                            <div class="verify-stat-value" style="color: ${{parseFloat(dirAccuracy) >= 50 ? '#22c55e' : '#ef4444'}}">${{dirAccuracy}}%</div>
                        </div>
                        <div class="verify-stat">
                            <div class="verify-stat-label">平均絕對百分比誤差 (MAPE)</div>
                            <div class="verify-stat-value">${{mape}}%</div>
                        </div>
                        <div class="verify-stat">
                            <div class="verify-stat-label">均方根誤差 (RMSE)</div>
                            <div class="verify-stat-value">$${{parseFloat(rmse).toLocaleString()}}</div>
                        </div>
                        <div class="verify-stat">
                            <div class="verify-stat-label">最大單根誤差</div>
                            <div class="verify-stat-value">${{maxError.toFixed(2)}}%</div>
                        </div>
                        <div class="verify-stat">
                            <div class="verify-stat-label">終點價格偏差</div>
                            <div class="verify-stat-value" style="color: ${{Math.abs(parseFloat(closeDiff)) < 1 ? '#22c55e' : '#f59e0b'}}">${{closeDiff}}%</div>
                        </div>
                        <div class="verify-stat">
                            <div class="verify-stat-label">實際最終價格</div>
                            <div class="verify-stat-value">$${{lastActual ? lastActual.close.toLocaleString() : 'N/A'}}</div>
                        </div>
                    </div>
                `;

                btn.textContent = '🔄 重新驗證';
                btn.disabled = false;

            }} catch (err) {{
                resultDiv.style.display = 'block';
                resultDiv.innerHTML = `
                    <div style="color: var(--accent-red); padding: 16px; background: rgba(239, 68, 68, 0.1); border-radius: 12px;">
                        ❌ 獲取數據失敗: ${{err.message}} <br>
                        可能是網絡問題或 CORS 限制，可嘗試用瀏覽器直接打開 API。
                    </div>
                `;
                btn.textContent = '📊 重試';
                btn.disabled = false;
            }}
        }}

        // Initialize
        document.addEventListener('DOMContentLoaded', () => {{
            initChart();
            populatePredGrid();
            startCountdown();

            // Format prediction time
            const predTimeEl = document.getElementById('pred-time');
            try {{
                const dt = new Date(meta.prediction_time);
                predTimeEl.textContent = dt.toLocaleString('zh-TW');
            }} catch(e) {{}}
        }});
    </script>
</body>
</html>"""
    
    html_path = os.path.join(output_dir, "btc_prediction.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"🌐 HTML visualization saved to {html_path}")
    return html_path


def main():
    parser = argparse.ArgumentParser(description="BTC K-Line Prediction with Kronos")
    parser.add_argument("--interval", type=str, default="1h", help="Kline interval (1m, 5m, 15m, 30m, 1h, 4h, 1d)")
    parser.add_argument("--lookback", type=int, default=400, help="Number of historical candles for input")
    parser.add_argument("--pred_len", type=int, default=24, help="Number of candles to predict")
    parser.add_argument("--sample_count", type=int, default=3, help="Number of prediction samples to average")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--output", type=str, default="./btc_output", help="Output directory")
    args = parser.parse_args()
    
    print("=" * 60)
    print("  ₿ BTC/USDT K線預測 - Kronos AI Foundation Model")
    print("=" * 60)
    
    # 1. Download data
    df = download_btc_data(interval=args.interval, limit=args.lookback + 50)
    
    # 2. Run prediction
    pred_df, x_df, x_timestamp, y_timestamp = run_prediction(
        df, args.lookback, args.pred_len, args.interval,
        sample_count=args.sample_count, temperature=args.temperature
    )
    
    # 3. Save results
    result = save_results(x_df, pred_df, x_timestamp, y_timestamp, args.interval, args.output)
    
    # 4. Generate HTML visualization
    html_path = generate_html(result, args.output)
    
    print("\n" + "=" * 60)
    print("  ✅ 預測完成！")
    print(f"  📊 當前價格: ${result['meta']['last_actual_price']:,.2f}")
    print(f"  🔮 預測終點: ${result['meta']['predicted_final_price']:,.2f}")
    print(f"  📈 預測變化: {'+' if result['meta']['predicted_price_change_pct'] >= 0 else ''}{result['meta']['predicted_price_change_pct']}%")
    print(f"\n  🌐 打開 {html_path} 查看可視化結果")
    print(f"  🔍 幾小時後再次打開頁面，點擊「驗證」按鈕查看準確度")
    print("=" * 60)
    
    return html_path


if __name__ == "__main__":
    main()
