import sys
sys.path.insert(0, ".")

import pandas as pd
from model import Kronos, KronosTokenizer, KronosPredictor

# 1. Load Model and Tokenizer (auto-downloads from HuggingFace)
print("Loading tokenizer...")
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
print("Loading model...")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. Instantiate Predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)
print(f"Using device: {predictor.device}")

# 3. Prepare Data
df = pd.read_csv("./examples/data/XSHG_5min_600977.csv")
df['timestamps'] = pd.to_datetime(df['timestamps'])

lookback = 400
pred_len = 120

x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']

# 4. Make Prediction
print("Generating predictions...")
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)

# 5. Results
print("\n=== Forecasted Data ===")
print(pred_df.head(10))
print(f"\nPrediction shape: {pred_df.shape}")
print(f"Columns: {list(pred_df.columns)}")

# Save result
pred_df.to_csv("./examples/prediction_result.csv")
print("\nResults saved to examples/prediction_result.csv")
print("\n✅ Kronos workspace setup validated successfully!")
