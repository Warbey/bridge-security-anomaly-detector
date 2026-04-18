import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import DoubleTensorType
import onnxmltools

# Generate dummy data for bridge security anomaly detection
def generate_dummy_bridge_data(n_samples=900):
    np.random.seed(42)
    # 0 = Normal, 1 = Anomalous / Suspicious
    anomaly = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    
    data = {
        'bridge_amount_usd': np.random.uniform(100, 5000000, n_samples) * np.where(anomaly == 1, 1.8, 1.0),
        'tx_count_1h': np.random.randint(1, 80, n_samples) * np.where(anomaly == 1, 2.5, 1.0),
        'time_of_day': np.random.uniform(0, 24, n_samples),
        'gas_price_multiplier': np.random.uniform(0.8, 5.0, n_samples) * np.where(anomaly == 1, 1.6, 1.0),
        'destination_chain_delay': np.random.uniform(5, 1200, n_samples),
        'wallet_age_days': np.random.randint(1, 800, n_samples),
        'repeat_bridge_count': np.random.randint(0, 25, n_samples) * np.where(anomaly == 1, 3, 1),
        'cross_chain_pattern_score': np.random.uniform(0.0, 1.0, n_samples) * anomaly,
    }
    
    df = pd.DataFrame(data)
    df['anomaly_detected'] = anomaly
    return df

df = generate_dummy_bridge_data()
features = ['bridge_amount_usd', 'tx_count_1h', 'time_of_day', 'gas_price_multiplier',
            'destination_chain_delay', 'wallet_age_days', 'repeat_bridge_count',
            'cross_chain_pattern_score']

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=70, max_depth=9, random_state=42))
])

pipeline.fit(df[features], df['anomaly_detected'])

joblib.dump(pipeline, 'bridge_anomaly_pipeline.pkl')

n_features = len(features)
initial_type = [('float_input', DoubleTensorType([None, n_features]))]
onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=17)
onnxmltools.utils.save_model(onnx_model, 'bridge_security_anomaly_detector.onnx')

print("✅ Bridge Security Anomaly Detector trained and exported successfully!")
print("ONNX file: bridge_security_anomaly_detector.onnx")
print("Example predictions:", pipeline.predict(df[features][:5]))
