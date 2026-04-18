import opengradient as og

EMAIL = "ernestamachree4@gmail.com"
PASSWORD = "your_model_hub_password_here"

model_name = "Stunnerr101/bridge-security-anomaly-detector"

hub = og.ModelHub(email=EMAIL, password=PASSWORD)

try:
    hub.create_model(model_name, model_desc="Bridge security anomaly detector for cross-chain transfers")
    print("✅ Repository created (or already exists).")
except Exception as e:
    print("Repository note:", str(e))

hub.upload(model_path="bridge_security_anomaly_detector.onnx", 
           model_name=model_name, 
           version="1.0.0")

print("🎉 Bridge security anomaly detector uploaded!")
print("Check https://hub.opengradient.ai/")
