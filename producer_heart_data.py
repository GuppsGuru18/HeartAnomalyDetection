import json
import pandas as pd
from kafka import KafkaProducer
import time

# ✅ Better producer config for Docker
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    retries=5,
    request_timeout_ms=60000,
    connections_max_idle_ms=60000,
    reconnect_backoff_ms=1000,
    max_block_ms=60000
)

df = pd.read_csv("heart_failure_large.csv")
print(f"Streaming {len(df)} records...")

for i, row in df.iterrows():
    record = {k: (v.item() if hasattr(v, 'item') else v) for k, v in row.to_dict().items()}
    producer.send("heart_data", record)
    
    if i % 100_000 == 0 and i > 0:
        print(f"Sent {i} records")

producer.flush()
producer.close()
print("✅ Streaming completed")





