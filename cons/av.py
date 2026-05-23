from kafka import KafkaConsumer
import json
from collections import defaultdict

consumer = KafkaConsumer(
    'stock-prices',
    bootstrap_servers=['kafka-broker:9092'],
    value_deserializer=lambda m: json.loads(m.decode('utf-8'))
)

totals = defaultdict(float)
counts = defaultdict(int)

for message in consumer:
    stock_data = message.value
    stock = stock_data["stock"]
    totals[stock] += stock_data["price"]
    counts[stock] += 1
    avg_price = totals[stock] / counts[stock]
    print(f"{stock} average price: {avg_price:.2f}")
