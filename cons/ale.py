from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    'stock-prices',
    bootstrap_servers=['kafka-broker:9092'],
    value_deserializer=lambda m: json.loads(m.decode('utf-8'))
)

for message in consumer:
    stock_data = message.value
    if stock_data["price"] > 1500:
        print(f"ALERT! {stock_data['stock']} price is high: {stock_data['price']}")
