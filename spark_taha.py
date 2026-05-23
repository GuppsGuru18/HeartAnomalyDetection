from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, to_json, struct
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import sys

print("=" * 60)
print("🚀 Starting Heart Anomaly Detection Pipeline")
print("=" * 60)

# --------------------------------------------------
# 1. Spark Session
# --------------------------------------------------
print("\n[1/12] Creating Spark Session...")
try:
    spark = SparkSession.builder \
        .appName("HeartAnomalyDetection") \
        .master("spark://spark-master:7077") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    print("✅ Spark Session created")
except Exception as e:
    print(f"❌ Failed to create Spark Session: {e}")
    sys.exit(1)

# --------------------------------------------------
# 2. Load Historical Training Data from HDFS
# --------------------------------------------------
print("\n[2/12] Loading training data from HDFS...")
hdfs_csv_path = "hdfs://namenode:9000/heart_data/heart_failure_large.csv"

try:
    raw_data = spark.read.csv(
        hdfs_csv_path,
        header=True,
        inferSchema=True
    )
    
    count = raw_data.count()
    print(f"✅ Loaded {count:,} records")
    print(f"   Columns: {raw_data.columns}")
    
except Exception as e:
    print(f"❌ Failed to load data from HDFS: {e}")
    print("   Check if HDFS is running and data exists at:")
    print(f"   {hdfs_csv_path}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 3. Feature Selection (NO leakage)
# --------------------------------------------------
print("\n[3/12] Setting up features...")
feature_cols = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking"
]

# FIXED: Added handleInvalid="skip" to training assembler too
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="skip"  # IMPORTANT: Handle nulls gracefully
)

try:
    dataset = assembler.transform(raw_data) \
        .select("features", col("DEATH_EVENT").alias("label"))
    
    train_df, test_df = dataset.randomSplit([0.8, 0.2], seed=42)
    
    train_df.cache()
    test_df.cache()
    
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"✅ Features assembled")
    print(f"   Train: {train_count:,} | Test: {test_count:,}")
    
except Exception as e:
    print(f"❌ Feature assembly failed: {e}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 4. Train Models
# --------------------------------------------------
print("\n[4/12] Training Logistic Regression...")
try:
    lr = LogisticRegression(maxIter=20)
    lr_model = lr.fit(train_df)
    print("✅ LR model trained")
except Exception as e:
    print(f"❌ LR training failed: {e}")
    spark.stop()
    sys.exit(1)

print("\n[5/12] Training Random Forest...")
try:
    rf = RandomForestClassifier(
        numTrees=50,
        maxDepth=8,
        seed=42
    )
    rf_model = rf.fit(train_df)
    print("✅ RF model trained")
except Exception as e:
    print(f"❌ RF training failed: {e}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 5. Evaluate Models
# --------------------------------------------------
print("\n[6/12] Evaluating models...")
try:
    auc_eval = BinaryClassificationEvaluator(metricName="areaUnderROC")
    f1_eval = MulticlassClassificationEvaluator(metricName="f1")
    
    lr_preds = lr_model.transform(test_df)
    rf_preds = rf_model.transform(test_df)
    
    lr_auc = auc_eval.evaluate(lr_preds)
    lr_f1 = f1_eval.evaluate(lr_preds)
    rf_auc = auc_eval.evaluate(rf_preds)
    rf_f1 = f1_eval.evaluate(rf_preds)
    
    print(f"✅ Model Performance:")
    print(f"   LR: AUC={lr_auc:.4f}, F1={lr_f1:.4f}")
    print(f"   RF: AUC={rf_auc:.4f}, F1={rf_f1:.4f}")
    
    metrics = [
        ("lr_auc", lr_auc),
        ("lr_f1", lr_f1),
        ("rf_auc", rf_auc),
        ("rf_f1", rf_f1)
    ]
    
    metrics_df = spark.createDataFrame(metrics, ["metric", "value"])
    
except Exception as e:
    print(f"❌ Model evaluation failed: {e}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 6. Save Metrics to HDFS
# --------------------------------------------------
print("\n[7/12] Saving metrics to HDFS...")
try:
    metrics_df.write.mode("overwrite").csv(
        "hdfs://namenode:9000/results/model_metrics"
    )
    print("✅ Metrics saved")
except Exception as e:
    print(f"⚠️  Failed to save metrics (non-critical): {e}")

# Cleanup training data
train_df.unpersist()
test_df.unpersist()
print("   Training data unpersisted")

# --------------------------------------------------
# 7. Kafka Streaming Schema
# --------------------------------------------------
print("\n[8/12] Setting up Kafka schema...")
kafka_schema = StructType([
    StructField("age", DoubleType()),
    StructField("anaemia", IntegerType()),
    StructField("creatinine_phosphokinase", DoubleType()),
    StructField("diabetes", IntegerType()),
    StructField("ejection_fraction", DoubleType()),
    StructField("high_blood_pressure", IntegerType()),
    StructField("platelets", DoubleType()),
    StructField("serum_creatinine", DoubleType()),
    StructField("serum_sodium", DoubleType()),
    StructField("sex", IntegerType()),
    StructField("smoking", IntegerType()),
    StructField("time", IntegerType()),
    StructField("DEATH_EVENT", IntegerType())
])
print("✅ Schema defined")

# --------------------------------------------------
# 8. Read Streaming Data from Kafka
# --------------------------------------------------
print("\n[9/12] Connecting to Kafka stream...")
try:
    kafka_stream = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "kafka-broker:29092") \
        .option("subscribe", "heart_data") \
        .option("startingOffsets", "earliest") \
        .option("failOnDataLoss", "false") \
        .load()
    
    parsed_stream = kafka_stream.select(
        from_json(col("value").cast("string"), kafka_schema).alias("data")
    ).select("data.*")
    
    print("✅ Kafka stream connected")
    
except Exception as e:
    print(f"❌ Kafka connection failed: {e}")
    print("   Check if Kafka broker is running at kafka-broker:29092")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 9. Assemble Features for Streaming Data
# --------------------------------------------------
print("\n[10/12] Setting up streaming feature assembly...")
try:
    stream_assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features",
        handleInvalid="skip"
    )
    stream_features = stream_assembler.transform(parsed_stream)
    print("✅ Stream assembler configured")
    
except Exception as e:
    print(f"❌ Stream assembler setup failed: {e}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 10. Predict Anomalies (Random Forest)
# --------------------------------------------------
print("\n[11/12] Applying predictions to stream...")
try:
    stream_predictions = rf_model.transform(stream_features)
    print("✅ Prediction pipeline ready")
    
except Exception as e:
    print(f"❌ Prediction setup failed: {e}")
    spark.stop()
    sys.exit(1)

# --------------------------------------------------
# 11. Filter Anomalies (prediction == 1)
# --------------------------------------------------
print("\n[12/12] Setting up alert filtering...")
alerts = stream_predictions \
    .filter(col("prediction") == 1) \
    .select(to_json(struct([col(c) for c in stream_predictions.columns])).alias("value"))

# --------------------------------------------------
# 12. Send Alerts to Kafka WITH MONITORING
# --------------------------------------------------
print("\n🚨 Starting alert stream to Kafka...")

# Add a foreachBatch function to monitor what's happening
def process_and_send_batch(batch_df, batch_id):
    """Process each micro-batch and log statistics"""
    try:
        batch_count = batch_df.count()
        
        if batch_count > 0:
            print(f"\n📦 Batch {batch_id}:")
            print(f"   🚨 High-risk alerts: {batch_count}")
            
            # Show sample of alerts (first 3)
            print("   Sample alerts:")
            batch_df.select("value").show(3, truncate=False)
            
            # Write to Kafka
            batch_df.write \
                .format("kafka") \
                .option("kafka.bootstrap.servers", "kafka-broker:29092") \
                .option("topic", "heart_alerts") \
                .save()
            
            print(f"   ✅ Batch {batch_id} sent to Kafka")
        else:
            print(f"\n📦 Batch {batch_id}: No high-risk alerts (all predictions were 0)")
            
    except Exception as e:
        print(f"   ❌ Batch {batch_id} failed: {e}")
        raise

try:
    # Use foreachBatch for better monitoring
    alert_query = alerts.writeStream \
        .foreachBatch(process_and_send_batch) \
        .option("checkpointLocation", "hdfs://namenode:9000/checkpoints/heart_alerts") \
        .trigger(processingTime='10 seconds') \
        .start()
    
    print("✅ Alert stream started successfully")
    print(f"   Status: {alert_query.status}")
    print("\n" + "=" * 60)
    print("🔄 STREAMING ACTIVE - Monitoring every 10 seconds")
    print("   You'll see batch updates as data arrives")
    print("   Press Ctrl+C to stop")
    print("=" * 60)
    
    import time
    # Monitor stream health every 30 seconds
    while alert_query.isActive:
        try:
            time.sleep(30)
            progress = alert_query.lastProgress
            if progress:
                num_input_rows = progress.get('numInputRows', 0)
                input_rate = progress.get('inputRowsPerSecond', 0)
                print(f"\n📊 Stream Health Check:")
                print(f"   Input rows processed: {num_input_rows}")
                print(f"   Processing rate: {input_rate:.2f} rows/sec")
        except KeyboardInterrupt:
            break
    
except KeyboardInterrupt:
    print("\n\n🛑 Received stop signal...")
    if alert_query.isActive:
        alert_query.stop()
    print("✅ Stream stopped gracefully")
    spark.stop()
    print("✅ Spark session closed")
    
except Exception as e:
    print(f"\n❌ STREAMING ERROR: {e}")
    import traceback
    traceback.print_exc()
    
    if 'alert_query' in locals() and alert_query.isActive:
        alert_query.stop()
    spark.stop()
    sys.exit(1)