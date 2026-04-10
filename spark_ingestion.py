import os
import requests
from dotenv import load_dotenv
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType , StructField , StringType
from pyspark.sql.functions import current_timestamp

load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

def fetch_news_data(query='Tesla'):
    """Fetches raw JSON from the API."""
    print(f"Fetching news for: {query}")
    url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&apiKey={NEWS_API_KEY}"
    response = requests.get(url)

    if response.status_code == 200 :
        articles = response.json().get('articles' , [])
        # We will extract just the core data we need for our AI agent
        cleaned_articles = []
        for a in articles[:10]: # Grab top 10 recent articles
            cleaned_articles.append({
                "title" : str(a.get("title")),
                "source" : str(a.get("source" , {}).get("name")),
                "date" : str(a.get("publishedAt")),
                "content" : str(a.get("description")) # The AI needs this text for RAG
            })
        return cleaned_articles
    else :
        print("Failed to fetch the data.")
        return []

def run_spark_pipeline():
    print("--- Initializing Apache Spark ---")

    # 1. Initialize Spark and attach the MongoDB Connector
    spark = SparkSession.builder\
        .appName("MarketNewsIngestion")\
        .config("spark.jars.packages", "org.mongodb.spark:mongo-spark-connector_2.13:10.4.0")\
        .getOrCreate()
    
    # 2. Fetch the raw data
    raw_data = fetch_news_data()
    if not raw_data:
        return
    
    # 3. Define our strict Schema
    schema = StructType([
        StructField("title" , StringType() , True),
        StructField("source" , StringType() , True),
        StructField("date" , StringType() , True),
        StructField("content" , StringType() , True)
    ])

    # 4. Load data into a Spark DataFrame
    df = spark.createDataFrame(raw_data , schema=schema)

    # 5. Transform: Add an ingestion timestamp (crucial for time-series/tracking)
    df = df.withColumn("ingested_at" , current_timestamp())

    print("--- Spark DataFrame Ready ---")
    df.show(truncate=False) # This prints a preview in the terminal

    # 6. Load: Write the DataFrame directly into MongoDB
    print("--- Writing to MongoDB ---")
    df.write.format("mongodb")\
        .option("spark.mongodb.connection.uri", "mongodb://localhost:27017")\
        .option("spark.mongodb.database", "market_db")\
        .option("spark.mongodb.collection", "news_collection")\
        .mode("append")\
        .save()
    
    print("Success! Data in MongoDB")

if __name__ == '__main__':
    run_spark_pipeline()
