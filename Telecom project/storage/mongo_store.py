import os
import pandas as pd
from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError
from config.settings import MONGO_URI, DB_NAME


def store_data(df, collection_name):
    if df.empty:
        print(f"No data to store for {collection_name}")
        return

    try:
        # Use a short timeout to fail fast if MongoDB is down
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        db = client[DB_NAME]
        collection = db[collection_name]
        
        records = df.to_dict("records")
        collection.insert_many(records)
        print(f"Successfully stored {len(records)} records in MongoDB collection: {collection_name}")
        
    except (ServerSelectionTimeoutError, Exception) as e:
        print(f"Warning: Could not connect to MongoDB. Saving to CSV instead. Error: {e}")
        
        # Ensure data directory exists
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", f"{collection_name}.csv")
        df.to_csv(file_path, index=False)
        print(f"Data saved to {file_path}")