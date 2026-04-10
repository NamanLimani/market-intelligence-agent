from pymongo import MongoClient

def run_diagnostics():
    print("--- Running MongoDB Diagnostics ---")
    client = MongoClient("mongodb://localhost:27017/")
    
    # 1. Check all databases that exist
    databases = client.list_database_names()
    print(f"1. Available Databases: {databases}")
    
    # 2. Check collections inside market_db
    if "market_db" in databases:
        db = client["market_db"]
        collections = db.list_collection_names()
        print(f"2. Collections in 'market_db': {collections}")
        
        # 3. Check document count
        if "news_collection" in collections:
            count = db["news_collection"].count_documents({})
            print(f"3. Documents in 'news_collection': {count}")
        else:
            print("3. 'news_collection' DOES NOT EXIST!")
    else:
        print("2. 'market_db' DOES NOT EXIST!")

if __name__ == "__main__":
    run_diagnostics()