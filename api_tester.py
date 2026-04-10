import os 
import requests
from dotenv import load_dotenv

load_dotenv()

ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

def test_alpha_vantage():
    print("--- Testing Alpha Vantage ---")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol=TSLA&apikey={ALPHA_VANTAGE_API_KEY}"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        print("Success! Here is the latest quote for TSLA")
        print(data)
    else :
        print(f"Failed with status code: {response.status_code}")

def test_news_api():
    print("--- Testing NewsAPi ---")
    url = f"https://newsapi.org/v2/everything?q=Tesla&language=en&sortBy=publishedAt&apiKey={NEWS_API_KEY}"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        print("Success! Here is the first news article found")

        if data.get('articles'):
            first_article = data['articles'][0]
            print(f"Title: {first_article.get('title')}")
            print(f"Source: {first_article.get('source' , {}).get('name')}")
            print(f"Date: {first_article.get('publishedAt')}")
        else :
            print(f"Falied with status code: {response.status_code}")

if __name__ == '__main__':
    test_alpha_vantage()
    test_news_api()

