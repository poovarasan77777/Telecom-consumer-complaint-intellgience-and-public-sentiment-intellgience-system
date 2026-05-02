import requests
import pandas as pd
from config.settings import FCC_API_URL


def fetch_fcc_data():
    print("Fetching FCC data...")

    response = requests.get(FCC_API_URL)

    if response.status_code != 200:
        raise Exception("Failed to fetch FCC data")

    data = response.json()

    df = pd.DataFrame(data)

    print(f"Fetched {len(df)} FCC records")

    return df