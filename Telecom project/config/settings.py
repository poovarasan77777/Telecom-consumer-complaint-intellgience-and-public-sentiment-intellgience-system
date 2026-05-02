import os
from dotenv import load_dotenv

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

# CGB Consumer Complaints Data
FCC_API_URL = "https://opendata.fcc.gov/resource/3xyp-aqkj.json?$limit=5000"

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "telecom_ai"

FCC_COLLECTION = "fcc_data"
YT_COLLECTION = "youtube_data"