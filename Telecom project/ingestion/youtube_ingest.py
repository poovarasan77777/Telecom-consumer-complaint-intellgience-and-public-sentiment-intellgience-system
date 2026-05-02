from googleapiclient.discovery import build
import pandas as pd
from config.settings import YOUTUBE_API_KEY


def fetch_youtube_comments(query="telecom issues", max_videos=3):
    if not YOUTUBE_API_KEY:
        print("Warning: YOUTUBE_API_KEY not found in environment variables. Skipping YouTube data collection.")
        return pd.DataFrame()

    print("Fetching YouTube data...")

    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

        search = youtube.search().list(
            q=query,
            part="snippet",
            type="video",
            maxResults=max_videos
        ).execute()
    except Exception as e:
        print(f"Error fetching YouTube data: {e}")
        return pd.DataFrame()

    all_comments = []

    for item in search["items"]:
        video_id = item["id"]["videoId"]

        comments_request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=50
        ).execute()

        for c in comments_request["items"]:
            text = c["snippet"]["topLevelComment"]["snippet"]["textDisplay"]

            all_comments.append({
                "video_id": video_id,
                "comment": text
            })

    df = pd.DataFrame(all_comments)

    print(f"Fetched {len(df)} comments")

    return df