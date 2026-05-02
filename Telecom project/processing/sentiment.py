from textblob import TextBlob


def add_sentiment(df):

    def get_sentiment(text):
        score = TextBlob(text).sentiment.polarity

        if score > 0:
            return "Positive"
        elif score < 0:
            return "Negative"
        else:
            return "Neutral"

    df["sentiment"] = df["comment"].apply(get_sentiment)

    return df