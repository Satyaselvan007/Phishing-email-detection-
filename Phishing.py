import pandas as pd
import re
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv("emails.csv")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_url_features(text):
    urls = re.findall(r'https?://\S+|www\.\S+', str(text))

    url_count = len(urls)
    long_urls = sum(len(url) > 30 for url in urls)
    ip_urls = sum(
        bool(re.search(r'\d+\.\d+\.\d+\.\d+', url))
        for url in urls
    )

    return [url_count, long_urls, ip_urls]

suspicious_words = [
    "verify", "urgent", "click", "login",
    "password", "bank", "reward", "winner",
    "free", "account", "security", "limited"
]

def keyword_count(text):
    text = str(text).lower()
    return sum(word in text for word in suspicious_words)

data["clean_text"] = data["text"].apply(clean_text)

url_features = data["text"].apply(extract_url_features)

data["url_count"] = url_features.apply(lambda x: x[0])
data["long_url_count"] = url_features.apply(lambda x: x[1])
data["ip_url_count"] = url_features.apply(lambda x: x[2])
data["keyword_count"] = data["text"].apply(keyword_count)

vectorizer = TfidfVectorizer(max_features=5000)
text_features = vectorizer.fit_transform(data["clean_text"])

extra_features = data[
    ["url_count", "long_url_count", "ip_url_count", "keyword_count"]
].values

X = hstack([text_features, extra_features])
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

sample_email = """
Your account has been suspended.
Click here to verify your login.
http://192.168.1.1/login
"""

cleaned = clean_text(sample_email)

tfidf_feature = vectorizer.transform([cleaned])

url_feature = extract_url_features(sample_email)

combined_feature = hstack([
    tfidf_feature,
    [[
        url_feature[0],
        url_feature[1],
        url_feature[2],
        keyword_count(sample_email)
    ]]
])

prediction = model.predict(combined_feature)[0]
confidence = model.predict_proba(combined_feature).max() * 100
