import pandas as pd
import string
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Download stopwords (only first time)
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("tweet_emotions.csv")

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

# Apply preprocessing
data['content_processed'] = data['content'].apply(preprocess)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['content_processed'])

y = data['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction function
def predict_emotion(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    return model.predict(vector)[0]

def predict_emotion(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    return model.predict(vector)[0]