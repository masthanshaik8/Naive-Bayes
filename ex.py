import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'review': [
        'I loved this movie, it was fantastic!', 'The acting was terrible and boring.',
        'Total waste of time, do not watch.', 'Amazing cinematography and great plot.',
        'I hated every minute of it.', 'Highly recommended for everyone!',
        'Worst movie I have ever seen.', 'A masterpiece of modern cinema.'
    ],
    'sentiment': [1, 0, 0, 1, 0, 1, 0, 1] 
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['review'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

new_review = ["That was a brilliant and fun experience!"]
new_review_transformed = vectorizer.transform(new_review)

prediction = nb_model.predict(new_review_transformed)
sentiment = "Positive" if prediction[0] == 1 else "Negative"

print(f"Review: {new_review[0]}")
print(f"Predicted Sentiment: {sentiment}")