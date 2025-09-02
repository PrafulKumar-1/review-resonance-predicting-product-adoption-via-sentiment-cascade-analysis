import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import networkx as nx
import matplotlib.pyplot as plt

# Download required NLTK data (only needs to be done once)
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# 1. Data Generation (Synthetic Reviews)
data = {
    'product_id': [1, 1, 1, 2, 2, 2, 3, 3, 3],
    'user_id': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'],
    'review_text': [
        "This is a great product!",
        "I really like it, but...",
        "It's okay, I guess.",
        "Terrible! Do not buy.",
        "Not as good as I expected.",
        "It's alright.",
        "Amazing! Best purchase ever.",
        "Pretty good, I recommend it.",
        "Meh, it's usable."
    ],
    'rating': [5, 4, 3, 1, 2, 3, 5, 4, 3],
    'timestamp': [1678886400, 1678972800, 1679059200, 1679145600, 1679232000, 1679318400, 1679404800, 1679491200, 1679577600], # Timestamps in seconds since epoch
    'adoption_rate': [0.8, 0.6, 0.7, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7] # Synthetic adoption rate
}
df = pd.DataFrame(data)

# 2. Sentiment Analysis
sid = SentimentIntensityAnalyzer()
df['sentiment_score'] = df['review_text'].apply(lambda text: sid.polarity_scores(text)['compound'])

# 3. Temporal Sentiment Aggregation (Simple Moving Average)
def calculate_moving_average(product_id, window=3):
    product_reviews = df[df['product_id'] == product_id].sort_values('timestamp')
    sentiment_scores = product_reviews['sentiment_score'].rolling(window=window, min_periods=1).mean()
    return sentiment_scores.values

df['moving_avg_sentiment'] = df.groupby('product_id')['sentiment_score'].transform(calculate_moving_average)

# 4. Network Effect Simulation (Simple User Influence)
# Create a simple graph where users who reviewed earlier influence later reviewers
G = nx.DiGraph()
for product_id in df['product_id'].unique():
    product_df = df[df['product_id'] == product_id].sort_values('timestamp')
    users = product_df['user_id'].tolist()
    for i in range(len(users) - 1):
        G.add_edge(users[i], users[i+1])

# Assign sentiment scores as node attributes
for index, row in df.iterrows():
    try:
        G.nodes[row['user_id']]['sentiment'] = row['sentiment_score']
    except KeyError:
        pass # Handle cases where user_id is not in the graph

# Simulate influence propagation (simplified)
influence_scores = {}
for node in G.nodes():
    influenced_score = 0
    influencers = list(G.predecessors(node))
    if influencers:
        influenced_score = np.mean([G.nodes[influencer].get('sentiment', 0) for influencer in influencers]) #get sentiment, default to 0 if missing
    influence_scores[node] = influenced_score

# Map influence scores back to the DataFrame
df['influence_score'] = df['user_id'].map(influence_scores)
df['influence_score'] = df['influence_score'].fillna(0) # Handle initial reviewers

# 5. Feature Engineering
df['combined_sentiment'] = df['moving_avg_sentiment'] + df['influence_score']

# 6. Model Training
X = df[['sentiment_score', 'moving_avg_sentiment', 'influence_score', 'combined_sentiment']]
y = df['adoption_rate']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# 7. Prediction and Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# 8. Visualization (Example: Predicted vs. Actual Adoption Rate)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Adoption Rate")
plt.ylabel("Predicted Adoption Rate")
plt.title("Actual vs. Predicted Adoption Rate")
plt.show()

# 9. Network Visualization (Optional - requires larger dataset for meaningful visualization)
# pos = nx.spring_layout(G)  # Layout algorithm
# nx.draw(G, pos, with_labels=True, node_size=500, node_color="skyblue", font_size=10, font_weight="bold")
# plt.title("Reviewer Influence Network")
# plt.show()