 Sentiment Analysis Project (VADER + RoBERTa)

(Dataset Link : https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews?resource=download)


📖 Overview
This project analyzes customer review sentiments using both traditional and deep learning approaches. It applies VADER sentiment analysis and a pre-trained RoBERTa transformer model to evaluate whether reviews are positive, negative, or neutral, and compares results with user-given star ratings.


🧠 Models Used
- **VADER (Valence Aware Dictionary and sEntiment Reasoner)**  
  Rule-based model suitable for short texts and social media.
- **RoBERTa (cardiffnlp/twitter-roberta-base-sentiment)**  
  Transformer-based model providing probabilistic sentiment scores.

🛠️ Features
- Review score distribution visualization
- Text preprocessing without NLTK tokenization
- Sentiment comparison between VADER and RoBERTa
- Pairplot visualization of sentiment scores
- Real-time sentiment prediction for user input text

 📂 Dataset
- `Reviews.csv`
- Required columns:
  - `Id` – unique review ID
  - `Score` – rating (1–5)
  - `Text` – review content

 📦 Dependencies
```bash
pip install pandas matplotlib seaborn tqdm nltk transformers scipy torch
