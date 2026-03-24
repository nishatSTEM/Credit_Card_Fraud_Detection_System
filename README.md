# Dataset Description 
This project uses the credit card fraud detection dataset. The dataset are highly imbalanced because the fraudulent
transactions represent only a small fraction of all transactions.  

# Dataset overview 
-Total Transactions: 284,807

-Fraudulent Transactions: 492

-Legitimate Transactions: 284,315

-Fraud Percentage: ~0.172% 

# Feature imformation 
The dataset contains 30 input features and 1 target variable:

-Time
-V1 – V28 (PCA-transformed features)
-Amount

Target variable:
-Class [0--> Legitimate transaction, 1--> Fraudulent transaction]

# Problem statement   
Credit card fraud is a major challenge for financial institutions. Fraudulent transactions can cause significant financial losses and damage customer trust.This project aims to develop a machine learning–based fraud detection system that analyzes transaction data and predicts whether a transaction is legitimate or fraudulent. 

# Objective 
1. Build a Machine Learning model that can accurately detect fraudulent transactions and ligitimate transactions. 
2. Evaluate model performance. 
3. Enable real-time prediction.  
4. Develop an interactive dashboard using Streamlit. 
5. Deploy the model as an API using FastAPI.

# Challenges 
1. Highly imbalanced dataset:  
Fraudulent transactions represent only 0.172% of all transactions, making it difficult for models to learn fraud patterns effectively. 

2. Cost of False Negatives (FN) :
If a fraud transaction is predicted as normal, the bank loses money. 

3. Cost of False Positives (FP) :
If a genuine transaction is predicted as fraud, the customer may face card blocking. 

4. Real time detection requirement: 
Fraud detection systems must work quickly and accurately to prevent financial losses. 

# Evaluation  
# Metric 
-Precision [Measures how many predicted fraud transactions are actually fraud] 
-Recall [Measures how many actual fraud transactions are correctly detected] 
-F1 score [Harmonic mean of Precision and Recall]
-ROC AUC Score [Measures the model's ability to distinguish between fraud and normal transactions]

# Deployment procedure 
1. Create virtual environment 
- python -m venv venv 
-venv\Scripts\activate 
2. Install dependencies 
-pip install -r requirements.txt 
3. Run the streamlit dashboard 
-streamlit run streamlit_dashboard.py 
4.Run the FastAPI server 
-uvicorn main:app --reload