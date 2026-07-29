Model Evaluation Dashboard

This project is a Streamlit dashboard for comparing the performance of machine learning models in sentiment analysis.

The project uses three machine learning models:

Naive Bayes

Support Vector Machine (SVM)

Logistic Regression

The dashboard calculates and displays:

Accuracy

Precision

Recall

F1-score

The dashboard also includes:

Model comparison table

Metrics comparison chart

Model selection dropdown

Detailed metrics for the selected model

Confusion matrix

CSV results download

User text sentiment prediction

Technologies Used

Python

Streamlit

Pandas

Scikit-learn

NLTK

Matplotlib

How to Run

Install the required libraries:

pip install streamlit pandas scikit-learn nltk matplotlib joblib

Run the application:

python -m streamlit run app.py

After running the command, open the Local URL shown in the terminal.

Project Files

app.py

dataset.csv

model_results.csv

README.md

The project helps compare different machine learning models and understand their performance using common evaluation metrics.
