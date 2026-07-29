import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ---------------------------------------
# PAGE SETTINGS
# ---------------------------------------

st.set_page_config(
    page_title="Model Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Model Evaluation Dashboard")

st.write(
    "This dashboard compares Naive Bayes, "
    "SVM, and Logistic Regression models "
    "for sentiment analysis."
)


# ---------------------------------------
# DOWNLOAD NLTK DATA
# ---------------------------------------

nltk.download(
    "stopwords",
    quiet=True
)

nltk.download(
    "wordnet",
    quiet=True
)

nltk.download(
    "omw-1.4",
    quiet=True
)


# ---------------------------------------
# CREATE DATASET
# ---------------------------------------

positive_reviews = [
    "This product is amazing and works perfectly",
    "I really love this product",
    "The quality is excellent",
    "This is the best product I have used",
    "I am very happy with my purchase",
    "The service was fast and helpful",
    "The product exceeded my expectations",
    "Everything was perfect and enjoyable",
    "I highly recommend this product",
    "The experience was wonderful",
    "The product is reliable and useful",
    "I am satisfied with the quality",
    "The delivery was quick and smooth",
    "This item is worth the money",
    "The customer service was excellent",
    "I had a great experience",
    "The design is beautiful and attractive",
    "This product is easy to use",
    "The performance is impressive",
    "I will definitely buy this again"
]

negative_reviews = [
    "This product is terrible and does not work",
    "I really hate this product",
    "The quality is very poor",
    "This is the worst product I have used",
    "I am disappointed with my purchase",
    "The service was slow and unhelpful",
    "The product did not meet my expectations",
    "Everything was frustrating and disappointing",
    "I do not recommend this product",
    "The experience was horrible",
    "The product is unreliable and useless",
    "I am unhappy with the quality",
    "The delivery was very late",
    "This item is not worth the money",
    "The customer service was terrible",
    "I had a very bad experience",
    "The design is unattractive",
    "This product is difficult to use",
    "The performance is disappointing",
    "I will never buy this again"
]

texts = []
labels = []

for i in range(100):

    review = positive_reviews[
        i % len(positive_reviews)
    ]

    texts.append(
        f"{review}. Positive review {i + 1}"
    )

    labels.append(
        "Positive"
    )


for i in range(100):

    review = negative_reviews[
        i % len(negative_reviews)
    ]

    texts.append(
        f"{review}. Negative review {i + 1}"
    )

    labels.append(
        "Negative"
    )


data = pd.DataFrame(
    {
        "text": texts,
        "label": labels
    }
)


# Save dataset

data.to_csv(
    "dataset.csv",
    index=False
)


# ---------------------------------------
# TEXT PREPROCESSING
# ---------------------------------------

stop_words = set(
    stopwords.words("english")
)

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z\s]",
        "",
        text
    )

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_word = (
                lemmatizer.lemmatize(
                    word
                )
            )

            cleaned_words.append(
                cleaned_word
            )

    return " ".join(
        cleaned_words
    )


data["cleaned_text"] = (
    data["text"]
    .apply(preprocess_text)
)


# ---------------------------------------
# TRAIN AND TEST DATA
# ---------------------------------------

X = data["cleaned_text"]

y = data["label"]


X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)


# ---------------------------------------
# TF-IDF VECTORIZATION
# ---------------------------------------

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000
)


X_train_tfidf = (
    vectorizer.fit_transform(
        X_train
    )
)


X_test_tfidf = (
    vectorizer.transform(
        X_test
    )
)


# ---------------------------------------
# MACHINE LEARNING MODELS
# ---------------------------------------

models = {

    "Naive Bayes":
    MultinomialNB(),

    "SVM":
    LinearSVC(),

    "Logistic Regression":
    LogisticRegression(
        max_iter=1000
    )

}


# ---------------------------------------
# TRAIN AND EVALUATE MODELS
# ---------------------------------------

results = []

predictions_dict = {}


for name, model in models.items():

    model.fit(
        X_train_tfidf,
        y_train
    )

    predictions = model.predict(
        X_test_tfidf
    )

    predictions_dict[name] = (
        predictions
    )


    accuracy = accuracy_score(
        y_test,
        predictions
    )


    precision = precision_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )


    recall = recall_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )


    results.append(
        {
            "Model": name,

            "Accuracy": round(
                accuracy * 100,
                2
            ),

            "Precision": round(
                precision * 100,
                2
            ),

            "Recall": round(
                recall * 100,
                2
            ),

            "F1-score": round(
                f1 * 100,
                2
            )
        }
    )


# ---------------------------------------
# CREATE RESULTS TABLE
# ---------------------------------------

results_df = pd.DataFrame(
    results
)


# Save results

results_df.to_csv(
    "model_results.csv",
    index=False
)


# ---------------------------------------
# MODEL COMPARISON TABLE
# ---------------------------------------

st.header(
    "Model Comparison Table"
)


st.dataframe(
    results_df,
    width="stretch"
)


# ---------------------------------------
# METRICS COMPARISON GRAPH
# ---------------------------------------

st.header(
    "Metrics Comparison"
)


chart_data = (
    results_df
    .set_index("Model")
)


st.bar_chart(
    chart_data[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ]
    ]
)


# ---------------------------------------
# MODEL SELECTION
# ---------------------------------------

st.header(
    "Selected Model Details"
)


selected_model = st.selectbox(
    "Select a model:",
    results_df["Model"]
)


selected_data = (
    results_df[
        results_df["Model"]
        == selected_model
    ]
    .iloc[0]
)


col1, col2, col3, col4 = (
    st.columns(4)
)


col1.metric(
    "Accuracy",
    f"{selected_data['Accuracy']}%"
)


col2.metric(
    "Precision",
    f"{selected_data['Precision']}%"
)


col3.metric(
    "Recall",
    f"{selected_data['Recall']}%"
)


col4.metric(
    "F1-score",
    f"{selected_data['F1-score']}%"
)


# ---------------------------------------
# SELECTED MODEL GRAPH
# ---------------------------------------

st.subheader(
    f"Metrics for {selected_model}"
)


metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]


metric_values = [

    selected_data["Accuracy"],

    selected_data["Precision"],

    selected_data["Recall"],

    selected_data["F1-score"]

]


figure, axis = plt.subplots()


axis.bar(
    metric_names,
    metric_values
)


axis.set_ylabel(
    "Score (%)"
)


axis.set_ylim(
    0,
    100
)


axis.set_title(
    selected_model
)


plt.xticks(
    rotation=15
)


st.pyplot(
    figure
)


# ---------------------------------------
# CONFUSION MATRIX
# ---------------------------------------

st.header(
    "Confusion Matrix"
)


matrix = confusion_matrix(

    y_test,

    predictions_dict[
        selected_model
    ],

    labels=[
        "Negative",
        "Positive"
    ]

)


figure2, axis2 = plt.subplots()


display = ConfusionMatrixDisplay(

    confusion_matrix=matrix,

    display_labels=[
        "Negative",
        "Positive"
    ]

)


display.plot(
    ax=axis2
)


axis2.set_title(
    f"Confusion Matrix - "
    f"{selected_model}"
)


st.pyplot(
    figure2
)


# ---------------------------------------
# DOWNLOAD RESULTS
# ---------------------------------------

st.header(
    "Download Results"
)


csv_data = (
    results_df
    .to_csv(index=False)
    .encode("utf-8")
)


st.download_button(

    label="Download Results as CSV",

    data=csv_data,

    file_name=(
        "model_results.csv"
    ),

    mime="text/csv"

)


# ---------------------------------------
# USER TEXT PREDICTION
# ---------------------------------------

st.header(
    "Test Your Own Text"
)


user_text = st.text_area(
    "Enter a review:"
)


if st.button(
    "Predict Sentiment"
):

    if user_text.strip():

        cleaned_text = (
            preprocess_text(
                user_text
            )
        )


        text_vector = (
            vectorizer.transform(
                [cleaned_text]
            )
        )


        prediction = (
            models[
                selected_model
            ]
            .predict(
                text_vector
            )[0]
        )


        st.success(
            f"Prediction: "
            f"{prediction}"
        )


    else:

        st.warning(
            "Please enter some text."
        )