
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re
import html
from pathlib import Path
from lime.lime_text import LimeTextExplainer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Explainable Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "models/sentiment_model.joblib"
    )


model = load_model()

class_names = ["Negative", "Positive"]


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("Project Information")

st.sidebar.markdown("""
**Module:** IT4122 - Data Science

**Project No:** 08

**Topic:** LIME for Text

**Model:** Logistic Regression

**Dataset:** IMDb Movie Reviews

**Cleaned Reviews:** 49,578
""")

st.sidebar.divider()

st.sidebar.subheader("Model Performance")

st.sidebar.metric("Accuracy", "90.60%")
st.sidebar.metric("F1-Score", "90.71%")
st.sidebar.metric("ROC-AUC", "96.89%")

st.sidebar.divider()

num_features = st.sidebar.slider(
    "Number of explanation words",
    min_value=5,
    max_value=20,
    value=10
)

num_samples = st.sidebar.selectbox(
    "LIME perturbation samples",
    [1000, 2000, 5000],
    index=0
)


# ==========================================
# 5. MAIN PAGE
# ==========================================

st.title("🎬 Explainable Movie Review Sentiment Analysis")

st.markdown("""
Predict the sentiment of a movie review and understand
why the machine learning model made its prediction
using **LIME Explainable AI**.
""")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "Sentiment Analyzer",
    "Model Performance",
    "About Project"
])


# ==========================================
# 6. SENTIMENT ANALYZER
# ==========================================

with tab1:

    examples = {
        "Custom Review": "",
        "Positive Example": (
            "This movie was absolutely wonderful. "
            "The acting was excellent and the story "
            "was amazing. I really enjoyed it."
        ),
        "Negative Example": (
            "This movie was terrible and boring. "
            "The acting was awful and the story "
            "was a complete waste of time."
        ),
        "Mixed Example": (
            "The acting was excellent and the visuals "
            "were beautiful, but the story was boring "
            "and the ending was disappointing."
        )
    }

    selected_example = st.selectbox(
        "Select an example or enter your own review",
        list(examples.keys())
    )

    review = st.text_area(
        "Enter your movie review",
        value=examples[selected_example],
        height=180,
        key=f"review_{selected_example}",
        placeholder="Type your movie review here..."
    )

    analyze = st.button(
        "Analyze Review and Explain",
        type="primary",
        use_container_width=True
    )

    if analyze:

        cleaned_review = clean_text(review)

        if not cleaned_review:

            st.warning("Please enter a valid movie review.")

        elif not re.search(r"\w", cleaned_review):

            st.warning("Please enter a review containing words.")

        else:

            with st.spinner(
                "Analyzing sentiment and generating explanation..."
            ):

                prediction = int(
                    model.predict([cleaned_review])[0]
                )

                probabilities = model.predict_proba(
                    [cleaned_review]
                )[0]

                st.subheader("Prediction Results")

                if prediction == 1:
                    st.success("Predicted Sentiment: POSITIVE")
                else:
                    st.error("Predicted Sentiment: NEGATIVE")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Predicted Class",
                    class_names[prediction]
                )

                col2.metric(
                    "Positive Probability",
                    f"{probabilities[1] * 100:.2f}%"
                )

                col3.metric(
                    "Negative Probability",
                    f"{probabilities[0] * 100:.2f}%"
                )

                probability_df = pd.DataFrame({
                    "Sentiment": class_names,
                    "Probability": probabilities
                })

                st.bar_chart(
                    probability_df.set_index("Sentiment")
                )

                st.divider()

                # Generate LIME explanation

                explainer = LimeTextExplainer(
                    class_names=class_names,
                    random_state=42
                )

                explanation = explainer.explain_instance(
                    cleaned_review,
                    model.predict_proba,
                    labels=[prediction],
                    num_features=num_features,
                    num_samples=num_samples
                )

                st.subheader("LIME Explanation")

                st.write(
                    "The following words support or oppose "
                    "the predicted sentiment."
                )

                components.html(
                    explanation.as_html(
                        labels=[prediction]
                    ),
                    height=550,
                    scrolling=True
                )

                # Word contribution chart

                contributions = pd.DataFrame(
                    explanation.as_list(label=prediction),
                    columns=["Word", "Contribution"]
                )

                contributions = contributions.sort_values(
                    "Contribution"
                )

                colors = [
                    "green" if value > 0 else "red"
                    for value in contributions["Contribution"]
                ]

                fig, ax = plt.subplots(figsize=(10, 5))

                ax.barh(
                    contributions["Word"],
                    contributions["Contribution"],
                    color=colors
                )

                ax.axvline(0, color="black")

                ax.set_title(
                    f"Word Contributions to "
                    f"{class_names[prediction]} Prediction"
                )

                ax.set_xlabel("LIME Contribution Weight")

                fig.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Green bars support the predicted class. "
                    "Red bars oppose the predicted class."
                )

                st.subheader("Word Contribution Table")

                st.dataframe(
                    contributions,
                    use_container_width=True
                )

                st.metric(
                    "LIME Local Fidelity",
                    f"{explanation.score:.4f}"
                )

                st.download_button(
                    label="Download LIME Explanation",
                    data=explanation.as_html(
                        labels=[prediction]
                    ),
                    file_name="lime_explanation.html",
                    mime="text/html"
                )

                st.info(
                    "LIME provides an approximate local "
                    "explanation. Prediction probabilities "
                    "do not guarantee correctness."
                )


# ==========================================
# 7. MODEL PERFORMANCE PAGE
# ==========================================

with tab2:

    st.header("Model Evaluation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "90.60%")
    col2.metric("Precision", "89.98%")
    col3.metric("Recall", "91.46%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1-Score", "90.71%")
    col5.metric("ROC-AUC", "96.89%")
    col6.metric("Test Reviews", "9,916")

    st.subheader("Cross-Validation Model Comparison")

    cv_path = (
        BASE_DIR /
        "results/metrics/cross_validation_results.csv"
    )

    if cv_path.exists():

        cv_results = pd.read_csv(cv_path)

        st.dataframe(
            cv_results.round(4),
            use_container_width=True
        )

    figure_files = [
        ("Model Comparison", "model_comparison.png"),
        ("Confusion Matrix", "confusion_matrix.png"),
        ("ROC Curve", "roc_curve.png"),
        ("Sentiment Distribution", "sentiment_distribution.png"),
        ("Error Categories", "error_categories.png")
    ]

    for title, filename in figure_files:

        image_path = (
            BASE_DIR / "results/figures" / filename
        )

        if image_path.exists():

            st.subheader(title)

            st.image(
                str(image_path),
                use_container_width=True
            )


# ==========================================
# 8. ABOUT PROJECT PAGE
# ==========================================

with tab3:

    st.header("About the Project")

    st.markdown("""
### Research Question

How can LIME explain why a machine learning
sentiment classification model labels a movie
review as positive or negative?

### Project Objectives

- Develop a sentiment classification model.
- Compare baseline and improved models.
- Evaluate using cross-validation and test data.
- Explain predictions using LIME.
- Investigate incorrect predictions.
- Deploy an interactive web application.

### Dataset

The IMDb Dataset of 50K Movie Reviews was used.

After preprocessing, 49,578 reviews remained.

### Machine Learning Method

- TF-IDF feature extraction
- Unigrams and bigrams
- Logistic Regression
- Hyperparameter tuning with GridSearchCV
- Five-fold cross-validation
- Held-out test evaluation

### What is LIME?

LIME stands for Local Interpretable
Model-agnostic Explanations.

It generates modified versions of a review and
fits a simplified local model to identify words
that influence the prediction.

### Limitations

- Difficulty understanding sarcasm and irony.
- Difficulty interpreting complex negation.
- Mixed-sentiment reviews may be misclassified.
- LIME explanations are local approximations.
- The model was trained on English movie reviews.

### Privacy

This application does not intentionally store
user-entered reviews.

### Future Improvements

- Contextual language models.
- Improved negation handling.
- Explanation stability testing.
- Monitoring performance on new labelled reviews.
""")

    st.markdown(
        "[Dataset Source - Kaggle]"
        "(https://www.kaggle.com/datasets/"
        "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)"
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "IT4122 Data Science | Individual Project 08 | "
    "Explainable Sentiment Analysis Using LIME"
)
