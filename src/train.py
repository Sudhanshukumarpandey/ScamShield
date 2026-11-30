import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


SEED = 42


def make_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer used by the original SMS model."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def make_logistic_regression() -> LogisticRegression:
    """Create the original balanced Logistic Regression classifier."""
    return LogisticRegression(
        solver="liblinear", C=10.0, class_weight="balanced", random_state=SEED
    )

def run_training_pipeline():
    # Setup paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, "data", "processed", "train_messages.csv")
    test_path = os.path.join(base_dir, "data", "processed", "test_messages.csv")
    if not os.path.isfile(train_path) or not os.path.isfile(test_path):
        train_path = os.path.join(base_dir, "data", "processed", "train.csv")
        test_path = os.path.join(base_dir, "data", "processed", "test.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    print("--- ScamShield Model Training Pipeline ---")
    print("Loading preprocessed training and testing data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Fill any empty values
    train_df['processed_message'] = train_df['processed_message'].fillna("")
    test_df['processed_message'] = test_df['processed_message'].fillna("")
    
    X_train_raw = train_df['processed_message']
    y_train = train_df['label_encoded']
    X_test_raw = test_df['processed_message']
    y_test = test_df['label_encoded']
    
    print("\nExtracting features via TF-IDF...")
    vectorizer = make_vectorizer()
    
    # Fit vectorizer only on training set
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    # Save vectorizer
    vectorizer_save_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_save_path)
    print(f"Saved TF-IDF Vectorizer to: {vectorizer_save_path}")
    
    # Models to compare
    models = {
        "Multinomial Naive Bayes (alpha=0.1)": MultinomialNB(alpha=0.1),
        "Logistic Regression (balanced, C=10.0)": make_logistic_regression(),
        "Linear SVM (C=1.0)": LinearSVC(C=1.0, random_state=SEED, dual=False)
    }
    
    results = []
    
    print("\nTraining and evaluating models on the test split...")
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Classifier": clf
        })
        
    # Render Comparison Table
    results_df = pd.DataFrame(results)
    print("\n========================================================")
    print("             ML MODEL COMPARISON TABLE")
    print("========================================================")
    print(results_df[["Model", "Accuracy", "Precision", "Recall", "F1-Score"]].to_string(index=False))
    print("========================================================\n")
    
    # Selected Model Strategy
    # We select Logistic Regression (balanced, C=10.0) as the champion.
    # While Multinomial NB has a slightly higher F1-score (93.28% vs 91.60%), Naive Bayes
    # does not yield calibrated probabilities (probabilities cluster extremely close to 0 or 1).
    # Logistic Regression outputs smooth, well-calibrated probabilities which are essential 
    # to combine with rule-based heuristics in the Risk Engine.
    
    champion_name = "Logistic Regression (balanced, C=10.0)"
    champion_clf = models[champion_name]
    champion_metrics = results_df.loc[results_df["Model"].eq(champion_name)].iloc[0]
    
    print(f"Selection Choice: {champion_name}")
    print("Rationale: Provides continuous class estimates and readable coefficients.")
    print(f"Test recall = {champion_metrics['Recall']:.2%}, precision = {champion_metrics['Precision']:.2%}.\n")
    
    # Save the champion model
    model_save_path = os.path.join(models_dir, "scam_model.pkl")
    joblib.dump(champion_clf, model_save_path)
    print(f"Saved Selected Model to: {model_save_path}")
    print("Training Pipeline execution completed successfully.")

if __name__ == "__main__":
    run_training_pipeline()
