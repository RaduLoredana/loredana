import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

from features import extract_features

def main():
    print("1. Se încarcă setul de date...")
    df = pd.read_csv('data/products.csv')
    
    # Curățăm numele coloanelor și eliminăm rândurile cu valori lipsă
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=['Product Title', 'Category Label'])
    df['Category Label'] = df['Category Label'].astype(str).str.strip()

    print("2. Se extrag caracteristicile (Feature Engineering)...")
    df_processed = extract_features(df)

    num_cols = ['char_count', 'word_count', 'has_numbers', 'special_chars_count', 'upper_words_count', 'max_word_len']
    feature_cols = ['clean_title'] + num_cols

    X = df_processed[feature_cols]
    y = df_processed['Category Label']

    # Împărțire Train / Test (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Construirea Pipeline-ului complet (Text + Caracteristici numerice + Clasificator)
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=25000), 'clean_title'),
            ('num', StandardScaler(), num_cols)
        ]
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', LinearSVC(random_state=42, max_iter=2000))
    ])

    print("3. Se antrenează modelul LinearSVC...")
    pipeline.fit(X_train, y_train)

    print("4. Evaluare pe setul de test:")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>>> Acuratețe totală: {acc:.4f} ({acc*100:.2f}%) <<<\n")
    print(classification_report(y_test, y_pred))

    # Salvarea modelului
    os.makedirs('models', exist_ok=True)
    model_path = 'models/product_classifier.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f"5. Modelul a fost salvat cu succes în '{model_path}'!")


main()