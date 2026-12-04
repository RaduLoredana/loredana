# Predicția Categoriei Produsului pe Baza Titlului

Acest proiect folosește Machine Learning și procesarea limbajului natural (NLP) pentru a clasifica automat produsele pe baza titlului lor.

## Structura Proiectului
* data/products.csv - Setul de date cu produse și categorii.
* notebooks/analysis_and_modeling.ipynb - Analiza exploratorie (EDA), curățarea datelor, ingineria caracteristicilor și compararea algoritmilor.
* models/product_classifier.pkl - Modelul final antrenat și salvat.
* features.py - Modulul pentru extragerea caracteristicilor din text.
* train_model.py - Scriptul pentru antrenarea și salvarea modelului.
* predict_category.py - Script interactiv pentru testarea predicțiilor.
* requirements.txt - Librăriile necesare.

## Instalare și Rulare

1. Instalează dependențele:
   pip install -r requirements.txt

2. Antrenează modelul:
   python train_model.py

3. Testează predicțiile interactiv:
   python predict_category.py

## Rezultate
Am comparat algoritmii Multinomial Naive Bayes, Logistic Regression și LinearSVC. Cel mai bun model a fost *LinearSVC* combinat cu *TF-IDF* și caracteristici extrase din titlu, obținând o acuratețe de *96%*.