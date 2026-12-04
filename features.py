import re
import pandas as pd

def extract_features(df):

    df = df.copy()
    titles = df['Product Title'].astype(str)
    
    # Numărul de caractere și cuvinte
    df['char_count'] = titles.apply(len)
    df['word_count'] = titles.apply(lambda x: len(x.split()))
    
    # Prezența numerelor și a caracterelor speciale
    df['has_numbers'] = titles.apply(lambda x: int(bool(re.search(r'\d', x))))
    df['special_chars_count'] = titles.apply(lambda x: len(re.findall(r'[^a-zA-Z0-9\s]', x)))
    
    # Numărul de cuvinte scrise integral cu MAJUSCULE (ex: USB, LED, TV)
    df['upper_words_count'] = titles.apply(lambda x: sum(1 for w in x.split() if w.isupper() and len(w) > 1))
    
    # Lungimea celui mai lung cuvânt
    df['max_word_len'] = titles.apply(lambda x: max([len(w) for w in x.split()] + [0]))
    
    # Versiunea curățată a textului pentru TF-IDF
    df['clean_title'] = titles.str.lower().str.strip()
    
    return df