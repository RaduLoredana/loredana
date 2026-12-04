

import pickle
import pandas as pd
from features import extract_features

def main():
    model_path = 'models/product_classifier.pkl'
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print(f"Eroare: Nu am găsit fișierul '{model_path}'. Rulează mai întâi 'python train_model.py'!")
        return

    print("=" * 55)
    print(" SISTEM DE PREDICȚIE A CATEGORIEI PRODUSULUI")
    print("=" * 55)
    print("Introdu titlul unui produs pentru a afla categoria.")
    print("Scrie 'exit' pentru a închide programul.\n")

    while True:
        user_input = input("Titlu produs: ").strip()
        
        if user_input.lower() == 'exit':
            print("Program închis. La revedere!")
            break
            
        if not user_input:
            print("Te rog introdu un titlu valid.\n")
            continue

        # Transformăm textul introdus într-un DataFrame și aplicăm extract_features
        input_df = pd.DataFrame({'Product Title': [user_input]})
        processed_df = extract_features(input_df)

        # Prezicem categoria
        prediction = model.predict(processed_df)[0]
        print(f"-> Categoria prezisă: [{prediction}]\n")

if __name__ == "_main_":
    main()
