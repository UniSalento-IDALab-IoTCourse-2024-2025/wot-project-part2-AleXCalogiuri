import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.utils import resample
from joblib import dump, load
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
# Caricamento dati
df = pd.read_csv("data//merged_dataset_semicolon.csv", delimiter=';')

# Conversione dei valori
numerical_cols = [
    'acc_x_above_suspension', 'acc_y_above_suspension',
    'gyro_x_above_suspension', 'gyro_y_above_suspension', 'gyro_z_above_suspension',
    'unpaved_road', 'good_road_right', 'bad_road_right'
]

for col in numerical_cols:
    df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
    df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(inplace=True)

# Creazione target multiclass
df['road_condition'] = df['bad_road_right'] * 2 + df['unpaved_road']

# Classi finali: 0 (Good&Paved), 1 (Good&Unpaved), 2 (Bad&Paved), 3 (Bad&Unpaved)
features = ['acc_x_above_suspension', 'acc_y_above_suspension',
    'gyro_x_above_suspension', 'gyro_y_above_suspension', 'gyro_z_above_suspension',
            'mag_x_above_suspension','mag_y_above_suspension', 'mag_z_above_suspension',]
df_comb = df[features + ['road_condition']]

# Bilanciamento classi
df_list = []
for label in df_comb['road_condition'].unique():
    subset = df_comb[df_comb['road_condition'] == label]
    df_list.append(resample(subset, replace=True, n_samples=df_comb['road_condition'].value_counts().max(), random_state=42))
df_balanced = pd.concat(df_list)

X = df_balanced[features]
y = df_balanced['road_condition']

# Usa SOLO dati originali (non bilanciati) per il test
X_original = df[features]
y_original = df['road_condition']

# Split su dati NON duplicati
X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
    X_original, y_original, test_size=0.3, random_state=123, stratify=y_original
)

# Split e classificazione
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_orig, y_train_orig)
# Testa su dati originali mai visti
y_pred_clean = model.predict(X_test_orig)
print(f"Accuracy su test pulito: {accuracy_score(y_test_orig, y_pred_clean):.4f}")
# Valutazione
y_pred = model.predict(X_test)

labels = ["Good & Paved", "Good & Unpaved", "Bad & Paved", "Bad & Unpaved"]
# 1. Accuracy con più decimali
from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy dettagliata: {acc:.6f}")  # Mostra 6 decimali

# 2. Classification report con più decimali
print("\n--- Report con 4 decimali ---")
print(classification_report(y_test, y_pred, target_names=labels, digits=4))

# 3. Conta errori manualmente dalla confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
errori_totali = cm.sum() - cm.diagonal().sum()
print(f"\nErrori totali: {errori_totali}")
print(f"Campioni test: {len(y_test)}")
print(f"Accuracy calcolata: {(len(y_test) - errori_totali) / len(y_test):.6f}")
print(classification_report(y_test, y_pred, target_names=labels))

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=labels, xticks_rotation=45)
plt.title("Classificazione Strada (4 classi)")
plt.tight_layout()
plt.show()


# SERIALIZZAZIONE - Aggiungi questa sezione alla fine
print("\nSalvataggio del modello multiclasse...")

# Serializzazione del modello multiclasse
dump(model, 'model_multiclass_road_condition.pkl')
print("Modello multiclasse salvato come 'model_multiclass_road_condition.pkl'")

# Salva anche le informazioni del modello per riferimento futuro
model_info = {
    'features': features,
    'target': 'road_condition',
    'class_labels': labels,
    'class_mapping': {
        0: "Good & Paved",
        1: "Good & Unpaved",
        2: "Bad & Paved",
        3: "Bad & Unpaved"
    }
}
dump(model_info, 'model_multiclass_info.pkl')
print("Informazioni del modello salvate come 'model_multiclass_info.pkl'")

print("Serializzazione completata!")