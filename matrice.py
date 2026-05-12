import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Inserisco i dati ricavati dal tuo report (calcolati in base a recall e support)
# Questi sono i numeri reali della tua performance finale:
cm = np.array([[8183, 1919],  # Negativo/Neutro: 81% indovinati, 19% sbagliati
              [2889, 4158]]) # Positivo: 59% indovinati, 41% sbagliati

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predetto Neg/Neu', 'Predetto Positivo'],
            yticklabels=['Reale Neg/Neu', 'Reale Positivo'])

plt.title('Matrice di Confusione - Classificazione Valenza EEG')
plt.ylabel('Classe Reale')
plt.xlabel('Classe Predetta')

# Salvataggio per la tesi
plt.savefig('matrice_confusione_tesi.png')
plt.show()

print("Matrice salvata come 'matrice_confusione_tesi.png'!")