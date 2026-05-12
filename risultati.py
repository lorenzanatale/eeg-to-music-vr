import pandas as pd
import torch
from sklearn.metrics import classification_report

from trainmodel import model, y_test, y_pred

# 1. Genera il report come dizionario
report_dict = classification_report(y_test, y_pred,
                                    target_names=['Negativo/Neutro', 'Positivo'],
                                    output_dict=True)

# 2. Trasformalo in una tabella (DataFrame)
df_report = pd.DataFrame(report_dict).transpose()

# 3. Salva il file CSV nella cartella del progetto
df_report.to_csv('risultati_finali_valenza.csv', index=True)

# 4. Salva anche il modello fisico (fondamentale!)
torch.save(model.state_dict(), 'modello_emozioni.pth')

print("\n[OK] Risultati salvati in 'risultati_finali_valenza.csv'")
print("[OK] Modello salvato come 'modello_emozioni.pth'")