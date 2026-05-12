import matplotlib.pyplot as plt

# I tuoi dati reali estratti dal terminale
epoche = [5, 10, 15, 20, 25, 30, 35, 40]
loss_values = [0.5932, 0.5600, 0.5386, 0.5168, 0.4885, 0.4591, 0.4201, 0.3763]

plt.figure(figsize=(10, 6))
plt.plot(epoche, loss_values, marker='o', linestyle='-', color='b', linewidth=2, label='Training Loss')

# Personalizzazione del grafico per la tesi
plt.title('Andamento della Funzione di Perdita (Loss) durante il Training', fontsize=14)
plt.xlabel('Epoca', fontsize=12)
plt.ylabel('Valore della Loss', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

# Salvataggio dell'immagine
plt.savefig('grafico_loss_tesi.png')
plt.show()

print("Grafico salvato come 'grafico_loss_tesi.png'!")