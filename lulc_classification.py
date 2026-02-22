import rasterio
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# Este é um exemplo simplificado. Em um projeto real, você carregaria imagens de satélite
# e vetores de treinamento (shapefiles) para as classes de uso e cobertura do solo.

# 1. Simular dados de imagem de satélite (ex: 3 bandas)
# Em um cenário real, você usaria rasterio.open("path/to/image.tif")
# Para este exemplo, criamos um array numpy simulando uma imagem.
image_height, image_width = 100, 100
num_bands = 3
simulated_image = np.random.rand(num_bands, image_height, image_width) * 255
simulated_image = simulated_image.astype(np.uint8)

# 2. Simular dados de treinamento (pixels e suas classes)
# Em um cenário real, você extrairia pixels de regiões de treinamento definidas por shapefiles.
# Aqui, criamos dados aleatórios para 4 classes.
num_samples = 500
num_classes = 4

X = np.random.rand(num_samples, num_bands) * 255 # Features (valores de pixel das bandas)
y = np.random.randint(0, num_classes, num_samples) # Labels (classes de 0 a 3)

# 3. Dividir dados em treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Treinar um classificador Random Forest
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# 5. Fazer previsões nos dados de teste
y_pred = classifier.predict(X_test)

# 6. Avaliar o classificador
print(f"Acurácia: {accuracy_score(y_test, y_pred):.2f}")
print("Matriz de Confusão:\n", confusion_matrix(y_test, y_pred))

# 7. Classificar a imagem inteira (simulada)
# Redimensionar a imagem para um formato de features (pixels x bandas)
image_reshaped = simulated_image.transpose(1, 2, 0).reshape(-1, num_bands)
classified_image_flat = classifier.predict(image_reshaped)
classified_image = classified_image_flat.reshape(image_height, image_width)

# 8. Visualizar o resultado da classificação
plt.figure(figsize=(8, 8))
plt.imshow(classified_image, cmap="tab10") # Usar um colormap discreto para classes
plt.title("Mapa de Classificação de Uso e Cobertura do Solo (Simulado)")
plt.colorbar(ticks=range(num_classes), label="Classe")
plt.savefig("lulc_classification_map.png")
plt.show()

print("Classificação concluída e mapa salvo como 'lulc_classification_map.png'")
