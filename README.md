# Classificação de Uso e Cobertura do Solo

## Classificação Supervisionada de Imagens de Satélite para Análise de Detecção de Mudanças Ambientais

Este projeto aborda a classificação supervisionada de imagens de satélite para mapear o uso e a cobertura do solo, com foco na detecção de mudanças ambientais ao longo do tempo. Serão exploradas técnicas de aprendizado de máquina e processamento de imagens para identificar diferentes classes de cobertura do solo e analisar suas transformações.

## Objetivos

*   Aplicar algoritmos de classificação supervisionada (e.g., Random Forest, Support Vector Machine) em imagens de satélite.
*   Desenvolver um fluxo de trabalho para mapear o uso e a cobertura do solo.
*   Realizar análise de detecção de mudanças para identificar transformações na paisagem.
*   Avaliar a acurácia dos mapas de classificação gerados.

## Metodologia

1.  **Coleta de Dados**: Aquisição de imagens de satélite (e.g., Sentinel-2, Landsat) para diferentes períodos de tempo.
2.  **Pré-processamento**: Correção atmosférica, recorte da área de estudo e empilhamento de bandas.
3.  **Coleta de Amostras de Treinamento**: Digitalização de polígonos de treinamento para as classes de interesse (e.g., floresta, água, agricultura, área urbana).
4.  **Classificação Supervisionada**: Aplicação de algoritmos de aprendizado de máquina para classificar os pixels da imagem nas classes definidas.
5.  **Pós-processamento**: Filtragem, remoção de ruídos e suavização dos mapas classificados.
6.  **Detecção de Mudanças**: Comparação de mapas de uso e cobertura do solo de diferentes datas para identificar áreas de mudança.
7.  **Avaliação de Acurácia**: Cálculo de matrizes de confusão e índices de acurácia (e.g., Kappa, acurácia global).

## Tecnologias Utilizadas

*   **Python**: Linguagem de programação principal.
*   **Bibliotecas Python**: `scikit-learn` para algoritmos de aprendizado de máquina, `rasterio` e `gdal` para manipulação de dados raster, `numpy` para operações numéricas, `matplotlib` e `geopandas` para visualização e manipulação de dados geoespaciais.
*   **Software SIG**: QGIS ou ArcGIS para visualização e validação dos resultados.

## Como Usar

1.  **Configuração do Ambiente**: Certifique-se de ter o Python instalado e as bibliotecas necessárias instaladas:
    ```bash
    pip install scikit-learn rasterio gdal numpy matplotlib geopandas
    ```
2.  **Dados de Exemplo**: Obtenha imagens de satélite e crie amostras de treinamento para sua área de estudo.
3.  **Execução do Script Python**: O script (`lulc_classification.py`) conterá o código para realizar a classificação. Adapte-o com seus próprios dados e classes.

## Exemplo de Código (lulc_classification.py)

```python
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
```

## Contribuições

Sinta-se à vontade para contribuir com melhorias, correções de bugs ou novas funcionalidades. Por favor, abra uma *issue* ou envie um *pull request*.

## Licença

Este projeto está licenciado sob a Licença MIT. Veja o arquivo `LICENSE` para mais detalhes.
