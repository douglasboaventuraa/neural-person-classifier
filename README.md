# Project 1 - Person Classification with Neural Network

## Description

This project uses TensorFlow.js to create and train a simple neural network that classifies people into categories (premium, medium, basic) based on normalized age, favorite color (blue, red, green), and location (São Paulo, Rio, Curitiba).

The model is trained with example data and makes predictions for new test data.

## How It Works

### Input Data
- **Normalized age**: Value between 0 and 1 (e.g., 0.5 for 25 years)
- **Color**: One-hot encoded (blue: [1,0,0], red: [0,1,0], green: [0,0,1])
- **Location**: One-hot encoded (São Paulo: [1,0,0], Rio: [0,1,0], Curitiba: [0,0,1])

### Neural Network Model
- Input layer: 7 neurons (age + 3 colors + 3 locations)
- Hidden layer: 80 neurons with ReLU activation
- Output layer: 3 neurons with softmax activation (probabilities for the 3 categories)

### Training
- Optimizer: Adam
- Loss function: Categorical Crossentropy
- Metrics: Accuracy
- Epochs: 100

## How to Run

1. Install dependencies:
   ```bash
   npm install
   ```

2. Run the project:
   ```bash
   npm start
   ```

The script will train the model and make a prediction for a test person, displaying the probabilities in the console.

## Dependencies

- @tensorflow/tfjs: ^4.22.0

# Projeto 1 - Classificação de Pessoas com Rede Neural

## Descrição

Este projeto utiliza TensorFlow.js para criar e treinar uma rede neural simples que classifica pessoas em categorias (premium, medium, basic) com base em idade normalizada, cor favorita (azul, vermelho, verde) e localização (São Paulo, Rio, Curitiba).

O modelo é treinado com dados de exemplo e faz previsões para novos dados de teste.

## Como Funciona

### Dados de Entrada
- **Idade normalizada**: Valor entre 0 e 1 (ex: 0.5 para 25 anos)
- **Cor**: Codificada em one-hot (azul: [1,0,0], vermelho: [0,1,0], verde: [0,0,1])
- **Localização**: Codificada em one-hot (São Paulo: [1,0,0], Rio: [0,1,0], Curitiba: [0,0,1])

### Modelo da Rede Neural
- Camada de entrada: 7 neurônios (idade + 3 cores + 3 localizações)
- Camada oculta: 80 neurônios com ativação ReLU
- Camada de saída: 3 neurônios com ativação softmax (probabilidades para as 3 categorias)

### Treinamento
- Otimizador: Adam
- Função de perda: Categorical Crossentropy
- Métricas: Accuracy
- Épocas: 100

## Como Executar

1. Instale as dependências:
   ```bash
   npm install
   ```

2. Execute o projeto:
   ```bash
   npm start
   ```

O script treinará o modelo e fará uma previsão para uma pessoa de teste, exibindo as probabilidades no console.

## Dependências

- @tensorflow/tfjs: ^4.22.0

---
