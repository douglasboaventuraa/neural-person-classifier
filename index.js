import tf, { train } from '@tensorflow/tfjs';

async function trainModel(inputXs, outputYs) {
    // We create a simple sequential model
    const model = tf.sequential();  
    
    
    // It will receive 7 inputs (age, color, and location) and will have a hidden layer with 80 neurons (the more complex, the more neurons) and ReLU activation function (helps the network learn non-linear patterns)
    // Positive information is kept and if zero or negative is discarded, which helps the network learn better.

    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' })); // input

    // Output layer with 3 neurons (for the 3 categories) and softmax activation function (transforms the output into probabilities)
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' })); // output

    // We compile the model with Adam optimizer (helps find the best weights) and categoricalCrossentropy loss function (good for multiclass classification)
    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });
    // loss is the function that the model tries to minimize during training, and accuracy is the metric we want to maximize (the closer to 1, the better).
    // The closer to 0, the better, because it is the loss function we want to minimize.
    // model training

    await model.fit(inputXs, outputYs, {
        verbose: 0,
        epochs: 100,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => console.log(
                `Epoch: ${epoch}: loss = ${logs.loss}`
            )
        }
    });

    return model;
}

async function predict(model, pessoaTeste) {
    // We transform the test input into a 2D tensor (same format as training data)
    const inputTensor = tf.tensor2d(pessoaTeste);

    // We make the prediction using the trained model
    const prediction = model.predict(inputTensor);
    const predArray = await prediction.array();
    return predArray[0].map((prob,index) => ({prob,index}));

}

// Example of people for training (each person with age, color, and location)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Input vectors with values already normalized and one-hot encoded
// Order: [normalized_age, blue, red, green, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// We use only numerical data, as the neural network only understands numbers.
// tensorPessoasNormalizado corresponds to the model's input dataset.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels of the categories to be predicted (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Order of labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// We create input (xs) and output (ys) tensors to train the model
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

const models = await trainModel(inputXs, outputYs);
// Example: normalized age of 0.5 (25 years), blue color and São Paulo location
// blue color = [1, 0, 0], red = [0, 1, 0], green = [0, 0, 1]

const pessoaTeste = [[0.5, 1, 0, 0, 1, 0, 0]]; // Example person for testing (normalized age, color, and location)

const pessoa = {nome:'zé', idade: 25, cor: 'azul', localizacao: 'São Paulo'};

const prediction = await predict(models, pessoaTeste);

console.log(prediction);