package org.faycal.linear;

import java.util.Random;

/**
 * Exemple principal.
 * - Génère un dataset d'équations a*x + b = c en échantillonnant x, a, b puis calculant c.
 * - Normalise les entrées, split train/val.
 * - Entraîne un modèle linéaire avec Adam.
 */
public class Main {
    public static void main(String[] args) {
        // paramètres du dataset
        int N = 1000;
        double[][] inputs = new double[N][3]; // [a, b, c]
        double[] targets = new double[N];     // x

        Random rng = new Random(42);

        // Générer des exemples: choisir x, a, b puis c = a*x + b
        for (int i = 0; i < N; i++) {
            double a = rng.nextDouble() * 10.0 + 0.1; // éviter a ~ 0
            double x = rng.nextDouble() * 20.0 - 10.0;
            double b = rng.nextDouble() * 10.0 - 5.0;
            double c = a * x + b;
            inputs[i][0] = a;
            inputs[i][1] = b;
            inputs[i][2] = c;
            targets[i] = x;
        }

        // Normalisation (fit on full dataset; in practice fit on train only)
        double[] means = Utils.mean(inputs);
        double[] stds = Utils.std(inputs, means);
        Utils.normalizeInPlace(inputs, means, stds);

        // train/val split
        int trainSize = (int) (N * 0.8);
        int valSize = N - trainSize;

        double[][] trainX = new double[trainSize][3];
        double[] trainY = new double[trainSize];
        double[][] valX = new double[valSize][3];
        double[] valY = new double[valSize];

        for (int i = 0; i < trainSize; i++) {
            trainX[i] = inputs[i];
            trainY[i] = targets[i];
        }
        for (int i = 0; i < valSize; i++) {
            valX[i] = inputs[trainSize + i];
            valY[i] = targets[trainSize + i];
        }

        // Initialise le modèle
        NeuralSolver model = new NeuralSolver(3); // 3 inputs
        AdamOptimizer opt = new AdamOptimizer(model.getParamCount(), 0.01);

        int epochs = 500;
        int batchSize = 32;
        for (int epoch = 0; epoch < epochs; epoch++) {
            // simple SGD-like batching
            Utils.shuffleInUnison(trainX, trainY, rng);
            for (int b = 0; b < trainSize; b += batchSize) {
                int end = Math.min(trainSize, b + batchSize);
                double[] grad = new double[model.getParamCount()];
                int mb = end - b;
                // accumulate gradients over batch
                for (int i = b; i < end; i++) {
                    double[] x = trainX[i];
                    double y = trainY[i];
                    double[] g = model.gradient(x, y);
                    for (int j = 0; j < grad.length; j++) grad[j] += g[j] / mb;
                }
                // optimizer step
                double[] params = model.getParams();
                double[] update = opt.update(grad);
                // apply update: params = params - update
                for (int j = 0; j < params.length; j++) params[j] -= update[j];
                model.setParams(params);
            }

            if ((epoch + 1) % 50 == 0) {
                double trainLoss = Utils.evalMSE(model, trainX, trainY);
                double valLoss = Utils.evalMSE(model, valX, valY);
                System.out.printf("Epoch %d: train MSE=%.6f val MSE=%.6f%n", epoch + 1, trainLoss, valLoss);
            }
        }

        // Tester le modèle sur quelques exemples
        System.out.println("Some predictions (original a,b,c) => predicted x vs true x:");
        for (int i = 0; i < 5; i++) {
            double[] orig = inputs[i]; // already normalized
            double pred = model.predict(orig);
            // pour afficher valeurs originales non normalisées, reconstituer a,b,c:
            double a = orig[0] * stds[0] + means[0];
            double b = orig[1] * stds[1] + means[1];
            double c = orig[2] * stds[2] + means[2];
            double trueX = (c - b) / a;
            System.out.printf("a=%.3f b=%.3f c=%.3f -> pred x=%.5f true x=%.5f%n", a, b, c, pred, trueX);
        }
    }
}