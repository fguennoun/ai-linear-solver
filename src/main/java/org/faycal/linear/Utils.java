package org.faycal.linear;

import java.util.Random;

public class Utils {
    // Moyennes colonne-wise
    public static double[] mean(double[][] X) {
        int n = X.length;
        int d = X[0].length;
        double[] m = new double[d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) m[j] += X[i][j];
        }
        for (int j = 0; j < d; j++) m[j] /= n;
        return m;
    }

    // Écart-type colonne-wise (sample)
    public static double[] std(double[][] X, double[] mean) {
        int n = X.length;
        int d = X[0].length;
        double[] s = new double[d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                double diff = X[i][j] - mean[j];
                s[j] += diff * diff;
            }
        }
        for (int j = 0; j < d; j++) {
            s[j] = Math.sqrt(s[j] / n);
            if (s[j] == 0) s[j] = 1.0;
        }
        return s;
    }

    public static void normalizeInPlace(double[][] X, double[] mean, double[] std) {
        int n = X.length;
        int d = X[0].length;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                X[i][j] = (X[i][j] - mean[j]) / std[j];
            }
        }
    }

    public static void shuffleInUnison(double[][] X, double[] y, Random rng) {
        for (int i = X.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            double[] tmp = X[i];
            X[i] = X[j];
            X[j] = tmp;
            double ty = y[i];
            y[i] = y[j];
            y[j] = ty;
        }
    }

    public static double evalMSE(NeuralSolver model, double[][] X, double[] y) {
        double s = 0.0;
        for (int i = 0; i < X.length; i++) {
            double p = model.predict(X[i]);
            double diff = p - y[i];
            s += diff * diff;
        }
        return s / X.length;
    }
}

