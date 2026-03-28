package org.faycal.linear;

/**
 * Modèle linéaire simple:
 * y_pred = w0*a + w1*b + w2*c + bias
 *
 * Ici target est la vraie x.
 *
 * Les commentaires sont en français pour pédagogie.
 */
public class NeuralSolver {

    private double[] params; // [w0, w1, w2, bias]

    public NeuralSolver(int inputSize) {
        params = new double[inputSize + 1];
        // initialisation simple
        for (int i = 0; i < params.length; i++) {
            params[i] = 0.0;
        }
    }

    public int getParamCount() {
        return params.length;
    }

    public double[] getParams() {
        double[] copy = new double[params.length];
        System.arraycopy(params, 0, copy, 0, params.length);
        return copy;
    }

    public void setParams(double[] p) {
        System.arraycopy(p, 0, this.params, 0, params.length);
    }

    // Prédiction: entrée x = [a,b,c] (déjà normalisée)
    public double predict(double[] x) {
        double sum = params[3]; // bias (index 3)
        sum += params[0] * x[0];
        sum += params[1] * x[1];
        sum += params[2] * x[2];
        return sum;
    }

    // Gradient du loss (MSE) par rapport aux paramètres
    public double[] gradient(double[] x, double y) {
        double pred = predict(x);
        double error = pred - y;
        double[] grad = new double[params.length];
        
        // dL/d(w0, w1, w2) = 2 * error * x_i
        for (int i = 0; i < 3; i++) {
            grad[i] = 2.0 * error * x[i];
        }
        // dL/d(bias) = 2 * error
        grad[3] = 2.0 * error;
        
        return grad;
    }

}
