package org.faycal.linear;

/**
 * Simple implémentation de l'optimiseur Adam.
 * Maintient m (1st moment) et v (2nd moment) et calcule un update pour chaque appel.
 */
public class AdamOptimizer {
    private final int n;
    private final double lr;
    private final double beta1 = 0.9;
    private final double beta2 = 0.999;
    private final double eps = 1e-8;
    private double[] m;
    private double[] v;
    private int t;

    public AdamOptimizer(int n, double lr) {
        this.n = n;
        this.lr = lr;
        m = new double[n];
        v = new double[n];
        t = 0;
    }

    // grad: gradient (same shape as params)
    // retourne update (to subtract from params)
    public double[] update(double[] grad) {
        t++;
        double[] update = new double[n];
        for (int i = 0; i < n; i++) {
            m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
            double mHat = m[i] / (1 - Math.pow(beta1, t));
            double vHat = v[i] / (1 - Math.pow(beta2, t));
            update[i] = lr * mHat / (Math.sqrt(vHat) + eps);
        }
        return update;
    }
}

