import java.util.*;
import java.util.stream.Collectors;

public class KNN {
    private double[][] features;
    private int[] labels;

    public void train(double[][] features, int[] labels) {
        this.features = features;
        this.labels = labels;
    }

    public double calculateDistance(double[] obs1, double[] obs2) {
        double sum = 0.0;
        for (int i = 0; i < obs1.length; i++) {
            sum += Math.pow(obs1[i] - obs2[i], 2);
        }
        return Math.sqrt(sum);
    }

    public int predict(double[] observation, int k) {
        PriorityQueue<double[]> pq = new PriorityQueue<>(Comparator.comparingDouble(a -> a[0]));
        for (int i = 0; i < features.length; i++) {
            double distance = calculateDistance(observation, features[i]);
            pq.offer(new double[]{distance, labels[i]});
        }

        Map<Integer, Integer> freqMap = new HashMap<>();
        for (int i = 0; i < k; i++) {
            int label = (int) pq.poll()[1];
            freqMap.put(label, freqMap.getOrDefault(label, 0) + 1);
        }

        return freqMap.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .get().getKey();
    }

    public static double[][] normalize(double[][] data) {
        double[][] norm = new double[data.length][data[0].length];
        for (int j = 0; j < data[0].length; j++) {
            double min = Double.MAX_VALUE;
            double max = Double.MIN_VALUE;
            for (int i = 0; i < data.length; i++) {
                min = Math.min(min, data[i][j]);
                max = Math.max(max, data[i][j]);
            }
            for (int i = 0; i < data.length; i++) {
                norm[i][j] = (data[i][j] - min) / (max - min);
            }
        }
        return norm;
    }
}