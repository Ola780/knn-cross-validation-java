import java.util.*;

class CrossValidation {
    public static void kFoldCrossValidation(double[][] data, int[] labels, int kFolds, int[] kValues) {
        int n = data.length;
        int numClasses = (int) Arrays.stream(labels).distinct().count();

        // Stratify data
        Map<Integer, List<Integer>> classIndices = new HashMap<>();
        for (int i = 0; i < labels.length; i++) {
            classIndices.computeIfAbsent(labels[i], key -> new ArrayList<>()).add(i);
        }

        List<List<Integer>> folds = new ArrayList<>();
        for (int i = 0; i < kFolds; i++) folds.add(new ArrayList<>());

        for (List<Integer> indices : classIndices.values()) {
            Collections.shuffle(indices);
            for (int i = 0; i < indices.size(); i++) {
                folds.get(i % kFolds).add(indices.get(i));
            }
        }

        for (int k : kValues) {
            double macroF1Sum = 0;

            for (int i = 0; i < kFolds; i++) {
                List<Integer> testIdx = folds.get(i);
                List<Integer> trainIdx = new ArrayList<>();
                for (int j = 0; j < kFolds; j++) {
                    if (i != j) trainIdx.addAll(folds.get(j));
                }

                double[][] trainData = new double[trainIdx.size()][];
                int[] trainLabels = new int[trainIdx.size()];
                for (int j = 0; j < trainIdx.size(); j++) {
                    trainData[j] = data[trainIdx.get(j)];
                    trainLabels[j] = labels[trainIdx.get(j)];
                }

                double[][] testData = new double[testIdx.size()][];
                int[] testLabels = new int[testIdx.size()];
                for (int j = 0; j < testIdx.size(); j++) {
                    testData[j] = data[testIdx.get(j)];
                    testLabels[j] = labels[testIdx.get(j)];
                }

                KNN knn = new KNN();
                knn.train(trainData, trainLabels);

                int[][] confusion = new int[numClasses + 1][numClasses + 1];
                for (int j = 0; j < testData.length; j++) {
                    int pred = knn.predict(testData[j], k);
                    confusion[testLabels[j]][pred]++;
                }

                double macroF1 = 0;
                for (int c = 1; c <= numClasses; c++) {
                    int tp = confusion[c][c];
                    int fp = 0, fn = 0;
                    for (int c2 = 1; c2 <= numClasses; c2++) {
                        if (c != c2) {
                            fp += confusion[c2][c];
                            fn += confusion[c][c2];
                        }
                    }
                    double precision = tp + fp == 0 ? 0 : (double) tp / (tp + fp);
                    double recall = tp + fn == 0 ? 0 : (double) tp / (tp + fn);
                    double f1 = precision + recall == 0 ? 0 : 2 * precision * recall / (precision + recall);
                    macroF1 += f1;
                }

                macroF1 /= numClasses;
                macroF1Sum += macroF1;
            }

            System.out.printf("K = %d, Avg Macro F1 = %.4f\n", k, macroF1Sum / kFolds);
        }
    }
}