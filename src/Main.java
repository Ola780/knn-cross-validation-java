class Main {
    public static void main(String[] args) {
        // Przykład danych - należy zastąpić prawdziwym zbiorem danych Wine
        double[][] features = new double[178][13]; // Wypełnij danymi
        int[] labels = new int[178]; // Wypełnij danymi

        // Normalizacja danych
        features = KNN.normalize(features);

        // Wartości K do przetestowania
        int[] kValues = {1, 3, 5, 7, 11};

        // Walidacja krzyżowa
        CrossValidation.kFoldCrossValidation(features, labels, 5, kValues);
        CrossValidation.kFoldCrossValidation(features, labels, 10, kValues);
    }
}


