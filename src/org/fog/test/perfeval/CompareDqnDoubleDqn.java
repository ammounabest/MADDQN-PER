package org.fog.test.perfeval;

import org.fog.dqn.DqnBridgeConfig;
import org.fog.utils.SimulationBenchmarkResults;
import org.fog.utils.SimulationBenchmarkResults.BenchmarkResult;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Compare DQN, Double-DQN et MADQN (fichiers separes de CompareRandomFirstFit).
 *
 * Entrees :
 *   results/dqn_results.txt             (RunDqnCHM)
 *   results/ddqn_results.txt            (RunDoubleDqnCHM)
 *   results/madqn_no_per_results.txt    (RunMadqnNoPerCHM, optionnel)
 *   results/madqn_results.txt           (RunMadqnCHM, optionnel)
 *
 * Sorties :
 *   results/comparison_dqn_ddqn.txt
 *   results/comparison_dqn_ddqn.csv
 */
public class CompareDqnDoubleDqn {

    private static final String[] DISPLAY_ORDER = {
            "MADQN+PER", "MADQN", "Double-DQN", "DQN",
    };

    public static void main(String[] args) {
        try {
            List<BenchmarkResult> results = loadResults();
            if (results.size() < 2) {
                throw new IOException("Au moins DQN et Double-DQN sont requis (trouve: " + results.size() + ")");
            }
            printComparison(results);
            writeOutputs(results);
        } catch (Exception e) {
            System.err.println("Impossible de comparer DQN / Double-DQN / MADQN : " + e.getMessage());
            System.err.println();
            System.err.println("Etapes requises :");
            System.err.println("  1. RunDqnCHM.java       -> results/dqn_results.txt");
            System.err.println("  2. RunDoubleDqnCHM.java -> results/ddqn_results.txt");
            System.err.println("  3. RunMadqnNoPerCHM.java -> results/madqn_no_per_results.txt");
            System.err.println("  4. RunMadqnCHM.java      -> results/madqn_results.txt");
            System.err.println("  5. CompareDqnDoubleDqn.java");
        }
    }

    private static List<BenchmarkResult> loadResults() throws IOException {
        List<BenchmarkResult> results = new ArrayList<>();
        results.add(SimulationBenchmarkResults.read(SimulationBenchmarkResults.DQN_RESULTS_FILE));
        results.add(SimulationBenchmarkResults.read(SimulationBenchmarkResults.DDQN_RESULTS_FILE));
        tryAdd(results, SimulationBenchmarkResults.MADQN_NO_PER_RESULTS_FILE, "MADQN");
        tryAdd(results, SimulationBenchmarkResults.MADQN_RESULTS_FILE, "MADQN+PER");
        return results;
    }

    private static void tryAdd(List<BenchmarkResult> results, String filePath, String label) {
        try {
            results.add(SimulationBenchmarkResults.read(filePath));
        } catch (IOException missing) {
            System.err.println("Attention: " + filePath + " introuvable — " + label + " ignore");
        }
    }

    private static double compositeScore(
            BenchmarkResult result,
            double latMin,
            double latMax,
            double enMin,
            double enMax
    ) {
        double latNorm = normalize(result.getTotalLatencyMs(), latMin, latMax);
        double enNorm = normalize(result.getTotalEnergy(), enMin, enMax);
        return DqnBridgeConfig.REWARD_LATENCY_WEIGHT * latNorm
                + DqnBridgeConfig.REWARD_ENERGY_WEIGHT * enNorm;
    }

    private static double normalize(double value, double min, double max) {
        if (max <= min) {
            return 0.0;
        }
        return (value - min) / (max - min);
    }

    private static int displayRank(String policyName) {
        String name = policyName == null ? "" : policyName.trim();
        for (int i = 0; i < DISPLAY_ORDER.length; i++) {
            if (DISPLAY_ORDER[i].equalsIgnoreCase(name)) {
                return i;
            }
        }
        return DISPLAY_ORDER.length;
    }

    private static List<BenchmarkResult> orderForDisplay(List<BenchmarkResult> results) {
        List<BenchmarkResult> ordered = new ArrayList<>(results);
        ordered.sort(Comparator
                .comparingInt((BenchmarkResult r) -> displayRank(r.getPolicyName()))
                .thenComparing(BenchmarkResult::getPolicyName));
        return ordered;
    }

    private static List<BenchmarkResult> orderByComposite(List<BenchmarkResult> results) {
        double latMin = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).min().orElse(0.0);
        double latMax = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).max().orElse(latMin);
        double enMin = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).min().orElse(0.0);
        double enMax = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).max().orElse(enMin);

        List<BenchmarkResult> ordered = new ArrayList<>(results);
        ordered.sort(Comparator.comparingDouble(
                r -> compositeScore(r, latMin, latMax, enMin, enMax)));
        return ordered;
    }

    private static void printComparison(List<BenchmarkResult> results) {
        double latMin = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).min().orElse(0.0);
        double latMax = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).max().orElse(latMin);
        double enMin = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).min().orElse(0.0);
        double enMax = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).max().orElse(enMin);

        List<BenchmarkResult> display = orderForDisplay(results);
        List<BenchmarkResult> compositeRank = orderByComposite(results);

        System.out.println();
        System.out.println("=========================================");
        System.out.println("COMPARAISON DQN / Double-DQN / MADQN / MADQN+PER");
        System.out.println("=========================================");
        System.out.printf("%-12s | %15s | %15s | %12s%n",
                "Politique", "Latence (ms)", "Energie", "Score 0.4/0.6");
        System.out.println("-------------+-----------------+----------------+--------------");

        for (BenchmarkResult result : display) {
            double score = compositeScore(result, latMin, latMax, enMin, enMax);
            System.out.printf("%-12s | %15.2f | %15.2f | %12.4f%n",
                    result.getPolicyName(), result.getTotalLatencyMs(), result.getTotalEnergy(), score);
        }

        System.out.println("=========================================");

        BenchmarkResult bestLatency = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalLatencyMs));
        BenchmarkResult bestEnergy = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalEnergy));

        System.out.println("Meilleure latence : " + bestLatency.getPolicyName()
                + " (" + String.format("%.2f", bestLatency.getTotalLatencyMs()) + " ms)");
        System.out.println("Meilleure energie : " + bestEnergy.getPolicyName()
                + " (" + String.format("%.2f", bestEnergy.getTotalEnergy()) + ")");

        System.out.println("Classement global (score composite min-max, plus bas = mieux) :");
        for (int i = 0; i < compositeRank.size(); i++) {
            BenchmarkResult result = compositeRank.get(i);
            double score = compositeScore(result, latMin, latMax, enMin, enMax);
            System.out.printf("  %d. %s (score=%.4f)%n", i + 1, result.getPolicyName(), score);
        }
        System.out.println("=========================================");
    }

    private static BenchmarkResult findBest(List<BenchmarkResult> results, Comparator<BenchmarkResult> comparator) {
        BenchmarkResult best = results.get(0);
        for (int i = 1; i < results.size(); i++) {
            if (comparator.compare(results.get(i), best) < 0) {
                best = results.get(i);
            }
        }
        return best;
    }

    private static void writeOutputs(List<BenchmarkResult> results) throws IOException {
        writeCsv(results);
        writeTxt(results);
        System.out.println("Export : " + SimulationBenchmarkResults.DQN_DDQN_COMPARISON_TXT);
        System.out.println("Export : " + SimulationBenchmarkResults.DQN_DDQN_COMPARISON_FILE);
    }

    private static void writeCsv(List<BenchmarkResult> results) throws IOException {
        double latMin = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).min().orElse(0.0);
        double latMax = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).max().orElse(latMin);
        double enMin = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).min().orElse(0.0);
        double enMax = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).max().orElse(enMin);

        try (BufferedWriter writer = new BufferedWriter(
                new FileWriter(DqnBridgeConfig.resolveProjectFile(
                        SimulationBenchmarkResults.DQN_DDQN_COMPARISON_FILE)))) {
            writer.write("Politique,Latence_ms,Energie,Score_composite");
            writer.newLine();
            for (BenchmarkResult result : orderForDisplay(results)) {
                double score = compositeScore(result, latMin, latMax, enMin, enMax);
                writer.write(String.format("%s,%.4f,%.4f,%.6f",
                        result.getPolicyName(), result.getTotalLatencyMs(), result.getTotalEnergy(), score));
                writer.newLine();
            }
        }
    }

    private static void writeTxt(List<BenchmarkResult> results) throws IOException {
        double latMin = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).min().orElse(0.0);
        double latMax = results.stream().mapToDouble(BenchmarkResult::getTotalLatencyMs).max().orElse(latMin);
        double enMin = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).min().orElse(0.0);
        double enMax = results.stream().mapToDouble(BenchmarkResult::getTotalEnergy).max().orElse(enMin);

        BenchmarkResult bestLatency = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalLatencyMs));
        BenchmarkResult bestEnergy = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalEnergy));
        List<BenchmarkResult> compositeRank = orderByComposite(results);

        try (BufferedWriter writer = new BufferedWriter(
                new FileWriter(DqnBridgeConfig.resolveProjectFile(
                        SimulationBenchmarkResults.DQN_DDQN_COMPARISON_TXT)))) {
            writer.write("COMPARAISON DQN / Double-DQN / MADQN / MADQN+PER");
            writer.newLine();
            writer.write("Politique | Latence (ms) | Energie | Score 0.4/0.6");
            writer.newLine();
            for (BenchmarkResult result : orderForDisplay(results)) {
                double score = compositeScore(result, latMin, latMax, enMin, enMax);
                writer.write(String.format("%s | %.2f | %.2f | %.4f",
                        result.getPolicyName(), result.getTotalLatencyMs(), result.getTotalEnergy(), score));
                writer.newLine();
            }
            writer.newLine();
            writer.write("Meilleure latence : " + bestLatency.getPolicyName()
                    + " (" + String.format("%.2f", bestLatency.getTotalLatencyMs()) + " ms)");
            writer.newLine();
            writer.write("Meilleure energie : " + bestEnergy.getPolicyName()
                    + " (" + String.format("%.2f", bestEnergy.getTotalEnergy()) + ")");
            writer.newLine();
            writer.write("Classement global (score composite min-max) :");
            writer.newLine();
            for (int i = 0; i < compositeRank.size(); i++) {
                BenchmarkResult result = compositeRank.get(i);
                double score = compositeScore(result, latMin, latMax, enMin, enMax);
                writer.write(String.format("%d. %s (score=%.4f)", i + 1, result.getPolicyName(), score));
                writer.newLine();
            }
        }
    }
}
