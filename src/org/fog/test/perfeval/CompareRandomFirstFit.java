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
 * Compare les 6 politiques : Random, First-Fit, DQN, Double-DQN, MADQN, MADQN+PER.
 */
public class CompareRandomFirstFit {

    public static void main(String[] args) {
        try {
            List<BenchmarkResult> results = loadAvailableResults();
            if (results.size() < 2) {
                throw new IOException("Au moins 2 politiques sont necessaires pour comparer (trouve: " + results.size() + ")");
            }
            printComparison(results);
            writeComparisonFile(results);
        } catch (Exception e) {
            System.err.println("Impossible de comparer les resultats : " + e.getMessage());
            System.err.println();
            System.err.println("Etapes requises :");
            System.err.println("  1. Executer RunRandomCHM.java");
            System.err.println("  2. Executer RunFirstFitCHM.java");
            System.err.println("  3. Executer RunDqnCHM.java           (DQN classique)");
            System.err.println("  4. Executer RunDoubleDqnCHM.java     (Double DQN)");
            System.err.println("  5. Executer RunMadqnNoPerCHM.java    (MADQN sans PER)");
            System.err.println("  6. Executer RunMadqnCHM.java         (MADQN+PER)");
            System.err.println("  7. Executer CompareRandomFirstFit.java");
        }
    }

    private static List<BenchmarkResult> loadAvailableResults() throws IOException {
        List<BenchmarkResult> results = new ArrayList<>();
        results.add(SimulationBenchmarkResults.read(SimulationBenchmarkResults.RANDOM_RESULTS_FILE));
        results.add(SimulationBenchmarkResults.read(SimulationBenchmarkResults.FIRST_FIT_RESULTS_FILE));
        tryAdd(results, SimulationBenchmarkResults.DQN_RESULTS_FILE, "DQN");
        tryAdd(results, SimulationBenchmarkResults.DDQN_RESULTS_FILE, "Double-DQN");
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

    private static void printComparison(List<BenchmarkResult> results) {
        System.out.println();
        System.out.println("=========================================");
        System.out.println("COMPARAISON RANDOM / FIRST-FIT / DQN / Double-DQN / MADQN / MADQN+PER");
        System.out.println("=========================================");
        System.out.printf("%-12s | %15s | %15s%n", "Politique", "Latence (ms)", "Energie");
        System.out.println("-------------+-----------------+----------------");

        for (BenchmarkResult result : results) {
            System.out.printf("%-12s | %15.2f | %15.2f%n",
                    result.getPolicyName(), result.getTotalLatencyMs(), result.getTotalEnergy());
        }

        System.out.println("=========================================");

        BenchmarkResult bestLatency = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalLatencyMs));
        BenchmarkResult bestEnergy = findBest(results, Comparator.comparingDouble(BenchmarkResult::getTotalEnergy));

        System.out.println("Meilleure latence : " + bestLatency.getPolicyName()
                + " (" + String.format("%.2f", bestLatency.getTotalLatencyMs()) + " ms)");
        System.out.println("Meilleure energie : " + bestEnergy.getPolicyName()
                + " (" + String.format("%.2f", bestEnergy.getTotalEnergy()) + ")");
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

    private static void writeComparisonFile(List<BenchmarkResult> results) throws IOException {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(
                DqnBridgeConfig.resolveProjectFile(SimulationBenchmarkResults.COMPARISON_RESULTS_FILE)))) {
            writer.write("Politique,Latence_ms,Energie");
            writer.newLine();
            for (BenchmarkResult result : results) {
                writer.write(String.format("%s,%.4f,%.4f",
                        result.getPolicyName(), result.getTotalLatencyMs(), result.getTotalEnergy()));
                writer.newLine();
            }
        }
        System.out.println("Comparaison exportee : " + SimulationBenchmarkResults.COMPARISON_RESULTS_FILE);
    }
}
