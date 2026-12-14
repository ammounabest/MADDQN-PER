package org.fog.utils;

import org.fog.dqn.DqnBridgeConfig;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;

public class SimulationBenchmarkResults {

    public static final String RESULTS_DIR = "results";
    public static final String RANDOM_RESULTS_FILE = RESULTS_DIR + "/random_results.txt";
    public static final String FIRST_FIT_RESULTS_FILE = RESULTS_DIR + "/firstfit_results.txt";
    public static final String DQN_RESULTS_FILE = RESULTS_DIR + "/dqn_results.txt";
    /** Resultats Double DQN (apres RunDoubleDqnCHM). */
    public static final String DDQN_RESULTS_FILE = RESULTS_DIR + "/ddqn_results.txt";
    /** Resultats MADQN (apres RunMadqnCHM). */
    public static final String MADQN_RESULTS_FILE = RESULTS_DIR + "/madqn_results.txt";
    /** Resultats MADQN sans PER (apres RunMadqnNoPerCHM). */
    public static final String MADQN_NO_PER_RESULTS_FILE = RESULTS_DIR + "/madqn_no_per_results.txt";
    public static final String COMPARISON_RESULTS_FILE = RESULTS_DIR + "/comparison_results.csv";
    /** Comparaison DQN / Double-DQN / MADQN (CompareDqnDoubleDqn). */
    public static final String DQN_DDQN_COMPARISON_FILE = RESULTS_DIR + "/comparison_dqn_ddqn.csv";
    public static final String DQN_DDQN_COMPARISON_TXT = RESULTS_DIR + "/comparison_dqn_ddqn.txt";

    public static void write(String filePath, String policyName, double totalLatencyMs, double totalEnergy) throws IOException {
        File file = DqnBridgeConfig.resolveProjectFile(filePath);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }

        try (BufferedWriter writer = new BufferedWriter(new FileWriter(file))) {
            writer.write("POLICY=" + policyName);
            writer.newLine();
            writer.write("LATENCE_TOTALE=" + totalLatencyMs);
            writer.newLine();
            writer.write("ENERGIE_TOTALE=" + totalEnergy);
            writer.newLine();
        }

        System.out.println("Resultats sauvegardes dans : " + file.getAbsolutePath());
    }

    public static BenchmarkResult read(String filePath) throws IOException {
        File file = DqnBridgeConfig.resolveProjectFile(filePath);
        if (!file.exists()) {
            throw new IOException("Fichier introuvable : " + file.getAbsolutePath());
        }

        String policy = null;
        Double latency = null;
        Double energy = null;

        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("POLICY=")) {
                    policy = line.substring("POLICY=".length()).trim();
                } else if (line.startsWith("LATENCE_TOTALE=")) {
                    latency = Double.parseDouble(line.substring("LATENCE_TOTALE=".length()).trim());
                } else if (line.startsWith("ENERGIE_TOTALE=")) {
                    energy = Double.parseDouble(line.substring("ENERGIE_TOTALE=".length()).trim());
                }
            }
        }

        if (policy == null || latency == null || energy == null) {
            throw new IOException("Format invalide dans : " + file.getAbsolutePath());
        }

        return new BenchmarkResult(policy, latency, energy);
    }

    public static class BenchmarkResult {
        private final String policyName;
        private final double totalLatencyMs;
        private final double totalEnergy;

        public BenchmarkResult(String policyName, double totalLatencyMs, double totalEnergy) {
            this.policyName = policyName;
            this.totalLatencyMs = totalLatencyMs;
            this.totalEnergy = totalEnergy;
        }

        public String getPolicyName() {
            return policyName;
        }

        public double getTotalLatencyMs() {
            return totalLatencyMs;
        }

        public double getTotalEnergy() {
            return totalEnergy;
        }
    }
}
