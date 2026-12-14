package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.dqn.DqnBridgeConfig;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * Lance plusieurs episodes DQN d'affilee (1 seul Run IntelliJ).
 *
 * Chaque episode tourne dans un processus Java separe (comme RunDqnCHM) pour eviter
 * OutOfMemoryError quand on enchaine plusieurs simulations CloudSim dans la meme JVM.
 *
 * Usage:
 *   RunDqnMultiEpisode              -> 120 episodes (sans train auto)
 *   RunDqnMultiEpisode 5            -> 5 episodes
 *   RunDqnMultiEpisode 120 train    -> 120 episodes + train.py apres chaque
 *   RunDqnMultiEpisode 120 notrain  -> 120 episodes (identique au defaut)
 *
 * Split Python (train.py) : 80% train (1-96), 10% val (97-108), 10% test (109-120).
 */
public class RunDqnMultiEpisode {

    private static final int DEFAULT_EPISODES = 120;
    private static final int TRAIN_EPISODE_END = 96;
    private static final int VAL_EPISODE_END = 108;
    private static final String EPISODE_MAIN_CLASS = "org.fog.test.perfeval.RunDqnCHM";
    private static final long EPISODE_TIMEOUT_MINUTES = 120;

    public static void main(String[] args) {
        int episodes = DEFAULT_EPISODES;
        boolean trainAfterEach = false;

        if (args.length >= 1) {
            try {
                episodes = Integer.parseInt(args[0]);
            } catch (NumberFormatException e) {
                Log.printLine("Argument episodes invalide, utilisation de " + DEFAULT_EPISODES);
            }
        }
        if (args.length >= 2 && "train".equalsIgnoreCase(args[1])) {
            trainAfterEach = true;
        }

        Log.printLine("=========================================");
        Log.printLine("RunDqnMultiEpisode — " + episodes + " simulation(s) dans CE lancement");
        Log.printLine("Split : train 1-" + TRAIN_EPISODE_END
                + " | val " + (TRAIN_EPISODE_END + 1) + "-" + VAL_EPISODE_END
                + " | test " + (VAL_EPISODE_END + 1) + "-" + DEFAULT_EPISODES
                + " (80/10/10)");
        Log.printLine("Train Python apres chaque episode : " + trainAfterEach);
        Log.printLine("Mode : 1 processus Java par episode (evite OutOfMemory)");
        Log.printLine("(RunDqnCHM = 1 seule simulation par clic)");
        Log.printLine("=========================================");

        int failures = 0;

        try {
            File projectRoot = DqnBridgeConfig.resolveProjectFile(".").getAbsoluteFile();
            Log.printLine("Racine projet : " + projectRoot.getAbsolutePath());
            File configFile = DqnBridgeConfig.resolveProjectFile("dataset/config.properties");
            if (!configFile.isFile()) {
                Log.printLine("ERREUR: config.properties introuvable: " + configFile.getAbsolutePath());
                return;
            }

            for (int episode = 1; episode <= episodes; episode++) {
                Log.printLine("");
                String split = episodeSplit(episode);
                Log.printLine(">>> Episode " + episode + "/" + episodes
                        + " [" + split + "] — lancement RunDqnCHM...");
                long start = System.currentTimeMillis();

                int exitCode = runSingleEpisodeProcess(projectRoot, episode, episodes);
                long elapsedSec = (System.currentTimeMillis() - start) / 1000;

                if (exitCode != 0) {
                    failures++;
                    Log.printLine(">>> Episode " + episode + " ECHEC (code " + exitCode + ") apres " + elapsedSec + " s");
                } else {
                    Log.printLine(">>> Episode " + episode + " termine en " + elapsedSec + " s");
                }

                if (trainAfterEach && exitCode == 0) {
                    Log.printLine(">>> Episode " + episode + " — entrainement Python...");
                    runTrainScript();
                }
            }

            Log.printLine("");
            Log.printLine("=========================================");
            if (failures == 0) {
                Log.printLine("Tous les episodes DQN sont termines (" + episodes + ")");
            } else {
                Log.printLine("Termine avec " + failures + " echec(s) sur " + episodes + " episode(s)");
            }
            Log.printLine("Comparez avec CompareRandomFirstFit.java");
            Log.printLine("=========================================");
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant le multi-episode DQN");
        }
    }

    private static int runSingleEpisodeProcess(File projectRoot, int episode, int totalEpisodes)
            throws Exception {
        File javaExe = resolveJavaExecutable();
        String classpath = System.getProperty("java.class.path");

        List<String> command = new ArrayList<>();
        command.add(javaExe.getAbsolutePath());
        command.add("-Xmx4g");
        command.add("-cp");
        command.add(classpath);
        command.add(EPISODE_MAIN_CLASS);

        ProcessBuilder builder = new ProcessBuilder(command);
        builder.directory(projectRoot);
        builder.redirectErrorStream(true);

        Process process = builder.start();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()))) {
            String line;
            while ((line = reader.readLine()) != null) {
                Log.printLine("[ep " + episode + "/" + totalEpisodes
                        + " " + episodeSplit(episode) + "] " + line);
            }
        }

        boolean finished = process.waitFor(EPISODE_TIMEOUT_MINUTES, TimeUnit.MINUTES);
        if (!finished) {
            process.destroyForcibly();
            Log.printLine("Episode " + episode + " timeout apres " + EPISODE_TIMEOUT_MINUTES + " min");
            return -1;
        }
        return process.exitValue();
    }

    private static String episodeSplit(int episode) {
        if (episode <= TRAIN_EPISODE_END) {
            return "train";
        }
        if (episode <= VAL_EPISODE_END) {
            return "val";
        }
        return "test";
    }

    private static File resolveJavaExecutable() {
        String javaHome = System.getProperty("java.home");
        String executableName = System.getProperty("os.name", "").toLowerCase().contains("win")
                ? "java.exe" : "java";
        return new File(javaHome, "bin" + File.separator + executableName);
    }

    private static void runTrainScript() {
        File script = DqnBridgeConfig.resolveProjectFile(
                DqnBridgeConfig.PREDICT_SCRIPT.replace("predict.py", "train.py"));

        if (!script.exists()) {
            Log.printLine("train.py introuvable: " + script.getAbsolutePath());
            return;
        }

        File projectRoot = script.getParentFile().getParentFile();
        ProcessBuilder builder = new ProcessBuilder(
                DqnBridgeConfig.getPythonCommand(),
                script.getAbsolutePath()
        );
        builder.directory(projectRoot);
        builder.redirectErrorStream(true);

        try {
            Process process = builder.start();
            BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()));
            String line;
            while ((line = reader.readLine()) != null) {
                Log.printLine("[train.py] " + line);
            }
            boolean finished = process.waitFor(30, TimeUnit.MINUTES);
            if (!finished) {
                process.destroyForcibly();
                Log.printLine("train.py timeout");
            }
        } catch (Exception e) {
            Log.printLine("Erreur train.py: " + e.getMessage());
        }
    }
}
