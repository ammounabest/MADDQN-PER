package org.fog.dqn;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.util.concurrent.TimeUnit;

/**
 * Processus Python persistant (predict_server.py) pour eviter de relancer PyTorch a chaque step.
 */
public final class DqnPredictServer {

    private static Process process;
    private static BufferedWriter stdin;
    private static BufferedReader stdout;
    private static Thread stderrDrainer;

    private DqnPredictServer() {
    }

    public static synchronized Integer predict(int episode, int step) {
        if (!ensureStarted()) {
            return null;
        }

        try {
            stdin.write("PREDICT " + episode + " " + step + "\n");
            stdin.flush();

            String response = stdout.readLine();
            if (response == null) {
                shutdown();
                return null;
            }
            if (response.startsWith("OK ")) {
                return Integer.parseInt(response.substring(3).trim());
            }
            System.out.println("DQN: predict_server " + response);
            return null;
        } catch (Exception e) {
            System.out.println("DQN: erreur predict_server step " + step + " -> " + e.getMessage());
            shutdown();
            return null;
        }
    }

    public static synchronized void endEpisode() {
        if (!ensureStarted()) {
            return;
        }

        try {
            stdin.write("END_EPISODE\n");
            stdin.flush();

            String response = stdout.readLine();
            if (response != null && response.startsWith("OK ")) {
                System.out.println("DQN: epsilon decay -> " + response.substring(3).trim());
            } else if (response != null) {
                System.out.println("DQN: endEpisode " + response);
            }
        } catch (Exception e) {
            System.out.println("DQN: erreur endEpisode -> " + e.getMessage());
        }
    }

    public static synchronized void reloadModel() {
        if (process == null || !process.isAlive()) {
            return;
        }
        try {
            stdin.write("RELOAD\n");
            stdin.flush();
            String response = stdout.readLine();
            if (response != null && response.startsWith("OK")) {
                System.out.println("DQN: modele PyTorch recharge dans predict_server");
            }
        } catch (IOException e) {
            System.out.println("DQN: erreur reload predict_server -> " + e.getMessage());
            shutdown();
        }
    }

    public static synchronized void shutdown() {
        if (process == null) {
            return;
        }

        try {
            if (process.isAlive() && stdin != null) {
                stdin.write("QUIT\n");
                stdin.flush();
                process.waitFor(5, TimeUnit.SECONDS);
            }
        } catch (Exception ignored) {
        }

        if (process.isAlive()) {
            process.destroyForcibly();
        }

        process = null;
        stdin = null;
        stdout = null;
        stderrDrainer = null;
    }

    private static synchronized boolean ensureStarted() {
        if (process != null && process.isAlive()) {
            return true;
        }

        File script = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.PREDICT_SERVER_SCRIPT);
        if (!script.exists()) {
            System.out.println("DQN: predict_server.py introuvable (" + script.getPath() + ")");
            return false;
        }

        ProcessBuilder builder = new ProcessBuilder(
                DqnBridgeConfig.getPythonCommand(),
                "-u",
                script.getAbsolutePath()
        );
        builder.directory(script.getParentFile().getParentFile());
        builder.redirectErrorStream(false);

        File modelFile = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.getPredictModelFile());
        builder.environment().put("DQN_MODEL_FILE", modelFile.getAbsolutePath());

        try {
            process = builder.start();
            stdin = new BufferedWriter(new OutputStreamWriter(process.getOutputStream()));
            stdout = new BufferedReader(new InputStreamReader(process.getInputStream()));

            stderrDrainer = new Thread(() -> drainStderr(process), "dqn-predict-server-stderr");
            stderrDrainer.setDaemon(true);
            stderrDrainer.start();

            if (!waitForReadyLine(120, TimeUnit.SECONDS)) {
                System.out.println("DQN: predict_server timeout au demarrage");
                shutdown();
                return false;
            }

            System.out.println("DQN: predict_server demarre (modele " + modelFile.getName() + ")");
            return true;
        } catch (Exception e) {
            System.out.println("DQN: impossible de demarrer predict_server -> " + e.getMessage());
            shutdown();
            return false;
        }
    }

    private static boolean waitForReadyLine(long timeout, TimeUnit unit) throws IOException {
        long deadline = System.nanoTime() + unit.toNanos(timeout);
        while (System.nanoTime() < deadline) {
            if (!process.isAlive()) {
                return false;
            }
            if (stdout.ready()) {
                String line = stdout.readLine();
                if ("READY".equals(line)) {
                    return true;
                }
                if (line != null) {
                    System.out.println("[predict_server] " + line);
                }
            } else {
                try {
                    Thread.sleep(50);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return false;
                }
            }
        }
        return false;
    }

    private static void drainStderr(Process proc) {
        try (BufferedReader err = new BufferedReader(new InputStreamReader(proc.getErrorStream()))) {
            String line;
            while ((line = err.readLine()) != null) {
                System.out.println("[predict_server] " + line);
            }
        } catch (IOException ignored) {
        }
    }
}
