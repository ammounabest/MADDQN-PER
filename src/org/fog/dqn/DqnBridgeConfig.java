package org.fog.dqn;

import java.io.File;

import org.fog.utils.ResourceProfile;

/**
 * Paths and flags for the Java/Python CSV bridge (Workflow DQN).
 */
public final class DqnBridgeConfig {

    public static final String DATA_DIR = "data";
    /** Etat courant pour predict_server (1 ligne, ecrase a chaque step). */
    public static final String PREDICT_STATE_FILE = DATA_DIR + "/predict_state.csv";
    /** Fichier unique : etat + action + reward + done par step. */
    public static final String TRANSITIONS_FILE = DATA_DIR + "/transitions.csv";
    /** Resume par episode (benchmark / compatibilite). */
    public static final String REWARD_FILE = DATA_DIR + "/reward.csv";
    /** Legacy — plus ecrit par le pont DQN (train.py lit transitions.csv). */
    public static final String STATE_FILE = DATA_DIR + "/state.csv";
    public static final String ACTION_FILE = DATA_DIR + "/action.csv";
    public static final String PYTHON_DIR = "python_dqn";
    public static final String PREDICT_SCRIPT = PYTHON_DIR + "/predict.py";
    public static final String PREDICT_SERVER_SCRIPT = PYTHON_DIR + "/predict_server.py";
    public static final String DQN_CLASSIC_MODEL = PYTHON_DIR + "/dqn_model_classic.pth";
    public static final String DDQN_MODEL = PYTHON_DIR + "/dqn_model_ddqn.pth";
    public static final String MADQN_MODEL = PYTHON_DIR + "/dqn_model_madqn.pth";
    public static final String MADQN_NO_PER_MODEL = PYTHON_DIR + "/dqn_model_madqn_no_per.pth";

      /** Must match python_dqn/dqn_config.py REWARD_* weights (0.4 / 0.6). */
    public static final double REWARD_LATENCY_WEIGHT = 0.4;
    public static final double REWARD_ENERGY_WEIGHT = 0.6;

    /** Latence proxy cloud (uplink cloud = 0 dans iFogSim, sinon DQN prefere le cloud). */
    public static final double CLOUD_LATENCY_PROXY_MS =
            (ResourceProfile.FCL_CLOUD_LATENCY_MIN_MS + ResourceProfile.FCL_CLOUD_LATENCY_MAX_MS) / 2.0;

    private static boolean active = false;
    private static boolean invokePython = true;
    private static boolean clearEpisodeFilesPerRun = false;
    private static String pythonCommand = "python";
    private static String predictModelFile = DQN_CLASSIC_MODEL;

    /**
     * When true (default with DQN active), placement is interleaved with simulation:
     * each module is deployed, sim advances, step_latency_ms / step_energy are iFogSim deltas.
     */
    private static boolean realStepMetricsInterleaved = true;

    /** Sim time to advance after each placement before reading cumulative latency/energy. */
    public static double STEP_METRICS_WARMUP = 8.0;

    private DqnBridgeConfig() {
    }

    public static void enableForRun() {
        active = true;
        ensureDataDirectory();
    }

    public static void disable() {
        active = false;
        DqnPredictServer.shutdown();
    }

    public static boolean isActive() {
        return active;
    }

    public static boolean isInvokePython() {
        return invokePython;
    }

    public static void setInvokePython(boolean invokePython) {
        DqnBridgeConfig.invokePython = invokePython;
    }

    public static void setClearEpisodeFilesPerRun(boolean clearEpisodeFilesPerRun) {
        DqnBridgeConfig.clearEpisodeFilesPerRun = clearEpisodeFilesPerRun;
    }

    public static boolean isClearEpisodeFilesPerRun() {
        return clearEpisodeFilesPerRun;
    }

    public static String getPythonCommand() {
        return pythonCommand;
    }

    public static void setPythonCommand(String pythonCommand) {
        DqnBridgeConfig.pythonCommand = pythonCommand;
    }

    public static String getPredictModelFile() {
        return predictModelFile;
    }

    public static void setPredictModelFile(String predictModelFile) {
        DqnBridgeConfig.predictModelFile = predictModelFile;
    }

    public static boolean useRealStepMetricsInterleaved() {
        return active && realStepMetricsInterleaved;
    }

    public static void setRealStepMetricsInterleaved(boolean enabled) {
        DqnBridgeConfig.realStepMetricsInterleaved = enabled;
    }

    public static void ensureDataDirectory() {
        File dir = new File(DATA_DIR);
        if (!dir.exists()) {
            dir.mkdirs();
        }
    }

    /**
     * Module root (contains python_dqn/ + src/ + dataset/config.properties).
     * Walks nested {@code iFogSim-main/} folders so IntelliJ CWD can be the outer repo.
     */
    public static File resolveProjectRoot() {
        File cwd = new File(System.getProperty("user.dir")).getAbsoluteFile();
        File found = findModuleRoot(cwd);
        return found != null ? found : cwd;
    }

    private static File findModuleRoot(File start) {
        File current = start;
        for (int depth = 0; depth < 4 && current != null; depth++) {
            if (isModuleRoot(current)) {
                return current;
            }
            File nested = new File(current, "iFogSim-main");
            if (isModuleRoot(nested)) {
                return nested;
            }
            current = nested.isDirectory() ? nested : null;
        }
        return null;
    }

    private static boolean isModuleRoot(File dir) {
        if (dir == null || !dir.isDirectory()) {
            return false;
        }
        boolean hasSrc = new File(dir, "src").isDirectory();
        boolean hasPython = new File(dir, PYTHON_DIR).isDirectory();
        boolean hasConfig = new File(dir, "dataset" + File.separator + "config.properties").isFile();
        return (hasSrc && hasPython) || (hasSrc && hasConfig);
    }

    public static File resolveProjectFile(String relativePath) {
        if (relativePath == null || relativePath.isEmpty() || ".".equals(relativePath)) {
            return resolveProjectRoot();
        }
        String normalized = relativePath.replace('/', File.separatorChar);
        File direct = new File(normalized);
        if (direct.isAbsolute()) {
            return direct;
        }
        File fromRoot = new File(resolveProjectRoot(), normalized);
        if (fromRoot.exists()) {
            return fromRoot;
        }
        File oneNested = new File(new File("iFogSim-main"), normalized);
        if (oneNested.exists()) {
            return oneNested;
        }
        File twoNested = new File(new File("iFogSim-main", "iFogSim-main"), normalized);
        if (twoNested.exists()) {
            return twoNested;
        }
        return fromRoot;
    }

    /**
     * Resolves a mobility dataset prefix such as {@code ./dataset/random_usersLocation-melbCBD_}
     * to an absolute path under the project {@code dataset/} folder (works when CWD is the parent repo).
     */
    public static String resolveDatasetPathPrefix(String datasetReference) {
        String normalized = datasetReference.replace('\\', '/');
        if (normalized.startsWith("./")) {
            normalized = normalized.substring(2);
        }
        if (normalized.startsWith("dataset/")) {
            normalized = normalized.substring("dataset/".length());
        }
        return new File(resolveProjectFile("dataset"), normalized).getPath();
    }

    /** Like {@link #resolveProjectFile(String)} but creates parent directories for output files. */
    public static File resolveProjectOutputFile(String relativePath) {
        String normalized = relativePath.replace('\\', '/');
        if (normalized.startsWith("./")) {
            normalized = normalized.substring(2);
        }
        File out = resolveProjectFile(normalized);
        File parent = out.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        return out;
    }
}
