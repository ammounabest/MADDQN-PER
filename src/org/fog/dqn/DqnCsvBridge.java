package org.fog.dqn;

import org.cloudbus.cloudsim.power.models.PowerModel;
import org.fog.application.AppModule;
import org.fog.application.Application;
import org.fog.entities.ControllerComponent;
import org.fog.entities.FogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.utils.FogLinearPowerModel;
import org.fog.utils.ResourceProfile;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Pont CSV Java/Python : un fichier transitions.csv par step (etat + action + reward + done).
 */
public final class DqnCsvBridge {

    private static int stepCounter = 0;
    private static int currentEpisode = 1;
    private static int totalStepsInEpisode = 0;

    private static PlacementRequest pendingRequest;
    private static Application pendingApp;
    private static String pendingMicroservice;
    private static AppModule pendingModule;
    private static List<Integer> pendingActionSpace;
    private static List<FogDevice> pendingFogDevices;
    private static Map<Integer, Map<String, Double>> pendingResourceAvailability;
    private static Map<Integer, Double> pendingCpuLoad;
    private static Map<Integer, Double> pendingRamLoad;
    private static int pendingStep;

    private static int stagedActionIndex;
    private static int stagedDeviceId;
    private static String stagedDeviceName;
    private static String stagedSource;
    private static boolean stagedPlaced;
    private static boolean hasStagedStep;

    /** Last cumulative metrics snapshot for interleaved delta rewards. */
    private static double lastCumulativeLatencyMs;
    private static double lastCumulativeEnergy;

    private DqnCsvBridge() {
    }

    public static void reset() {
        stepCounter = 0;
        totalStepsInEpisode = 0;
        clearPending();
    }

    public static void beginEpisode() throws IOException {
        currentEpisode = resolveNextEpisodeNumber();
        stepCounter = 0;
        totalStepsInEpisode = 0;
        lastCumulativeLatencyMs = 0.0;
        lastCumulativeEnergy = 0.0;
        clearPending();
        clearStagedStep();
    }

    public static int getCurrentEpisode() {
        return currentEpisode;
    }

    public static int nextStep() {
        totalStepsInEpisode = ++stepCounter;
        return stepCounter;
    }

    public static int getStepCounter() {
        return stepCounter;
    }

    public static void beginPlacementStep(int step,
                                          PlacementRequest placementRequest,
                                          Application app,
                                          String microservice,
                                          List<FogDevice> fogDevices,
                                          List<Integer> actionSpaceDeviceIds,
                                          Map<Integer, Map<String, Double>> resourceAvailability,
                                          Map<Integer, Double> cpuLoad,
                                          Map<Integer, Double> ramLoad) throws IOException {
        DqnBridgeConfig.ensureDataDirectory();
        AppModule module = findModule(app, microservice);
        if (module == null) {
            throw new IOException("Module introuvable pour export DQN: " + microservice);
        }

        pendingStep = step;
        pendingRequest = placementRequest;
        pendingApp = app;
        pendingMicroservice = microservice;
        pendingModule = module;
        pendingActionSpace = actionSpaceDeviceIds;
        pendingFogDevices = fogDevices;
        pendingResourceAvailability = resourceAvailability;
        pendingCpuLoad = cpuLoad;
        pendingRamLoad = ramLoad;

        writePredictStateRow(step, placementRequest, app, microservice, module, actionSpaceDeviceIds,
                fogDevices, resourceAvailability, cpuLoad, ramLoad);
    }

    public static int requestAction(int step, List<Integer> actionSpaceDeviceIds, List<FogDevice> fogDevices,
                                    Map<Integer, Map<String, Double>> resourceAvailability,
                                    Map<Integer, Double> cpuLoad) throws IOException {

        if (DqnBridgeConfig.isInvokePython()) {
            Integer actionFromServer = DqnPredictServer.predict(currentEpisode, step);
            if (actionFromServer != null && actionFromServer >= 0 && actionFromServer < actionSpaceDeviceIds.size()) {
                return actionFromServer;
            }
        }

        int fallback = selectGreedyAction(actionSpaceDeviceIds, resourceAvailability, cpuLoad, fogDevices);
        return fallback;
    }

    public static void completePlacementStep(int actionIndex,
                                             int deviceId,
                                             String deviceName,
                                             String source,
                                             boolean placed) throws IOException {
        if (pendingModule == null || pendingActionSpace == null) {
            return;
        }

        FogDevice chosenDevice = findDevice(pendingFogDevices, deviceId);
        StepMetrics metrics;
        if (DqnBridgeConfig.useRealStepMetricsInterleaved()) {
            metrics = new StepMetrics(0.0, 0.0);
        } else {
            metrics = estimateStepMetrics(chosenDevice, pendingModule, deviceId);
        }

        finishTransitionRow(actionIndex, deviceId, deviceName, source, placed, metrics.latencyMs, metrics.energy);
    }

    /**
     * After DQN action when sim will advance before metrics are known (interleaved mode).
     */
    public static void stagePlacementStepCompletion(int actionIndex,
                                                    int deviceId,
                                                    String deviceName,
                                                    String source,
                                                    boolean placed) {
        stagedActionIndex = actionIndex;
        stagedDeviceId = deviceId;
        stagedDeviceName = deviceName;
        stagedSource = source;
        stagedPlaced = placed;
        hasStagedStep = pendingModule != null && pendingActionSpace != null;
    }

    /**
     * Commit staged step using iFogSim cumulative metric deltas since last snapshot.
     */
    public static void finalizeStagedStepWithSimulationMetrics(double cumulativeLatencyMs,
                                                               double cumulativeEnergy) throws IOException {
        if (!hasStagedStep) {
            return;
        }
        double deltaLat = Math.max(0.0, cumulativeLatencyMs - lastCumulativeLatencyMs);
        double deltaEn = Math.max(0.0, cumulativeEnergy - lastCumulativeEnergy);
        lastCumulativeLatencyMs = cumulativeLatencyMs;
        lastCumulativeEnergy = cumulativeEnergy;

        finishTransitionRow(stagedActionIndex, stagedDeviceId, stagedDeviceName, stagedSource, stagedPlaced,
                deltaLat, deltaEn);
        clearStagedStep();
    }

    private static void finishTransitionRow(int actionIndex,
                                            int deviceId,
                                            String deviceName,
                                            String source,
                                            boolean placed,
                                            double stepLatencyMs,
                                            double stepEnergy) throws IOException {
        boolean isLastStep = false;
        appendTransitionRow(
                currentEpisode,
                pendingStep,
                isLastStep,
                actionIndex,
                deviceId,
                deviceName,
                source,
                stepLatencyMs,
                stepEnergy,
                pendingRequest,
                pendingMicroservice,
                pendingModule,
                pendingActionSpace,
                pendingFogDevices,
                pendingResourceAvailability,
                pendingCpuLoad,
                pendingRamLoad
        );
        clearPending();
    }

    private static void clearStagedStep() {
        hasStagedStep = false;
    }

    public static void exportReward(double totalLatencyMs, double totalEnergy, int placementDecisions) throws IOException {
        DqnBridgeConfig.ensureDataDirectory();
        markLastTransitionDone();

        boolean writeHeader = !new File(DqnBridgeConfig.REWARD_FILE).exists()
                || new File(DqnBridgeConfig.REWARD_FILE).length() == 0;

        double reward = -(DqnBridgeConfig.REWARD_LATENCY_WEIGHT * totalLatencyMs
                + DqnBridgeConfig.REWARD_ENERGY_WEIGHT * totalEnergy);

        try (BufferedWriter writer = new BufferedWriter(new FileWriter(DqnBridgeConfig.REWARD_FILE, true))) {
            if (writeHeader) {
                writer.write("episode,steps,latency_ms,energy,reward");
                writer.newLine();
            }
            writer.write(String.format(Locale.US, "%d,%d,%.4f,%.4f,%.4f",
                    currentEpisode, placementDecisions, totalLatencyMs, totalEnergy, reward));
            writer.newLine();
        }

        if (DqnBridgeConfig.isInvokePython()) {
            DqnPredictServer.endEpisode();
        }
    }

    private static void markLastTransitionDone() throws IOException {
        File file = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.TRANSITIONS_FILE);
        if (!file.exists() || file.length() == 0) {
            return;
        }

        List<String> lines = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = reader.readLine()) != null) {
                lines.add(line);
            }
        }
        if (lines.size() < 2) {
            return;
        }

        String lastLine = lines.get(lines.size() - 1);
        String[] parts = lastLine.split(",", -1);
        if (parts.length < 4) {
            return;
        }

        int lastEpisode = Integer.parseInt(parts[0].trim());
        if (lastEpisode != currentEpisode) {
            return;
        }

        parts[2] = "1";
        lines.set(lines.size() - 1, String.join(",", parts));

        try (BufferedWriter writer = new BufferedWriter(new FileWriter(file, false))) {
            for (String line : lines) {
                writer.write(line);
                writer.newLine();
            }
        }
    }

    private static void writePredictStateRow(int step,
                                             PlacementRequest placementRequest,
                                             Application app,
                                             String microservice,
                                             AppModule module,
                                             List<Integer> actionSpaceDeviceIds,
                                             List<FogDevice> fogDevices,
                                             Map<Integer, Map<String, Double>> resourceAvailability,
                                             Map<Integer, Double> cpuLoad,
                                             Map<Integer, Double> ramLoad) throws IOException {
        File predictFile = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.PREDICT_STATE_FILE);
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(predictFile, false))) {
            writer.write(buildTransitionHeader(actionSpaceDeviceIds.size()));
            writer.newLine();

            StringBuilder row = new StringBuilder();
            row.append(currentEpisode).append(',');
            row.append(step).append(',');
            row.append(0).append(',');
            row.append(-1).append(',');
            row.append(-1).append(',');
            row.append("pending").append(',');
            row.append("predict").append(',');
            row.append(0.0).append(',');
            row.append(0.0).append(',');
            row.append(buildStateColumns(currentEpisode, step, 0, placementRequest, microservice, module,
                    actionSpaceDeviceIds, fogDevices, resourceAvailability, cpuLoad, ramLoad));
            writer.write(row.toString());
            writer.newLine();
        }
    }

    private static void appendTransitionRow(int episode,
                                            int step,
                                            boolean done,
                                            int actionIndex,
                                            int deviceId,
                                            String deviceName,
                                            String source,
                                            double stepLatencyMs,
                                            double stepEnergy,
                                            PlacementRequest placementRequest,
                                            String microservice,
                                            AppModule module,
                                            List<Integer> actionSpaceDeviceIds,
                                            List<FogDevice> fogDevices,
                                            Map<Integer, Map<String, Double>> resourceAvailability,
                                            Map<Integer, Double> cpuLoad,
                                            Map<Integer, Double> ramLoad) throws IOException {
        File transitionsFile = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.TRANSITIONS_FILE);
        ensureTransitionSchema(transitionsFile, actionSpaceDeviceIds.size());

        boolean writeHeader = !transitionsFile.exists() || transitionsFile.length() == 0;
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(transitionsFile, true))) {
            if (writeHeader) {
                writer.write(buildTransitionHeader(actionSpaceDeviceIds.size()));
                writer.newLine();
            }

            StringBuilder row = new StringBuilder();
            row.append(episode).append(',');
            row.append(step).append(',');
            row.append(done ? 1 : 0).append(',');
            row.append(actionIndex).append(',');
            row.append(deviceId).append(',');
            row.append(deviceName).append(',');
            row.append(source).append(',');
            row.append(formatDouble(stepLatencyMs)).append(',');
            row.append(formatDouble(stepEnergy)).append(',');
            row.append(buildStateColumns(episode, step, done ? 1 : 0, placementRequest, microservice, module,
                    actionSpaceDeviceIds, fogDevices, resourceAvailability, cpuLoad, ramLoad));
            writer.write(row.toString());
            writer.newLine();
        }
    }

    private static String buildTransitionHeader(int actionSpaceSize) {
        StringBuilder header = new StringBuilder();
        header.append("episode,step,done,action_index,device_id,device_name,source,step_latency_ms,step_energy");
        header.append(",pr_id,app_id,microservice,module_mips,module_ram,gateway_device_id,action_space_size");
        for (int i = 0; i < actionSpaceSize; i++) {
            header.append(",node_").append(i).append("_id");
            header.append(",node_").append(i).append("_name");
            header.append(",node_").append(i).append("_mips");
            header.append(",node_").append(i).append("_ram");
            header.append(",node_").append(i).append("_cpu_util");
            header.append(",node_").append(i).append("_ram_util");
            header.append(",node_").append(i).append("_module_count");
            header.append(",node_").append(i).append("_free_cpu");
            header.append(",node_").append(i).append("_free_ram");
            header.append(",node_").append(i).append("_uplink_latency");
            header.append(",node_").append(i).append("_rate_per_mips");
            header.append(",node_").append(i).append("_energy");
        }
        return header.toString();
    }

    private static String buildStateColumns(int episode,
                                            int step,
                                            int doneFlag,
                                            PlacementRequest placementRequest,
                                            String microservice,
                                            AppModule module,
                                            List<Integer> actionSpaceDeviceIds,
                                            List<FogDevice> fogDevices,
                                            Map<Integer, Map<String, Double>> resourceAvailability,
                                            Map<Integer, Double> cpuLoad,
                                            Map<Integer, Double> ramLoad) {
        StringBuilder row = new StringBuilder();
        row.append(placementRequest.getPlacementRequestId()).append(',');
        row.append(placementRequest.getApplicationId()).append(',');
        row.append(microservice).append(',');
        row.append(module.getMips()).append(',');
        row.append(module.getRam()).append(',');
        row.append(placementRequest.getGatewayDeviceId()).append(',');
        row.append(actionSpaceDeviceIds.size());

        for (int deviceId : actionSpaceDeviceIds) {
            FogDevice device = findDevice(fogDevices, deviceId);
            Map<String, Double> resources = resourceAvailability.get(deviceId);
            double totalCpu = resources != null ? resources.getOrDefault(ControllerComponent.CPU, 0.0) : 0.0;
            double totalRam = resources != null ? resources.getOrDefault(ControllerComponent.RAM, 0.0) : 0.0;
            double usedCpu = cpuLoad.getOrDefault(deviceId, 0.0);
            double usedRam = ramLoad.getOrDefault(deviceId, 0.0);
            double cpuUtil = totalCpu > 0 ? usedCpu / totalCpu : 0.0;
            double ramUtil = totalRam > 0 ? usedRam / totalRam : 0.0;
            int moduleCount = device != null && device.getVmList() != null ? device.getVmList().size() : 0;

            row.append(',').append(deviceId);
            row.append(',').append(device != null ? device.getName() : "n/a");
            row.append(',').append(totalCpu);
            row.append(',').append(totalRam);
            row.append(',').append(formatDouble(cpuUtil));
            row.append(',').append(formatDouble(ramUtil));
            row.append(',').append(moduleCount);
            row.append(',').append(formatDouble(totalCpu - usedCpu));
            row.append(',').append(formatDouble(totalRam - usedRam));
            row.append(',').append(formatDouble(effectiveUplinkLatency(device)));
            row.append(',').append(formatDouble(device != null ? device.getRatePerMips() : 0.0));
            row.append(',').append(formatDouble(device != null ? device.getEnergyConsumption() : 0.0));
        }
        return row.toString();
    }

    public static StepMetrics estimateStepMetrics(FogDevice device, AppModule module, int deviceId) {
        if (device == null || module == null) {
            return new StepMetrics(0.0, 0.0);
        }

        double uplinkLatency = effectiveUplinkLatency(device);
        double moduleMips = module.getMips();
        double hostMips = device.getHost() != null ? device.getHost().getTotalMips() : moduleMips;
        double cpuUtil = estimateCpuUtilization(device, deviceId, moduleMips);

        // Proxy latence sensible a la charge (evite de sous-estimer les noeuds satures).
        double processingMs = (moduleMips / Math.max(hostMips, 1.0)) * 100.0 * (1.0 + cpuUtil);
        double latencyMs = uplinkLatency + processingMs + (cpuUtil * 10.0);

        // Energie : powerWatts depend deja de cpuUtil -> pas de facteur (1+cpuUtil).
        double processingTimeSec = moduleMips / Math.max(hostMips, 1.0);
        double powerWatts = estimatePowerWatts(device, cpuUtil);
        double energy = powerWatts * processingTimeSec;

        return new StepMetrics(latencyMs, energy);
    }

    private static double effectiveUplinkLatency(FogDevice device) {
        if (device == null) {
            return 0.0;
        }
        if (device.getName() != null && device.getName().equalsIgnoreCase("cloud")) {
            return DqnBridgeConfig.CLOUD_LATENCY_PROXY_MS;
        }
        return device.getUplinkLatency();
    }

    private static double estimateCpuUtilization(FogDevice device, int deviceId, double moduleMips) {
        double totalCpu = 0.0;
        if (pendingResourceAvailability != null) {
            Map<String, Double> resources = pendingResourceAvailability.get(deviceId);
            if (resources != null) {
                totalCpu = resources.getOrDefault(ControllerComponent.CPU, 0.0);
            }
        }
        if (totalCpu <= 0.0 && device != null && device.getHost() != null) {
            totalCpu = device.getHost().getTotalMips();
        }

        double usedCpu = pendingCpuLoad != null ? pendingCpuLoad.getOrDefault(deviceId, 0.0) : 0.0;
        return Math.min(1.0, (usedCpu + moduleMips) / Math.max(totalCpu, 1.0));
    }

    private static double estimatePowerWatts(FogDevice device, double cpuUtil) {
        if (device != null && device.getHost() != null) {
            PowerModel powerModel = device.getHost().getPowerModel();
            if (powerModel != null) {
                return powerModel.getPower(cpuUtil);
            }
        }
        return fallbackPowerWatts(device, cpuUtil);
    }

    private static double fallbackPowerWatts(FogDevice device, double cpuUtil) {
        double busyPower;
        double idlePower;
        String name = device != null ? device.getName() : "";
        if (name != null && name.equalsIgnoreCase("cloud")) {
            busyPower = ResourceProfile.CLOUD_BUSY_POWER;
            idlePower = ResourceProfile.CLOUD_IDLE_POWER;
        } else if (name != null && name.startsWith("gateway")) {
            busyPower = ResourceProfile.GATEWAY_BUSY_POWER;
            idlePower = ResourceProfile.GATEWAY_IDLE_POWER;
        } else {
            busyPower = ResourceProfile.FCL_BUSY_POWER;
            idlePower = ResourceProfile.FCL_IDLE_POWER;
        }
        return new FogLinearPowerModel(busyPower, idlePower).getPower(cpuUtil);
    }

    private static int resolveNextEpisodeNumber() throws IOException {
        File rewardFile = DqnBridgeConfig.resolveProjectFile(DqnBridgeConfig.REWARD_FILE);
        if (!rewardFile.exists()) {
            return 1;
        }
        int completedEpisodes = 0;
        try (BufferedReader reader = new BufferedReader(new FileReader(rewardFile))) {
            String line;
            boolean headerSkipped = false;
            while ((line = reader.readLine()) != null) {
                if (!headerSkipped) {
                    headerSkipped = true;
                    continue;
                }
                if (!line.trim().isEmpty()) {
                    completedEpisodes++;
                }
            }
        }
        return completedEpisodes + 1;
    }

    private static void ensureTransitionSchema(File transitionsFile, int actionSpaceSize) throws IOException {
        if (!transitionsFile.exists() || transitionsFile.length() == 0) {
            return;
        }

        String headerLine;
        try (BufferedReader reader = new BufferedReader(new FileReader(transitionsFile))) {
            headerLine = reader.readLine();
        }

        if (headerLine != null && headerLine.contains("step_latency_ms") && headerLine.contains("action_index")) {
            return;
        }

        File legacy = new File(transitionsFile.getParentFile(), transitionsFile.getName() + ".legacy");
        if (legacy.exists()) {
            legacy.delete();
        }
        if (!transitionsFile.renameTo(legacy)) {
            throw new IOException("Impossible de migrer l'ancien transitions.csv vers " + legacy.getAbsolutePath());
        }
        System.out.println("DQN: ancien transitions.csv migre vers " + legacy.getName());
    }

    private static int selectGreedyAction(List<Integer> actionSpaceDeviceIds,
                                          Map<Integer, Map<String, Double>> resourceAvailability,
                                          Map<Integer, Double> cpuLoad,
                                          List<FogDevice> fogDevices) {
        int bestIndex = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        double moduleMips = pendingModule != null ? pendingModule.getMips() : 0.0;
        double moduleRam = pendingModule != null ? pendingModule.getRam() : 0.0;

        for (int i = 0; i < actionSpaceDeviceIds.size(); i++) {
            int deviceId = actionSpaceDeviceIds.get(i);
            Map<String, Double> resources = resourceAvailability.get(deviceId);
            if (resources == null) {
                continue;
            }
            double availableCpu = resources.getOrDefault(ControllerComponent.CPU, 0.0);
            double availableRam = resources.getOrDefault(ControllerComponent.RAM, 0.0);
            double usedCpu = cpuLoad.getOrDefault(deviceId, 0.0);
            double usedRam = pendingRamLoad != null ? pendingRamLoad.getOrDefault(deviceId, 0.0) : 0.0;
            double freeCpu = availableCpu - usedCpu;
            double freeRam = availableRam - usedRam;
            if (freeCpu < moduleMips || freeRam < moduleRam) {
                continue;
            }
            double cpuUtil = availableCpu > 0 ? usedCpu / availableCpu : 0.0;

            FogDevice device = findDevice(fogDevices, deviceId);
            double uplinkLatency = effectiveUplinkLatency(device);
            double powerWatts = estimatePowerWatts(device, Math.min(1.0, (usedCpu + moduleMips) / Math.max(availableCpu, 1.0)));
            boolean isCloud = device != null && device.getName() != null
                    && device.getName().equalsIgnoreCase("cloud");

            double score = freeCpu
                    - 0.5 * cpuUtil
                    - 3.0 * uplinkLatency
                    - 0.08 * powerWatts
                    - (isCloud ? 5000.0 : 0.0);

            if (score > bestScore) {
                bestScore = score;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private static void clearPending() {
        pendingRequest = null;
        pendingApp = null;
        pendingMicroservice = null;
        pendingModule = null;
        pendingActionSpace = null;
        pendingFogDevices = null;
        pendingResourceAvailability = null;
        pendingCpuLoad = null;
        pendingRamLoad = null;
        pendingStep = 0;
    }

    private static String formatDouble(double value) {
        return String.format(Locale.US, "%.4f", value);
    }

    private static AppModule findModule(Application app, String microservice) {
        for (AppModule module : app.getModules()) {
            if (module.getName().equals(microservice)) {
                return module;
            }
        }
        return null;
    }

    private static FogDevice findDevice(List<FogDevice> fogDevices, int deviceId) {
        for (FogDevice device : fogDevices) {
            if (device.getId() == deviceId) {
                return device;
            }
        }
        return null;
    }

    public static List<Integer> buildActionSpace(List<Integer> sortedFogCandidateIds, FogDevice cloud) {
        List<Integer> actionSpace = new ArrayList<>(sortedFogCandidateIds);
        if (cloud != null) {
            actionSpace.add(cloud.getId());
        }
        return actionSpace;
    }

    public static void clearEpisodeFiles() throws IOException {
        DqnBridgeConfig.ensureDataDirectory();
        deleteIfExists(DqnBridgeConfig.TRANSITIONS_FILE);
        deleteIfExists(DqnBridgeConfig.PREDICT_STATE_FILE);
    }

    private static void deleteIfExists(String path) {
        File file = DqnBridgeConfig.resolveProjectFile(path);
        if (file.exists() && !file.delete()) {
            try (BufferedWriter writer = new BufferedWriter(new FileWriter(file, false))) {
                writer.write("");
            } catch (IOException ignored) {
            }
        }
    }

    public static final class StepMetrics {
        public final double latencyMs;
        public final double energy;

        public StepMetrics(double latencyMs, double energy) {
            this.latencyMs = latencyMs;
            this.energy = energy;
        }
    }
}
