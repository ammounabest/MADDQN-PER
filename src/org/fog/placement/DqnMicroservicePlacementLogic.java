package org.fog.placement;

import org.fog.application.Application;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.entities.FogDevice;
import org.fog.entities.PlacementRequest;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * DQN-based placement: exports transitions.csv, requests action from Python DQN.
 * With {@link DqnBridgeConfig#useRealStepMetricsInterleaved()}, step metrics are iFogSim deltas
 * (see {@link org.fog.dqn.DqnInterleavedCoordinator}); otherwise {@code estimateStepMetrics()} proxy.
 */
public class DqnMicroservicePlacementLogic extends DomainMicroservicePlacementLogic {

    public static final class InterleavedSession {
        private final List<PlacementRequest> placementRequests;
        private int prIndex;
        private boolean currentPrInitialized;
        private List<Integer> currentActionSpace = new ArrayList<>();

        private InterleavedSession(List<PlacementRequest> placementRequests) {
            this.placementRequests = new ArrayList<>(placementRequests);
        }
    }

    public static final class InterleavedStepOutcome {
        public final PlacementRequest placementRequest;
        public final Application application;
        public final String microserviceName;
        public final int deviceId;
        public final boolean deploy;

        public InterleavedStepOutcome(PlacementRequest placementRequest, Application application,
                                      String microserviceName, int deviceId, boolean deploy) {
            this.placementRequest = placementRequest;
            this.application = application;
            this.microserviceName = microserviceName;
            this.deviceId = deviceId;
            this.deploy = deploy;
        }
    }

    public DqnMicroservicePlacementLogic(int fonID) {
        super(fonID);
    }

    @Override
    public void mapModules() {
        if (DqnBridgeConfig.useRealStepMetricsInterleaved()) {
            // Full placement handled by DqnInterleavedCoordinator during simulation.
            return;
        }
        runBatchMapModules();
    }

    public InterleavedSession startInterleavedSession(List<PlacementRequest> prs) {
        return new InterleavedSession(prs);
    }

    public void bindControllerContext(List<FogDevice> devices,
                                      Map<String, Application> apps,
                                      Map<Integer, Map<String, Double>> resources,
                                      List<PlacementRequest> prs) {
        this.fogDevices = devices;
        this.applicationInfo = apps;
        this.resourceAvailability = resources;
        this.placementRequests = new ArrayList<>(prs);
        initializeRunState(devices);
        initResourceLoadTracking();
        DqnCsvBridge.reset();
        if (!DqnBridgeConfig.isActive()) {
            DqnBridgeConfig.enableForRun();
        }
    }

    public InterleavedStepOutcome runNextInterleavedStep(InterleavedSession session) {
        while (session.prIndex < session.placementRequests.size()) {
            PlacementRequest placementRequest = session.placementRequests.get(session.prIndex);
            Application app = applicationInfo.get(placementRequest.getApplicationId());

            if (!session.currentPrInitialized) {
                mappedMicroservices.put(placementRequest.getPlacementRequestId(),
                        new HashMap<>(placementRequest.getPlacedMicroservices()));
                placeSpecialModules(placementRequest, app);
                List<Integer> fogCandidates = sortByFogIndex(getFogCandidates(placementRequest));
                FogDevice cloud = findCloudDevice();
                session.currentActionSpace = DqnCsvBridge.buildActionSpace(fogCandidates, cloud);
                session.currentPrInitialized = true;
            }

            List<String> modulesToPlace = getModulesToPlace(
                    mappedMicroservices.get(placementRequest.getPlacementRequestId()).keySet(), app);
            if (modulesToPlace.isEmpty()) {
                updateGatewayFogAssociation(placementRequest);
                session.prIndex++;
                session.currentPrInitialized = false;
                continue;
            }

            String microservice = modulesToPlace.get(0);
            PlacementAttempt attempt = placeOneModuleViaDqn(
                    placementRequest, app, microservice, session.currentActionSpace,
                    DqnBridgeConfig.useRealStepMetricsInterleaved());

            if (!attempt.placed) {
                return new InterleavedStepOutcome(placementRequest, app, microservice, -1, false);
            }
            return new InterleavedStepOutcome(
                    placementRequest, app, microservice, attempt.deviceId, true);
        }
        return null;
    }

    public void finishInterleavedSession() {
        postProcessing();
    }

    private void runBatchMapModules() {
        initResourceLoadTracking();
        DqnCsvBridge.reset();

        if (!DqnBridgeConfig.isActive()) {
            DqnBridgeConfig.enableForRun();
        }

        try {
            if (DqnBridgeConfig.isClearEpisodeFilesPerRun()) {
                DqnCsvBridge.clearEpisodeFiles();
            }
            DqnCsvBridge.beginEpisode();
            System.out.println("DQN episode " + DqnCsvBridge.getCurrentEpisode()
                    + " (epsilon via data/dqn_session.json, metrics proxy)");
        } catch (Exception e) {
            System.out.println("DQN: impossible d'initialiser l'episode -> " + e.getMessage());
        }

        for (PlacementRequest placementRequest : placementRequests) {
            mappedMicroservices.put(placementRequest.getPlacementRequestId(),
                    new HashMap<>(placementRequest.getPlacedMicroservices()));

            Application app = applicationInfo.get(placementRequest.getApplicationId());
            placeSpecialModules(placementRequest, app);

            List<Integer> fogCandidates = sortByFogIndex(getFogCandidates(placementRequest));
            FogDevice cloud = findCloudDevice();
            List<Integer> actionSpace = DqnCsvBridge.buildActionSpace(fogCandidates, cloud);

            int placementComplete = 0;
            while (placementComplete == 0) {
                List<String> modulesToPlace = getModulesToPlace(
                        mappedMicroservices.get(placementRequest.getPlacementRequestId()).keySet(), app);
                if (modulesToPlace.isEmpty()) {
                    placementComplete = 1;
                    continue;
                }

                List<String> placed = new ArrayList<>();
                for (String microservice : modulesToPlace) {
                    PlacementAttempt attempt = placeOneModuleViaDqn(
                            placementRequest, app, microservice, actionSpace, false);
                    if (attempt.placed) {
                        placed.add(microservice);
                    } else if (tryPlaceOnCloud(placementRequest, app, microservice)) {
                        placed.add(microservice);
                    }
                }

                for (String moduleName : placed) {
                    modulesToPlace.remove(moduleName);
                }
                if (placed.isEmpty()) {
                    for (String microservice : new ArrayList<>(modulesToPlace)) {
                        if (forcePlaceOnAnyComputeNode(placementRequest, app, microservice)) {
                            placed.add(microservice);
                        }
                    }
                }
                if (placed.isEmpty()) {
                    System.out.println("DQN placement: could not place remaining modules for PR "
                            + placementRequest.getPlacementRequestId());
                    placementComplete = 1;
                }
            }

            updateGatewayFogAssociation(placementRequest);
        }
    }

    private static final class PlacementAttempt {
        final boolean placed;
        final int actionIndex;
        final int deviceId;
        final String deviceName;
        final String source;
        final boolean deferMetrics;

        PlacementAttempt(boolean placed, int actionIndex, int deviceId, String deviceName,
                         String source, boolean deferMetrics) {
            this.placed = placed;
            this.actionIndex = actionIndex;
            this.deviceId = deviceId;
            this.deviceName = deviceName;
            this.source = source;
            this.deferMetrics = deferMetrics;
        }
    }

    private PlacementAttempt placeOneModuleViaDqn(PlacementRequest placementRequest, Application app,
                                                  String microservice, List<Integer> actionSpace,
                                                  boolean deferMetrics) {
        try {
            int step = DqnCsvBridge.nextStep();
            DqnCsvBridge.beginPlacementStep(step, placementRequest, app, microservice, fogDevices, actionSpace,
                    resourceAvailability, getCurrentCpuLoad(), getCurrentRamLoad());

            int actionIndex = DqnCsvBridge.requestAction(step, actionSpace, fogDevices,
                    resourceAvailability, getCurrentCpuLoad());

            int deviceId = actionSpace.get(actionIndex);
            String deviceName = resolveDeviceName(deviceId);
            String source = DqnBridgeConfig.isInvokePython() ? "dqn" : "greedy_fallback";

            if (tryPlaceModule(placementRequest, app, microservice, deviceId)) {
                recordStepCompletion(actionIndex, deviceId, deviceName, source, true, deferMetrics);
                return new PlacementAttempt(true, actionIndex, deviceId, deviceName, source, deferMetrics);
            }

            for (int device : actionSpace) {
                FogDevice candidate = findDeviceById(device);
                if (candidate != null && candidate.getName() != null
                        && candidate.getName().equalsIgnoreCase("cloud")) {
                    continue;
                }
                if (tryPlaceModule(placementRequest, app, microservice, device)) {
                    int idx = actionSpace.indexOf(device);
                    String placedName = candidate != null ? candidate.getName() : "n/a";
                    recordStepCompletion(idx, device, placedName, "fallback_ff", true, deferMetrics);
                    return new PlacementAttempt(true, idx, device, placedName, "fallback_ff", deferMetrics);
                }
            }

            for (int device : actionSpace) {
                if (tryPlaceModule(placementRequest, app, microservice, device)) {
                    int idx = actionSpace.indexOf(device);
                    String name = resolveDeviceName(device);
                    recordStepCompletion(idx, device, name, "fallback_cloud", true, deferMetrics);
                    return new PlacementAttempt(true, idx, device, name, "fallback_cloud", deferMetrics);
                }
            }

            if (forcePlaceOnAnyComputeNode(placementRequest, app, microservice)) {
                int forcedDevice = placementRequest.getPlacedMicroservices().get(microservice);
                String name = resolveDeviceName(forcedDevice);
                recordStepCompletion(actionIndex, forcedDevice, name, "force", true, deferMetrics);
                return new PlacementAttempt(true, actionIndex, forcedDevice, name, "force", deferMetrics);
            }

            recordStepCompletion(actionIndex, deviceId, deviceName, source + "_failed", false, deferMetrics);
            return new PlacementAttempt(false, actionIndex, deviceId, deviceName, source, deferMetrics);
        } catch (Exception e) {
            System.out.println("DQN bridge error for " + microservice + ": " + e.getMessage());
            return new PlacementAttempt(false, -1, -1, "n/a", "error", deferMetrics);
        }
    }

    private void recordStepCompletion(int actionIndex, int deviceId, String deviceName,
                                      String source, boolean placed, boolean deferMetrics) throws Exception {
        if (deferMetrics) {
            DqnCsvBridge.stagePlacementStepCompletion(actionIndex, deviceId, deviceName, source, placed);
        } else {
            DqnCsvBridge.completePlacementStep(actionIndex, deviceId, deviceName, source, placed);
        }
    }

    private String resolveDeviceName(int deviceId) {
        for (FogDevice device : fogDevices) {
            if (device.getId() == deviceId) {
                return device.getName();
            }
        }
        return "n/a";
    }

    private FogDevice findDeviceById(int deviceId) {
        for (FogDevice device : fogDevices) {
            if (device.getId() == deviceId) {
                return device;
            }
        }
        return null;
    }

    private List<Integer> sortByFogIndex(List<Integer> deviceIds) {
        List<Integer> sorted = new ArrayList<>(deviceIds);
        sorted.sort(new Comparator<Integer>() {
            @Override
            public int compare(Integer id1, Integer id2) {
                return Integer.compare(extractFogIndex(id1), extractFogIndex(id2));
            }
        });
        return sorted;
    }

    private int extractFogIndex(int deviceId) {
        for (FogDevice device : fogDevices) {
            if (device.getId() == deviceId) {
                String name = device.getName();
                if (name != null && name.startsWith("fog")) {
                    try {
                        return Integer.parseInt(name.substring(3));
                    } catch (NumberFormatException ignored) {
                        return Integer.MAX_VALUE;
                    }
                }
                return Integer.MAX_VALUE;
            }
        }
        return Integer.MAX_VALUE;
    }
}
