package org.fog.dqn;

import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEvent;
import org.fog.application.Application;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.placement.DqnMicroservicePlacementLogic;
import org.fog.placement.MicroservicesController;
import org.fog.placement.MicroservicesMobilityClusteringController;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.FogEvents;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Event-driven DQN placement: one module per step, simulation warmup, real iFogSim delta metrics.
 */
public final class DqnInterleavedCoordinator {

    private static DqnMicroservicePlacementLogic placementLogic;
    private static DqnMicroservicePlacementLogic.InterleavedSession session;
    private static MicroservicesController controller;
    private static int placementFonId = -1;

    private DqnInterleavedCoordinator() {
    }

    public static boolean isEnabledFor(int placementLogicId) {
        return DqnBridgeConfig.useRealStepMetricsInterleaved()
                && placementLogicId == PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT;
    }

    public static void scheduleStart(MicroservicesMobilityClusteringController ctrl, int primaryFonId) {
        controller = ctrl;
        placementFonId = primaryFonId;
        CloudSim.send(ctrl.getId(), ctrl.getId(), 0.0, FogEvents.DQN_INTERLEAVED_STEP, null);
    }

    public static void handleEvent(SimEvent ev) {
        if (controller == null) {
            return;
        }
        if (ev.getTag() == FogEvents.DQN_INTERLEAVED_STEP) {
            onPlacementStep();
        } else if (ev.getTag() == FogEvents.DQN_INTERLEAVED_MEASURE) {
            onMeasureMetrics();
        }
    }

    private static void onPlacementStep() {
        ensureLogic();

        if (session == null) {
            try {
                if (DqnBridgeConfig.isClearEpisodeFilesPerRun()) {
                    DqnCsvBridge.clearEpisodeFiles();
                }
                DqnCsvBridge.beginEpisode();
                System.out.println("DQN episode " + DqnCsvBridge.getCurrentEpisode()
                        + " (interleaved — metriques iFogSim reelles par step)");
            } catch (IOException e) {
                System.out.println("DQN interleaved init failed: " + e.getMessage());
                return;
            }

            List<PlacementRequest> prs = new ArrayList<>(controller.getPlacementRequestDelayMap().keySet());
            MicroserviceFogDevice fon = (MicroserviceFogDevice) CloudSim.getEntity(placementFonId);
            placementLogic.bindControllerContext(
                    fon.getControllerComponent().getFogDeviceList(),
                    fon.getControllerComponent().getApplicationInfoMap(),
                    fon.getControllerComponent().getResourceAvailabilityMap(),
                    prs);
            session = placementLogic.startInterleavedSession(prs);
        }

        DqnMicroservicePlacementLogic.InterleavedStepOutcome outcome = placementLogic.runNextInterleavedStep(session);
        if (outcome == null) {
            session = null;
            placementLogic.finishInterleavedSession();
            System.out.println("DQN interleaved placement finished — simulation continues");
            return;
        }

        if (outcome.deploy && outcome.deviceId > 0) {
            DqnModuleDeployer.deployModule(
                    controller,
                    placementLogic,
                    outcome.placementRequest,
                    outcome.application,
                    outcome.microserviceName,
                    outcome.deviceId);
        }

        CloudSim.send(controller.getId(), controller.getId(), DqnBridgeConfig.STEP_METRICS_WARMUP,
                FogEvents.DQN_INTERLEAVED_MEASURE, null);
    }

    private static void onMeasureMetrics() {
        double lat = DqnSimulationMetrics.cumulativeLatencyMs(controller);
        double en = DqnSimulationMetrics.cumulativeEnergy(controller);
        try {
            DqnCsvBridge.finalizeStagedStepWithSimulationMetrics(lat, en);
        } catch (IOException e) {
            System.out.println("DQN finalize step metrics: " + e.getMessage());
        }
        CloudSim.send(controller.getId(), controller.getId(), 0.0, FogEvents.DQN_INTERLEAVED_STEP, null);
    }

    private static void ensureLogic() {
        if (placementLogic != null) {
            return;
        }
        MicroserviceFogDevice fon = (MicroserviceFogDevice) CloudSim.getEntity(placementFonId);
        if (fon == null || fon.getControllerComponent() == null) {
            throw new IllegalStateException("DQN interleaved: FON controller missing id=" + placementFonId);
        }
        if (!(fon.getControllerComponent().getMicroservicePlacementLogic() instanceof DqnMicroservicePlacementLogic)) {
            throw new IllegalStateException("DQN interleaved: placement logic is not DqnMicroservicePlacementLogic");
        }
        placementLogic = (DqnMicroservicePlacementLogic) fon.getControllerComponent().getMicroservicePlacementLogic();
    }
}
