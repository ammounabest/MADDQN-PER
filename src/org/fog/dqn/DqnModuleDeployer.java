package org.fog.dqn;

import org.apache.commons.math3.util.Pair;
import org.cloudbus.cloudsim.core.CloudSim;
import org.fog.application.AppModule;
import org.fog.application.Application;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.placement.ClusteredMicroservicePlacementLogic;
import org.fog.placement.MicroservicesController;
import org.fog.utils.FogEvents;
import org.fog.utils.MicroservicePlacementConfig;
import org.fog.utils.ModuleLaunchConfig;
import org.json.simple.JSONObject;

import java.util.List;
import java.util.Map;

/**
 * Deploy a single module during interleaved DQN placement (STATIC mode).
 */
public final class DqnModuleDeployer {

    private DqnModuleDeployer() {
    }

    public static void deployModule(MicroservicesController controller,
                                    ClusteredMicroservicePlacementLogic placementLogic,
                                    PlacementRequest placementRequest,
                                    Application application,
                                    String microserviceName,
                                    int deviceId) {
        if (MicroservicePlacementConfig.SIMULATION_MODE != "STATIC") {
            return;
        }

        MicroserviceFogDevice host = (MicroserviceFogDevice) CloudSim.getEntity(deviceId);
        if (host == null) {
            return;
        }

        sendNow(deviceId, FogEvents.ACTIVE_APP_UPDATE, application);
        sendNow(deviceId, FogEvents.APP_SUBMIT, application);
        AppModule module = application.getModuleByName(microserviceName);
        sendNow(deviceId, FogEvents.LAUNCH_MODULE, new AppModule(module));
        ModuleLaunchConfig launchConfig = new ModuleLaunchConfig(module, 1);
        sendNow(deviceId, FogEvents.LAUNCH_MODULE_INSTANCE, launchConfig);

        Map<String, Integer> placementMap = placementRequest.getPlacedMicroservices();
        Map<String, Integer> mapped = placementLogic.getMappedMicroservices()
                .get(placementRequest.getPlacementRequestId());
        if (mapped == null) {
            mapped = placementMap;
        }

        List<Integer> clientDevices = placementLogic.getClientServiceNodeIds(
                application, microserviceName, placementMap, mapped);
        for (int clientDeviceId : clientDevices) {
            JSONObject serviceDiscoveryAdd = new JSONObject();
            serviceDiscoveryAdd.put("service data", new Pair<>(microserviceName, deviceId));
            serviceDiscoveryAdd.put("action", "ADD");
            sendNow(clientDeviceId, FogEvents.UPDATE_SERVICE_DISCOVERY, serviceDiscoveryAdd);
        }
    }

    private static void sendNow(int entityId, FogEvents tag, Object data) {
        CloudSim.send(entityId, entityId, 0.0, tag, data);
    }
}
