package org.fog.placement;

import org.fog.application.AppEdge;
import org.fog.application.AppModule;
import org.fog.application.Application;
import org.fog.entities.ControllerComponent;
import org.fog.entities.FogDevice;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.entities.Tuple;
import org.fog.utils.Logger;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Places heavy microservices on fog nodes (FON). Gateways remain relays and never host compute modules.
 * Each gateway starts on the nearest fog node; after placement the gateway link can move to the selected fog.
 */
public class DomainMicroservicePlacementLogic extends ClusteredMicroservicePlacementLogic {

    protected Map<Integer, Double> currentRamLoad = new HashMap<>();

    public DomainMicroservicePlacementLogic(int fonID) {
        super(fonID);
    }

    protected void initResourceLoadTracking() {
        currentRamLoad.clear();
        for (FogDevice dev : fogDevices) {
            currentRamLoad.put(dev.getId(), 0.0);
            if (!getCurrentCpuLoad().containsKey(dev.getId())) {
                getCurrentCpuLoad().put(dev.getId(), 0.0);
            }
        }
    }

    protected double getCurrentCpuLoadForDevice(int deviceId) {
        Double load = getCurrentCpuLoad().get(deviceId);
        return load != null ? load : 0.0;
    }

    protected double getCurrentRamLoadForDevice(int deviceId) {
        Double load = getCurrentRamLoad().get(deviceId);
        return load != null ? load : 0.0;
    }

    protected boolean hasSufficientResources(AppModule module, int deviceId) {
        if (!resourceAvailability.containsKey(deviceId)) {
            return false;
        }
        Map<String, Double> resources = resourceAvailability.get(deviceId);
        Double availableCpu = resources.get(ControllerComponent.CPU);
        Double availableRam = resources.get(ControllerComponent.RAM);
        if (availableCpu == null || availableRam == null) {
            return false;
        }
        double requiredMips = module.getMips() + getCurrentCpuLoadForDevice(deviceId);
        double requiredRam = module.getRam() + getCurrentRamLoadForDevice(deviceId);
        return requiredMips <= availableCpu && requiredRam <= availableRam;
    }

    protected void recordResourceUsage(AppModule module, int deviceId) {
        getCurrentCpuLoad().put(deviceId, module.getMips() + getCurrentCpuLoadForDevice(deviceId));
        getCurrentRamLoad().put(deviceId, module.getRam() + getCurrentRamLoadForDevice(deviceId));
    }

    @Override
    public void updateResources(Map<Integer, Map<String, Double>> resourceAvailability) {
        for (int deviceId : currentModuleInstanceNum.keySet()) {
            Map<String, Integer> moduleCount = currentModuleInstanceNum.get(deviceId);
            for (String moduleName : moduleCount.keySet()) {
                Application app = applicationInfo.get(moduleToApp.get(moduleName));
                AppModule module = app.getModuleByName(moduleName);
                double mips = resourceAvailability.get(deviceId).get(ControllerComponent.CPU)
                        - (module.getMips() * moduleCount.get(moduleName));
                resourceAvailability.get(deviceId).put(ControllerComponent.CPU, mips);
                double ram = resourceAvailability.get(deviceId).get(ControllerComponent.RAM)
                        - (module.getRam() * moduleCount.get(moduleName));
                resourceAvailability.get(deviceId).put(ControllerComponent.RAM, ram);
            }
        }
    }

    protected Map<Integer, Double> getCurrentRamLoad() {
        return currentRamLoad;
    }

    @Override
    public void mapModules() {
        initResourceLoadTracking();
        for (PlacementRequest placementRequest : placementRequests) {
            mappedMicroservices.put(placementRequest.getPlacementRequestId(),
                    new HashMap<>(placementRequest.getPlacedMicroservices()));

            Application app = applicationInfo.get(placementRequest.getApplicationId());
            placeSpecialModules(placementRequest, app);

            List<Integer> fogCandidates = getFogCandidates(placementRequest);
            List<Integer> sortedCandidates = sortByAvailableCpu(fogCandidates);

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
                    if (tryPlaceOnCandidates(placementRequest, app, microservice, sortedCandidates)) {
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
                    System.out.println("Fog placement: could not place remaining modules for PR "
                            + placementRequest.getPlacementRequestId());
                    placementComplete = 1;
                }
            }

            updateGatewayFogAssociation(placementRequest);
        }
    }

    @Override
    public void postProcessing() {
        GatewayFogAssociationManager.regenerateRoutingTables(fogDevices);
    }

    protected void placeSpecialModules(PlacementRequest placementRequest, Application app) {
        for (String microservice : app.getSpecialPlacementInfo().keySet()) {
            for (String deviceName : app.getSpecialPlacementInfo().get(microservice)) {
                FogDevice device = getDeviceByName(deviceName);
                if (device == null) {
                    continue;
                }
                if (!tryPlaceModule(placementRequest, app, microservice, device.getId())) {
                    forcePlaceModule(placementRequest, app, microservice, device.getId());
                }
            }
        }
    }

    protected List<Integer> getFogCandidates(PlacementRequest placementRequest) {
        List<Integer> candidates = new ArrayList<>();
        for (FogDevice device : fogDevices) {
            if (isFogComputeTarget(device)) {
                candidates.add(device.getId());
            }
        }
        return candidates;
    }

    protected void updateGatewayFogAssociation(PlacementRequest placementRequest) {
        FogDevice mobile = getDevice(placementRequest.getGatewayDeviceId());
        if (mobile == null) {
            return;
        }

        FogDevice gateway = getDevice(mobile.getParentId());
        if (gateway == null || !gateway.isRelay()) {
            return;
        }

        int targetFogId = resolvePlacementFogNode(placementRequest);
        if (targetFogId <= 0) {
            return;
        }

        FogDevice targetFog = getDevice(targetFogId);
        if (targetFog == null) {
            return;
        }

        GatewayFogAssociationManager.updateGatewayToFog(gateway, targetFog, fogDevices);
        GatewayFogAssociationManager.updateMobileOrchestrator(mobile, targetFogId, fogDevices);
    }

    private int resolvePlacementFogNode(PlacementRequest placementRequest) {
        Map<String, Integer> placed = mappedMicroservices.get(placementRequest.getPlacementRequestId());
        if (placed == null) {
            return -1;
        }

        for (Map.Entry<String, Integer> entry : placed.entrySet()) {
            if ("clientModule".equals(entry.getKey())) {
                continue;
            }
            FogDevice host = getDevice(entry.getValue());
            if (isFogComputeTarget(host)) {
                return host.getId();
            }
        }
        return -1;
    }

    private List<Integer> sortByAvailableCpu(List<Integer> deviceIds) {
        List<Integer> sorted = new ArrayList<>(deviceIds);
        sorted.sort(new Comparator<Integer>() {
            @Override
            public int compare(Integer id1, Integer id2) {
                double free1 = resourceAvailability.get(id1).get(ControllerComponent.CPU) - getCurrentCpuLoad().get(id1);
                double free2 = resourceAvailability.get(id2).get(ControllerComponent.CPU) - getCurrentCpuLoad().get(id2);
                return Double.compare(free2, free1);
            }
        });
        return sorted;
    }

    protected boolean tryPlaceOnCandidates(PlacementRequest placementRequest, Application app, String microservice,
                                         List<Integer> candidates) {
        for (int deviceId : candidates) {
            if (tryPlaceModule(placementRequest, app, microservice, deviceId)) {
                return true;
            }
        }
        return false;
    }

    protected boolean tryPlaceOnCloud(PlacementRequest placementRequest, Application app, String microservice) {
        FogDevice cloud = findCloudDevice();
        if (cloud == null) {
            return forcePlaceOnAnyComputeNode(placementRequest, app, microservice);
        }
        if (tryPlaceModule(placementRequest, app, microservice, cloud.getId())) {
            return true;
        }
        if (forcePlaceModule(placementRequest, app, microservice, cloud.getId())) {
            return true;
        }
        return forcePlaceOnAnyComputeNode(placementRequest, app, microservice);
    }

    protected boolean forcePlaceOnAnyComputeNode(PlacementRequest placementRequest, Application app, String microservice) {
        FogDevice cloud = findCloudDevice();
        if (cloud != null && forcePlaceModule(placementRequest, app, microservice, cloud.getId())) {
            return true;
        }
        for (FogDevice device : fogDevices) {
            if (isFogComputeTarget(device) && forcePlaceModule(placementRequest, app, microservice, device.getId())) {
                return true;
            }
        }
        return false;
    }

    protected boolean forcePlaceModule(PlacementRequest placementRequest, Application app, String microservice, int deviceId) {
        if (app == null) {
            return false;
        }

        FogDevice device = getDevice(deviceId);
        if (device == null || !canHostModule(device, microservice)) {
            return false;
        }

        AppModule module = getModule(microservice, app);
        if (module == null) {
            return false;
        }

        ensureDeviceTrackingInitialized(deviceId);

        System.out.println("Placement force (ressources saturees) de " + microservice + " sur " + device.getName());
        recordResourceUsage(module, deviceId);
        moduleToApp.put(microservice, app.getAppId());

        if (!getCurrentModuleMap().get(deviceId).contains(microservice)) {
            getCurrentModuleMap().get(deviceId).add(microservice);
        }

        mappedMicroservices.get(placementRequest.getPlacementRequestId()).put(microservice, deviceId);

        if (!currentModuleLoadMap.get(deviceId).containsKey(microservice)) {
            currentModuleLoadMap.get(deviceId).put(microservice, module.getMips());
        } else {
            currentModuleLoadMap.get(deviceId).put(microservice,
                    module.getMips() + currentModuleLoadMap.get(deviceId).get(microservice));
        }

        if (!currentModuleInstanceNum.get(deviceId).containsKey(microservice)) {
            currentModuleInstanceNum.get(deviceId).put(microservice, 1);
        } else {
            currentModuleInstanceNum.get(deviceId).put(microservice,
                    currentModuleInstanceNum.get(deviceId).get(microservice) + 1);
        }
        return true;
    }

    protected boolean tryPlaceModule(PlacementRequest placementRequest, Application app, String microservice, int deviceId) {
        FogDevice device = getDevice(deviceId);
        if (device == null || !canHostModule(device, microservice)) {
            return false;
        }

        AppModule module = getModule(microservice, app);
        if (module == null || !hasSufficientResources(module, deviceId)) {
            return false;
        }

        Logger.debug("ModulePlacementDomain", "Placement of operator " + microservice + " on device " + device.getName() + " successful.");
        recordResourceUsage(module, deviceId);
        System.out.println("Placement of operator " + microservice + " on device " + device.getName() + " successful.");

        moduleToApp.put(microservice, app.getAppId());

        if (!getCurrentModuleMap().get(deviceId).contains(microservice)) {
            getCurrentModuleMap().get(deviceId).add(microservice);
        }

        mappedMicroservices.get(placementRequest.getPlacementRequestId()).put(microservice, deviceId);

        if (!currentModuleLoadMap.get(deviceId).containsKey(microservice)) {
            currentModuleLoadMap.get(deviceId).put(microservice, module.getMips());
        } else {
            currentModuleLoadMap.get(deviceId).put(microservice,
                    module.getMips() + currentModuleLoadMap.get(deviceId).get(microservice));
        }

        if (!currentModuleInstanceNum.get(deviceId).containsKey(microservice)) {
            currentModuleInstanceNum.get(deviceId).put(microservice, 1);
        } else {
            currentModuleInstanceNum.get(deviceId).put(microservice,
                    currentModuleInstanceNum.get(deviceId).get(microservice) + 1);
        }
        return true;
    }

    private boolean canHostModule(FogDevice device, String microservice) {
        if ("clientModule".equals(microservice)) {
            return false;
        }
        if (device.isRelay()) {
            return false;
        }
        if (device instanceof MicroserviceFogDevice) {
            String type = ((MicroserviceFogDevice) device).getDeviceType();
            return MicroserviceFogDevice.FON.equals(type) || MicroserviceFogDevice.CLOUD.equals(type);
        }
        return false;
    }

    private boolean isFogComputeTarget(FogDevice device) {
        return device != null
                && !device.isRelay()
                && device instanceof MicroserviceFogDevice
                && MicroserviceFogDevice.FON.equals(((MicroserviceFogDevice) device).getDeviceType());
    }

    private FogDevice getDeviceByName(String deviceName) {
        for (FogDevice f : fogDevices) {
            if (f.getName().equals(deviceName)) {
                return f;
            }
        }
        return null;
    }

    protected FogDevice findCloudDevice() {
        FogDevice cloud = getDeviceByName("cloud");
        if (cloud != null) {
            return cloud;
        }
        for (FogDevice device : fogDevices) {
            if (device instanceof MicroserviceFogDevice
                    && MicroserviceFogDevice.CLOUD.equals(((MicroserviceFogDevice) device).getDeviceType())) {
                return device;
            }
        }
        return null;
    }

    private void ensureDeviceTrackingInitialized(int deviceId) {
        if (!getCurrentCpuLoad().containsKey(deviceId)) {
            getCurrentCpuLoad().put(deviceId, 0.0);
        }
        if (!currentRamLoad.containsKey(deviceId)) {
            currentRamLoad.put(deviceId, 0.0);
        }
        if (!getCurrentModuleMap().containsKey(deviceId)) {
            getCurrentModuleMap().put(deviceId, new ArrayList<String>());
        }
        if (!currentModuleLoadMap.containsKey(deviceId)) {
            currentModuleLoadMap.put(deviceId, new HashMap<String, Double>());
        }
        if (!currentModuleInstanceNum.containsKey(deviceId)) {
            currentModuleInstanceNum.put(deviceId, new HashMap<String, Integer>());
        }
    }

    private AppModule getModule(String moduleName, Application app) {
        for (AppModule appModule : app.getModules()) {
            if (appModule.getName().equals(moduleName)) {
                return appModule;
            }
        }
        return null;
    }

    private FogDevice getDevice(int deviceId) {
        for (FogDevice fogDevice : fogDevices) {
            if (fogDevice.getId() == deviceId) {
                return fogDevice;
            }
        }
        return null;
    }

    protected List<String> getModulesToPlace(Set<String> placedModules, Application app) {
        List<String> modulesToPlace = new ArrayList<>();
        for (AppModule module : app.getModules()) {
            if (placedModules.contains(module.getName())) {
                continue;
            }
            boolean toBePlaced = true;
            for (AppEdge edge : app.getEdges()) {
                if (edge.getSource().equals(module.getName()) && edge.getDirection() == Tuple.DOWN
                        && !placedModules.contains(edge.getDestination())) {
                    toBePlaced = false;
                }
                if (edge.getDestination().equals(module.getName()) && edge.getDirection() == Tuple.UP
                        && !placedModules.contains(edge.getSource())) {
                    toBePlaced = false;
                }
            }
            if (toBePlaced) {
                modulesToPlace.add(module.getName());
            }
        }
        return modulesToPlace;
    }
}
