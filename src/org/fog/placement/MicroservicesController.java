package org.fog.placement;

import org.apache.commons.math3.util.Pair;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.core.SimEvent;
import org.fog.application.AppLoop;
import org.fog.application.AppModule;
import org.fog.application.Application;
import org.fog.entities.*;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.mobilitydata.References;
import org.fog.utils.*;

import java.util.*;

/**
 * Created by Samodha Pallewatta on 7/31/2020.
 */
public class MicroservicesController extends SimEntity {

    protected List<FogDevice> fogDevices;
    protected List<Sensor> sensors;
    protected Map<String, Application> applications = new HashMap<>();
    protected PlacementLogicFactory placementLogicFactory = new PlacementLogicFactory();
    protected Map<PlacementRequest, Integer> placementRequestDelayMap = new HashMap<>();
    protected int placementLogic;

    public Map<PlacementRequest, Integer> getPlacementRequestDelayMap() {
        return placementRequestDelayMap;
    }

    private static String benchmarkPolicyName = null;
    private static String benchmarkResultPath = null;
    private static boolean exitJvmOnSimulationStop = true;

    public static void configureBenchmarkExport(String policyName, String resultPath) {
        benchmarkPolicyName = policyName;
        benchmarkResultPath = resultPath;
    }

    public static void clearBenchmarkExport() {
        benchmarkPolicyName = null;
        benchmarkResultPath = null;
    }

    /** When false, STOP_SIMULATION returns to the caller (e.g. RunDqnMultiEpisode loop). */
    public static void setExitJvmOnSimulationStop(boolean exit) {
        exitJvmOnSimulationStop = exit;
    }

    protected void exitJvmIfConfigured() {
        if (exitJvmOnSimulationStop) {
            System.exit(0);
        }
    }

    public Map<String, Application> getApplicationsMap() {
        return applications;
    }

    public List<FogDevice> getFogDevicesList() {
        return fogDevices;
    }

    protected List<Integer> clustering_levels;

    /**
     * @param name
     * @param fogDevices
     * @param sensors
     * @param applications
     */
    public MicroservicesController(String name, List<FogDevice> fogDevices, List<Sensor> sensors, List<Application> applications, List<Integer> clusterLevels, Double clusterLatency, int placementLogic) {
        super(name);
        this.fogDevices = fogDevices;
        this.sensors = sensors;
        this.clustering_levels = clusterLevels;
        this.placementLogic = placementLogic;
        for (Application app : applications) {
            this.applications.put(app.getAppId(), app);
        }

        init();

    }

    public MicroservicesController(String name, List<FogDevice> fogDevices, List<Sensor> sensors, List<Application> applications, List<Integer> clusterLevels, Double clusterLatency, int placementLogic, Map<Integer, List<FogDevice>> monitored) {
        super(name);
        this.fogDevices = fogDevices;
        this.sensors = sensors;
        this.clustering_levels = clusterLevels;
        this.placementLogic = placementLogic;
        for (Application app : applications) {
            this.applications.put(app.getAppId(), app);
        }
        init(monitored);
    }

    protected void init() {
        connectWithLatencies();

        if (Config.ENABLE_STATIC_CLUSTERING) {
            for (Integer id : clustering_levels)
                createClusterConnections(id, fogDevices, Config.clusteringLatency);
        }
        printClusterConnections();

        initializeControllers(placementLogic);
        generateRoutingTable();
    }

    protected void init(Map<Integer, List<FogDevice>> monitored) {
        connectWithLatencies();

        if (!Config.ENABLE_STATIC_CLUSTERING) {
            for (Integer id : clustering_levels)
                createClusterConnections(id, fogDevices, Config.clusteringLatency);
        }
        printClusterConnections();

        initializeControllers(placementLogic, monitored);
        generateRoutingTable();
    }

    protected void initializeControllers(int placementLogic) {
        for (FogDevice device : fogDevices) {
            LoadBalancer loadBalancer = new RRLoadBalancer();
            MicroserviceFogDevice cdevice = (MicroserviceFogDevice) device;

            //responsible for placement decision making
            if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FON) || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLOUD)) {
                List<FogDevice> monitoredDevices = getDevicesForFON(cdevice);
                MicroservicePlacementLogic microservicePlacementLogic = placementLogicFactory.getPlacementLogic(placementLogic, cdevice.getId());
                cdevice.initializeController(loadBalancer, microservicePlacementLogic, getResourceInfo(monitoredDevices), applications, monitoredDevices);
            } else if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FCN) || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLIENT)) {
                cdevice.initializeController(loadBalancer);
            }
        }
    }

    protected void initializeControllers(int placementLogic, Map<Integer, List<FogDevice>> monitored) {
        for (FogDevice device : fogDevices) {
            LoadBalancer loadBalancer = new RRLoadBalancer();
            MicroserviceFogDevice cdevice = (MicroserviceFogDevice) device;

            //responsible for placement decision making
            if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FON) || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLOUD)) {
                List<FogDevice> monitoredDevices = monitored.get(cdevice.getFonId());
                MicroservicePlacementLogic microservicePlacementLogic = placementLogicFactory.getPlacementLogic(placementLogic, cdevice.getId());
                cdevice.initializeController(loadBalancer, microservicePlacementLogic, getResourceInfo(monitoredDevices), applications, monitoredDevices);
            } else if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FCN) || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLIENT)) {
                cdevice.initializeController(loadBalancer);
            }
        }
    }

    protected FogDevice getFogDeviceById(int id) {
        for (FogDevice f : fogDevices) {
            if (f.getId() == id)
                return f;
        }
        return null;
    }

    protected void generateRoutingTable() {
        Map<Integer, Map<Integer, Integer>> routing = ShortestPathRoutingGenerator.generateRoutingTable(fogDevices);

        for (FogDevice f : fogDevices) {
            ((MicroserviceFogDevice) f).addRoutingTable(routing.get(f.getId()));
        }

    }

    public void startEntity() {
        if (MicroservicePlacementConfig.SIMULATION_MODE == "STATIC")
            initiatePlacementRequestProcessing();
        if (MicroservicePlacementConfig.SIMULATION_MODE == "DYNAMIC")
            initiatePlacementRequestProcessingDynamic();

        if (MicroservicePlacementConfig.ENABLE_RESOURCE_DATA_SHARING) {
            shareResourceDataAmongClusterNodes();
        }

        send(getId(), Config.RESOURCE_MANAGE_INTERVAL, FogEvents.CONTROLLER_RESOURCE_MANAGE);

        send(getId(), Config.MAX_SIMULATION_TIME, FogEvents.STOP_SIMULATION);
    }

    protected void shareResourceDataAmongClusterNodes() {
        for (FogDevice f : fogDevices) {
            if (((MicroserviceFogDevice) f).getIsInCluster()) {
                for (int deviceId : ((MicroserviceFogDevice) f).getClusterMembers()) {
                    Pair<Integer, Map<String, Double>> resources = new Pair<>(f.getId(), ((MicroserviceFogDevice) f).getResourceAvailabilityOfDevice());
                    sendNow(deviceId, FogEvents.UPDATE_RESOURCE_INFO, resources);
                }
            }
        }
    }

    protected void initiatePlacementRequestProcessingDynamic() {
        for (PlacementRequest p : placementRequestDelayMap.keySet()) {
            processPlacedModules(p);
            if (placementRequestDelayMap.get(p) == 0) {
                sendNow(p.getGatewayDeviceId(), FogEvents.TRANSMIT_PR, p);
            } else
                send(p.getGatewayDeviceId(), placementRequestDelayMap.get(p), FogEvents.TRANSMIT_PR, p);
        }
        if (MicroservicePlacementConfig.PR_PROCESSING_MODE == MicroservicePlacementConfig.PERIODIC) {
            for (FogDevice f : fogDevices) {
                if (((MicroserviceFogDevice) f).getDeviceType() == MicroserviceFogDevice.FON) {
                    sendNow(f.getId(), FogEvents.PROCESS_PRS);
                }
            }
        }
    }

    protected void initiatePlacementRequestProcessing() {
        for (PlacementRequest p : placementRequestDelayMap.keySet()) {
            processPlacedModules(p);
            int fonId = ((MicroserviceFogDevice) getFogDeviceById(p.getGatewayDeviceId())).getFonId();
            if (placementRequestDelayMap.get(p) == 0) {
                sendNow(fonId, FogEvents.RECEIVE_PR, p);
            } else
                send(getId(), placementRequestDelayMap.get(p), FogEvents.TRANSMIT_PR, p);
        }
        if (MicroservicePlacementConfig.PR_PROCESSING_MODE == MicroservicePlacementConfig.PERIODIC) {
            for (FogDevice f : fogDevices) {
                if (((MicroserviceFogDevice) f).getDeviceType() == MicroserviceFogDevice.FON) {
                    sendNow(f.getId(), FogEvents.PROCESS_PRS);
                }
            }
        }
    }

    protected void processPlacedModules(PlacementRequest p) {
        for (String placed : p.getPlacedMicroservices().keySet()) {
            int deviceId = p.getPlacedMicroservices().get(placed);
            Application application = applications.get(p.getApplicationId());
            sendNow(deviceId, FogEvents.ACTIVE_APP_UPDATE, application);
            sendNow(deviceId, FogEvents.APP_SUBMIT, application);
            sendNow(deviceId, FogEvents.LAUNCH_MODULE, new AppModule(application.getModuleByName(placed)));
        }
    }

    @Override
    public void processEvent(SimEvent ev) {
        switch (ev.getTag()) {
            case FogEvents.TRANSMIT_PR:
                transmitPr(ev);
            case FogEvents.CONTROLLER_RESOURCE_MANAGE:
                manageResources();
                break;
            case FogEvents.STOP_SIMULATION:
                CloudSim.stopSimulation();
                printModulePlacementSummary(placementRequestDelayMap.keySet());
                printTimeDetails();
                printPowerDetails();
                printCostDetails();
                printNetworkUsageDetails();
                printQoSDetails();
                printFinalTotals();
                exitJvmIfConfigured();
                break;
            default:
                throw new IllegalStateException("Unexpected value: " + ev.getTag());
        }

    }

    private void transmitPr(SimEvent ev) {
        PlacementRequest placementRequest = (PlacementRequest) ev.getData();
        int fonId = ((MicroserviceFogDevice) getFogDeviceById(placementRequest.getGatewayDeviceId())).getFonId();
        sendNow(fonId, FogEvents.RECEIVE_PR, placementRequest);
    }


    protected void printQoSDetails() {
        System.out.println("=========================================");
        System.out.println("APPLICATION QOS SATISFACTION");
        System.out.println("=========================================");
        double success = 0;
        double total = 0;
        for (Integer loopId : TimeKeeper.getInstance().getLoopIdToLatencyQoSSuccessCount().keySet()) {
            success += TimeKeeper.getInstance().getLoopIdToLatencyQoSSuccessCount().get(loopId);
            total += TimeKeeper.getInstance().getLoopIdToCurrentNum().get(loopId);
        }

        double successPercentage = success / total * 100;
        System.out.println("Makespan" + " ---> " + successPercentage);
    }

    protected void printCostDetails() {
        System.out.println("Cost of execution in cloud = " + getCloud().getTotalCost());
    }

    @Override
    public void shutdownEntity() {
    }

    protected void manageResources() {
        send(getId(), Config.RESOURCE_MANAGE_INTERVAL, FogEvents.CONTROLLER_RESOURCE_MANAGE);
    }

    protected void printNetworkUsageDetails() {
        System.out.println("Total network usage = " + NetworkUsageMonitor.getNetworkUsage() / Config.MAX_SIMULATION_TIME);
    }

    protected FogDevice getCloud() {
        for (FogDevice dev : fogDevices)
            if (dev.getName().equals("cloud"))
                return dev;
        return null;
    }

    protected boolean isFogComputeHost(FogDevice device) {
        return device != null
                && !device.isRelay()
                && device instanceof MicroserviceFogDevice
                && MicroserviceFogDevice.FON.equals(((MicroserviceFogDevice) device).getDeviceType());
    }

    protected String resolveDeviceLabel(int deviceId) {
        FogDevice device = getFogDeviceById(deviceId);
        if (device == null) {
            return "unknown(" + deviceId + ")";
        }
        StringBuilder label = new StringBuilder(device.getName());
        if (isFogComputeHost(device)) {
            label.append(" [Fog]");
        } else if (device.isRelay()) {
            label.append(" [Relay]");
        }
        return label.toString();
    }

    protected boolean deviceHostsModule(FogDevice device, String module, String appId) {
        if (device == null) {
            return false;
        }
        List<String> modules = device.getPlacedAppModulesPerApplication(appId);
        return modules != null && modules.contains(module);
    }

    protected String getDeviceRole(FogDevice device) {
        if (device == null) {
            return "Inconnu";
        }
        if (!(device instanceof MicroserviceFogDevice)) {
            return "Fog";
        }
        String type = ((MicroserviceFogDevice) device).getDeviceType();
        if (MicroserviceFogDevice.CLIENT.equals(type)) {
            return "Mobile";
        }
        if (MicroserviceFogDevice.FON.equals(type)) {
            return "Fog";
        }
        if (MicroserviceFogDevice.FCN.equals(type)) {
            return device.isRelay() ? "Gateway (relais)" : "Gateway";
        }
        if (MicroserviceFogDevice.CLOUD.equals(type)) {
            return "Cloud";
        }
        return "Fog";
    }

    protected Integer getServiceDiscoveryNodeId(PlacementRequest pr, String module) {
        FogDevice mobile = getFogDeviceById(pr.getGatewayDeviceId());
        if (!(mobile instanceof MicroserviceFogDevice)) {
            return null;
        }
        return ((MicroserviceFogDevice) mobile).getControllerComponent().getPrimaryServiceHost(module);
    }

    protected int resolvePhysicalProcessingNode(PlacementRequest pr, String module) {
        if ("clientModule".equals(module)) {
            return pr.getGatewayDeviceId();
        }

        String appId = pr.getApplicationId();
        FogDevice mobile = getFogDeviceById(pr.getGatewayDeviceId());

        Integer serviceDiscoveryNode = getServiceDiscoveryNodeId(pr, module);
        if (serviceDiscoveryNode != null) {
            FogDevice sdDevice = getFogDeviceById(serviceDiscoveryNode);
            if (deviceHostsModule(sdDevice, module, appId)) {
                return serviceDiscoveryNode;
            }
        }

        for (FogDevice device : fogDevices) {
            if (deviceHostsModule(device, module, appId)) {
                return device.getId();
            }
        }

        if (serviceDiscoveryNode != null) {
            return serviceDiscoveryNode;
        }

        Integer placedDevice = pr.getPlacedMicroservices().get(module);
        return placedDevice != null ? placedDevice : References.NOT_SET;
    }

    protected int getModuleInstancesOnDevice(FogDevice device, String appId, String module) {
        if (device == null || device.getModuleInstanceCount() == null) {
            return 0;
        }
        Map<String, Integer> perApp = device.getModuleInstanceCount().get(appId);
        if (perApp == null || !perApp.containsKey(module)) {
            return deviceHostsModule(device, module, appId) ? 1 : 0;
        }
        return perApp.get(module);
    }

    protected void printPhysicalDeploymentMap() {
        System.out.println("=========================================");
        System.out.println("DEPLOIEMENT PHYSIQUE DES MODULES (tous noeuds fog)");
        System.out.println("=========================================");

        List<FogDevice> sortedDevices = new ArrayList<>(fogDevices);
        sortedDevices.sort(Comparator.comparing(FogDevice::getName));

        boolean foundDeployment = false;
        for (FogDevice device : sortedDevices) {
            if (!(device instanceof MicroserviceFogDevice)) {
                continue;
            }
            List<String> deployedLines = new ArrayList<>();
            for (String appId : applications.keySet()) {
                List<String> modules = device.getPlacedAppModulesPerApplication(appId);
                if (modules == null) {
                    continue;
                }
                for (String module : modules) {
                    if ("clientModule".equals(module)) {
                        continue;
                    }
                    int instances = getModuleInstancesOnDevice(device, appId, module);
                    deployedLines.add(module + " x" + instances);
                }
            }
            if (deployedLines.isEmpty()) {
                continue;
            }
            foundDeployment = true;
            System.out.println(device.getName()
                    + " | role=" + getDeviceRole(device)
                    + " | nodeId=" + device.getId());
            System.out.println("  modules deployes: " + String.join(", ", deployedLines));
        }

        if (!foundDeployment) {
            System.out.println("Aucun microservice lourd deploye sur les noeuds fog.");
        }
        System.out.println();
    }

    protected String formatExecutionNode(FogDevice device) {
        if (device == null) {
            return "inconnu";
        }
        String role;
        if (!(device instanceof MicroserviceFogDevice)) {
            role = "Fog";
        } else {
            String type = ((MicroserviceFogDevice) device).getDeviceType();
            if (MicroserviceFogDevice.CLIENT.equals(type)) {
                role = "Telephone";
            } else if (MicroserviceFogDevice.FON.equals(type)) {
                role = "Fog";
            } else if (MicroserviceFogDevice.FCN.equals(type)) {
                role = device.isRelay() ? "Gateway relais" : "Gateway";
            } else if (MicroserviceFogDevice.CLOUD.equals(type)) {
                role = "Cloud";
            } else {
                role = "Fog";
            }
        }

        return device.getName() + " (" + role + ")";
    }

    protected Application resolveApplicationForRequest(PlacementRequest pr) {
        Application app = applications.get(pr.getApplicationId());
        if (app != null) {
            return app;
        }
        if (sensors != null) {
            for (Sensor sensor : sensors) {
                if (sensor.getGatewayDeviceId() == pr.getGatewayDeviceId()) {
                    return applications.get(sensor.getAppId());
                }
            }
        }
        return null;
    }

    protected int moduleDisplayOrder(String moduleName) {
        if ("clientModule".equals(moduleName)) {
            return 0;
        }
        if (moduleName.startsWith("mService1")) {
            return 1;
        }
        if (moduleName.startsWith("mService2")) {
            return 2;
        }
        if (moduleName.startsWith("mService3")) {
            return 3;
        }
        return 4;
    }

    protected void printServiceProcessingSummary(Collection<PlacementRequest> placementRequests) {
        System.out.println("=========================================");
        System.out.println("EXECUTION DES SERVICES - NOEUD EXACT");
        System.out.println("=========================================");
        System.out.println("Lisez la colonne 'execute sur' : c'est le noeud fog qui fait le calcul.");
        System.out.println();

        List<PlacementRequest> sortedRequests = new ArrayList<>(placementRequests);
        sortedRequests.sort(Comparator.comparingInt(pr -> {
            FogDevice mobile = getFogDeviceById(pr.getGatewayDeviceId());
            if (mobile == null) {
                return Integer.MAX_VALUE;
            }
            String name = mobile.getName();
            if (name.startsWith("mobile_")) {
                try {
                    return Integer.parseInt(name.substring("mobile_".length()));
                } catch (NumberFormatException ignored) {
                    return Integer.MAX_VALUE;
                }
            }
            return Integer.MAX_VALUE;
        }));

        for (PlacementRequest pr : sortedRequests) {
            FogDevice mobile = getFogDeviceById(pr.getGatewayDeviceId());
            String mobileName = mobile != null ? mobile.getName() : "device-" + pr.getGatewayDeviceId();

            Application app = resolveApplicationForRequest(pr);
            String appLabel = app != null ? app.getAppId() : pr.getApplicationId();
            System.out.println("--- " + mobileName + " (" + appLabel + ") ---");

            List<String> modules = new ArrayList<>();
            if (app != null) {
                for (AppModule appModule : app.getModules()) {
                    modules.add(appModule.getName());
                }
            } else {
                modules.addAll(pr.getPlacedMicroservices().keySet());
            }
            modules.sort((a, b) -> {
                int orderA = moduleDisplayOrder(a);
                int orderB = moduleDisplayOrder(b);
                if (orderA != orderB) {
                    return Integer.compare(orderA, orderB);
                }
                return a.compareTo(b);
            });

            for (String module : modules) {
                int nodeId = resolvePhysicalProcessingNode(pr, module);
                FogDevice node = nodeId != References.NOT_SET ? getFogDeviceById(nodeId) : null;
                String nodeLabel = node != null ? formatExecutionNode(node) : "non place (echec placement)";
                System.out.println(String.format("  %-16s execute sur >> %s", module, nodeLabel));
            }
            System.out.println();
        }
    }

    protected void printModulePlacementSummary(Collection<PlacementRequest> placementRequests) {
        printServiceProcessingSummary(placementRequests);
    }

    protected double computeTotalCumulativeLatency() {
        double total = 0;
        for (String appId : applications.keySet()) {
            Application app = applications.get(appId);
            for (AppLoop loop : app.getLoops()) {
                Double avg = TimeKeeper.getInstance().getLoopIdToCurrentAverage().get(loop.getLoopId());
                Integer count = TimeKeeper.getInstance().getLoopIdToCurrentNum().get(loop.getLoopId());
                if (avg != null && count != null && count > 0) {
                    total += avg * count;
                }
            }
        }
        return total;
    }

    protected double computeTotalEnergy() {
        double total = 0;
        for (FogDevice device : fogDevices) {
            total += device.getEnergyConsumption();
        }
        return total;
    }

    protected void printFinalTotals() {
        double totalLatency = computeTotalCumulativeLatency();
        double totalEnergy = computeTotalEnergy();

        System.out.println();
        System.out.println("=========================================");
        System.out.println("RESULTAT FINAL");
        System.out.println("=========================================");
        System.out.println("LATENCE TOTALE : " + totalLatency + " ms");
        System.out.println("ENERGIE TOTALE : " + totalEnergy);
        System.out.println("=========================================");

        if (benchmarkResultPath != null) {
            try {
                SimulationBenchmarkResults.write(benchmarkResultPath, benchmarkPolicyName, totalLatency, totalEnergy);
            } catch (Exception e) {
                System.err.println("Erreur sauvegarde resultats : " + e.getMessage());
            }
        }

        if (DqnBridgeConfig.isActive()) {
            try {
                DqnCsvBridge.exportReward(totalLatency, totalEnergy, DqnCsvBridge.getStepCounter());
                System.out.println("DQN: reward exporte dans " + DqnBridgeConfig.REWARD_FILE);
            } catch (Exception e) {
                System.err.println("Erreur export reward DQN : " + e.getMessage());
            }
        }
    }

    protected void printAggregateMetricsSummary() {
        printFinalTotals();
    }

    protected void printPowerDetails() {
        StringBuilder energyInfo = new StringBuilder();
        for (FogDevice fogDevice : fogDevices) {
            String energyPerDevice = fogDevice.getName() + " : Energy Consumed = " + fogDevice.getEnergyConsumption() + "\n";
            energyInfo.append(energyPerDevice);
        }
        System.out.println(energyInfo.toString());
    }

    protected String getStringForLoopId(int loopId) {
        for (String appId : applications.keySet()) {
            Application app = applications.get(appId);
            for (AppLoop loop : app.getLoops()) {
                if (loop.getLoopId() == loopId)
                    return loop.getModules().toString();
            }
        }
        return null;
    }

    protected void printTimeDetails() {
        System.out.println("=========================================");
        System.out.println("============== RESULTS ==================");
        System.out.println("=========================================");
        System.out.println("EXECUTION TIME : " + (Calendar.getInstance().getTimeInMillis() - TimeKeeper.getInstance().getSimulationStartTime()));
        System.out.println("=========================================");
        System.out.println("APPLICATION LOOP DELAYS");
        System.out.println("=========================================");
        for (Integer loopId : TimeKeeper.getInstance().getLoopIdToTupleIds().keySet()) {
			/*double average = 0, count = 0;
			for(int tupleId : TimeKeeper.getInstance().getLoopIdToTupleIds().get(loopId)){
				Double startTime = 	TimeKeeper.getInstance().getEmitTimes().get(tupleId);
				Double endTime = 	TimeKeeper.getInstance().getEndTimes().get(tupleId);
				if(startTime == null || endTime == null)
					break;
				average += endTime-startTime;
				count += 1;
			}
			System.out.println(getStringForLoopId(loopId) + " ---> "+(average/count));*/
            System.out.println(getStringForLoopId(loopId) + " ---> " + TimeKeeper.getInstance().getLoopIdToCurrentAverage().get(loopId));
        }
        System.out.println("=========================================");
        System.out.println("TUPLE CPU EXECUTION DELAY");
        System.out.println("=========================================");

        for (String tupleType : TimeKeeper.getInstance().getTupleTypeToAverageCpuTime().keySet()) {
            System.out.println(tupleType + " ---> " + TimeKeeper.getInstance().getTupleTypeToAverageCpuTime().get(tupleType));
        }

        System.out.println("=========================================");
    }

    protected Map<Integer, Map<String, Double>> getResourceInfo(List<FogDevice> fogDevices) {
        Map<Integer, Map<String, Double>> resources = new HashMap<>();
        for (FogDevice device : fogDevices) {
            Map<String, Double> perDevice = new HashMap<>();
            perDevice.put(ControllerComponent.CPU, (double) device.getHost().getTotalMips());
            perDevice.put(ControllerComponent.RAM, (double) device.getHost().getRam());
            perDevice.put(ControllerComponent.STORAGE, (double) device.getHost().getStorage());
            resources.put(device.getId(), perDevice);
        }
        return resources;
    }


    public void submitPlacementRequests(List<PlacementRequest> placementRequests, int delay) {
        for (PlacementRequest p : placementRequests) {
            placementRequestDelayMap.put(p, delay);
        }
    }

    protected void connectWithLatencies() {
        for (FogDevice fogDevice : fogDevices) {
            if (fogDevice.getParentId() >= 0) {
                FogDevice parent = (FogDevice) CloudSim.getEntity(fogDevice.getParentId());
                if (parent == null)
                    continue;
                double latency = fogDevice.getUplinkLatency();
                parent.getChildToLatencyMap().put(fogDevice.getId(), latency);
                parent.getChildrenIds().add(fogDevice.getId());
            }
        }
    }

    protected List<FogDevice> getDevicesForFON(FogDevice f) {
        List<FogDevice> fogDevices = new ArrayList<>();
        fogDevices.add(f);
        ((MicroserviceFogDevice) f).setFonID(f.getId());
        List<FogDevice> connected = new ArrayList<>();
        connected.add(f);
        boolean changed = true;
        while (changed) {
            changed = false;
            List<FogDevice> rootNodes = new ArrayList<>();
            for (FogDevice d : connected)
                rootNodes.add(d);
            for (FogDevice rootD : rootNodes) {
                for (int child : rootD.getChildrenIds()) {
                    FogDevice device = getFogDeviceById(child);
                    connected.add(device);
                    if (!fogDevices.contains(device)) {
                        fogDevices.add(device);
                        ((MicroserviceFogDevice) device).setFonID(f.getId());
                        changed = true;
                    }
                }
                for (int cluster : ((MicroserviceFogDevice) rootD).getClusterMembers()) {
                    FogDevice device = getFogDeviceById(cluster);
                    connected.add(device);
                    if (!fogDevices.contains(device)) {
                        fogDevices.add(device);
                        ((MicroserviceFogDevice) device).setFonID(f.getId());
                        changed = true;
                    }
                }
                connected.remove(rootD);

            }
        }
        int parentId = f.getParentId();
        if (parentId != -1) {
            MicroserviceFogDevice fogDevice = (MicroserviceFogDevice) getFogDeviceById(parentId);
            if (fogDevice.getDeviceType().equals(MicroserviceFogDevice.CLOUD))
                fogDevices.add(fogDevice);
        }

        return fogDevices;
    }

    protected static void createClusterConnections(int levelIdentifier, List<FogDevice> fogDevices, Double clusterLatency) {
        Map<Integer, List<FogDevice>> fogDevicesByParent = new HashMap<>();
        for (FogDevice fogDevice : fogDevices) {
            if (fogDevice.getLevel() == levelIdentifier) {
                if (fogDevicesByParent.containsKey(fogDevice.getParentId())) {
                    fogDevicesByParent.get(fogDevice.getParentId()).add(fogDevice);
                } else {
                    List<FogDevice> sameParentList = new ArrayList<>();
                    sameParentList.add(fogDevice);
                    fogDevicesByParent.put(fogDevice.getParentId(), sameParentList);
                }
            }
        }

        for (int parentId : fogDevicesByParent.keySet()) {
            List<Integer> clusterNodeIds = new ArrayList<>();
            for (FogDevice fogdevice : fogDevicesByParent.get(parentId)) {
                clusterNodeIds.add(fogdevice.getId());
            }
            for (FogDevice fogDevice : fogDevicesByParent.get(parentId)) {
                List<Integer> clusterNodeIdsTemp = new ArrayList<>(clusterNodeIds);
                clusterNodeIds.remove((Object) fogDevice.getId());
                ((MicroserviceFogDevice) fogDevice).setClusterMembers(clusterNodeIds);
                Map<Integer, Double> latencyMap = new HashMap<>();
                for (int id : clusterNodeIds) {
                    latencyMap.put(id, clusterLatency);
                }
                ((MicroserviceFogDevice) fogDevice).setClusterMembersToLatencyMap(latencyMap);
                ((MicroserviceFogDevice) fogDevice).setIsInCluster(true);
                clusterNodeIds = clusterNodeIdsTemp;

            }
        }
    }

    protected void printClusterConnections() {
        StringBuilder clusterString = new StringBuilder();
        clusterString.append("Cluster formation : ");
        // <ParentNode,ClusterNodes> Assuming than clusters are formed among nodes with same parent
        HashMap<String, List<MicroserviceFogDevice>> clusters = new HashMap<>();
        for (FogDevice f : fogDevices) {
            MicroserviceFogDevice cDevice = (MicroserviceFogDevice) f;
            if (cDevice.getIsInCluster()) {
                FogDevice parent = getFogDeviceById(cDevice.getParentId());
                if (clusters.containsKey(parent.getName()))
                    clusters.get(parent.getName()).add(cDevice);
                else
                    clusters.put(parent.getName(), new ArrayList<>(Arrays.asList(cDevice)));
            }
        }
        for (String parent : clusters.keySet()) {
            List<MicroserviceFogDevice> clusterNodes = clusters.get(parent);
            clusterString.append("Parent node : " + parent + " -> cluster Nodes : ");
            for (MicroserviceFogDevice device : clusterNodes) {
                int count = device.getClusterMembers().size();
                clusterString.append(device.getName() + ", ");
                for (Integer deviceId : device.getClusterMembers()) {
                    if (!clusterNodes.contains(getFogDeviceById(deviceId))) {
                        Logger.error("Cluster formation Error", "Error : " + getFogDeviceById(deviceId).getName() + " is added as a cluster node of " + device.getName());
                    }
                }
                if (count + 1 != clusterNodes.size())
                    Logger.error("Cluster formation Error", "Error : number of cluster nodes does not match");
            }

            clusterString.append("\n");
        }
        System.out.println(clusterString);
    }

}
