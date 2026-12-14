package org.fog.placement;

import org.apache.commons.math3.util.Pair;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEvent;
import org.fog.application.AppEdge;
import org.fog.application.AppModule;
import org.fog.application.Application;
import org.fog.entities.FogDevice;
import org.fog.entities.Sensor;
import org.fog.entities.Tuple;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.entities.LoadBalancer;
import org.fog.entities.RRLoadBalancer;
import org.fog.dqn.DqnInterleavedCoordinator;
import org.fog.mobilitydata.References;
import org.fog.placement.MicroservicePlacementLogic;
import org.fog.utils.Config;
import org.fog.utils.FogEvents;
import org.fog.utils.MicroservicePlacementConfig;
import org.fog.utils.MigrationDelayMonitor;
import org.json.simple.JSONObject;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * Created by Samodha Pallewatta on 7/31/2020.
 */
public class MicroservicesMobilityClusteringController extends MicroservicesController {

    private LocationHandler locator;
    private Map<Integer, Integer> parentReference;


    protected Map<Integer, Map<String, PlacementRequest>> perClientDevicePrs = new HashMap<>();  // clientDevice -> <Application -> PR>

    private int primaryPlacementFonId = -1;

    /**
     * @param name
     * @param fogDevices
     * @param sensors
     * @param applications
     */
    public MicroservicesMobilityClusteringController(String name, List<FogDevice> fogDevices, List<Sensor> sensors, List<Application> applications, List<Integer> clusterLevel, Double clusterLatency, int placementLogic, LocationHandler locator) {
        super(name, fogDevices, sensors, applications, clusterLevel, clusterLatency, placementLogic);

        setLocator(locator);
        setParentReference(new HashMap<Integer, Integer>());

        super.init();

    }

    public MicroservicesMobilityClusteringController(String name, List<FogDevice> fogDevices, List<Sensor> sensors, List<Application> applications, List<Integer> clusterLevel, Double clusterLatency, int placementLogic, Map<Integer, List<FogDevice>> monitored, LocationHandler locator) {

        super(name, fogDevices, sensors, applications, clusterLevel, clusterLatency, placementLogic, monitored);

        setLocator(locator);
        setParentReference(new HashMap<Integer, Integer>());

        super.init(monitored);
    }

    @Override
    protected void init() {
        if (locator == null) {
            return;
        }
        connectWithLatencies();
        assignGatewayOrchestrators();

        if (Config.ENABLE_STATIC_CLUSTERING) {
            for (Integer id : clustering_levels)
                createClusterConnections(id, fogDevices, Config.clusteringLatency);
        }
        printClusterConnections();

        initializeControllers(placementLogic);
        generateRoutingTable();
    }

    @Override
    protected void init(Map<Integer, List<FogDevice>> monitored) {
        if (locator == null) {
            return;
        }
        connectWithLatencies();
        assignGatewayOrchestrators();

        if (!Config.ENABLE_STATIC_CLUSTERING) {
            for (Integer id : clustering_levels)
                createClusterConnections(id, fogDevices, Config.clusteringLatency);
        }
        printClusterConnections();

        initializeControllers(placementLogic, monitored);
        generateRoutingTable();
    }

    private void setParentReference(HashMap<Integer, Integer> parentReference) {
        // TODO Auto-generated method stub
        this.parentReference = parentReference;
    }

    @Override
    public void startEntity() {
        if (Config.ENABLE_DYNAMIC_CLUSTERING)
            clusteringSubmit(clustering_levels);

        super.startEntity();

        sendNow(getId(), FogEvents.MOBILITY_SUBMIT);
    }

    @Override
    public void processEvent(SimEvent ev) {
        switch (ev.getTag()) {
            case FogEvents.TRANSMIT_PR:
                transmitPr(ev);
                break;
            case FogEvents.MOBILITY_SUBMIT:
                processMobilityData();
                break;
            case FogEvents.MOBILITY_MANAGEMENT:
                processMobility(ev);
                break;
            case FogEvents.STOP_SIMULATION:
                CloudSim.stopSimulation();
                printModulePlacementSummary(collectPlacementRequests());
                printTimeDetails();
                printPowerDetails();
                printCostDetails();
                printNetworkUsageDetails();
                printMigrationDelayDetails();
                printFinalTotals();
                exitJvmIfConfigured();
                break;
            case FogEvents.DQN_INTERLEAVED_STEP:
            case FogEvents.DQN_INTERLEAVED_MEASURE:
                DqnInterleavedCoordinator.handleEvent(ev);
                break;
            default:
                super.processEvent(ev);
                break;
        }
    }

    private void printMigrationDelayDetails() {
        // TODO Auto-generated method stub
        System.out.println("Total time required for module migration = " + MigrationDelayMonitor.getMigrationDelay());
    }

    private List<PlacementRequest> collectPlacementRequests() {
        List<PlacementRequest> placementRequests = new ArrayList<>();
        for (Map<String, PlacementRequest> appRequests : perClientDevicePrs.values()) {
            placementRequests.addAll(appRequests.values());
        }
        return placementRequests;
    }

    /**
     * Single FON orchestrates placement with visibility on all fog compute nodes (fog1..fogN + cloud).
     */
    protected int getPrimaryPlacementFonId() {
        if (primaryPlacementFonId > 0) {
            return primaryPlacementFonId;
        }
        for (FogDevice device : fogDevices) {
            if (device instanceof MicroserviceFogDevice
                    && MicroserviceFogDevice.FON.equals(((MicroserviceFogDevice) device).getDeviceType())) {
                primaryPlacementFonId = device.getId();
                break;
            }
        }
        return primaryPlacementFonId;
    }

    protected List<FogDevice> getGlobalPlacementDevices() {
        List<FogDevice> devices = new ArrayList<>();
        for (FogDevice device : fogDevices) {
            if (!(device instanceof MicroserviceFogDevice)) {
                continue;
            }
            String type = ((MicroserviceFogDevice) device).getDeviceType();
            if (MicroserviceFogDevice.FON.equals(type) || MicroserviceFogDevice.CLOUD.equals(type)) {
                devices.add(device);
            }
        }
        return devices;
    }

    @Override
    protected void initializeControllers(int placementLogic) {
        List<FogDevice> globalPlacementDevices = getGlobalPlacementDevices();
        int placementFonId = getPrimaryPlacementFonId();

        for (FogDevice device : fogDevices) {
            LoadBalancer loadBalancer = new RRLoadBalancer();
            MicroserviceFogDevice cdevice = (MicroserviceFogDevice) device;

            if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FON)
                    || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLOUD)) {
                List<FogDevice> monitoredDevices = cdevice.getId() == placementFonId
                        ? globalPlacementDevices
                        : getDevicesForFON(cdevice);
                MicroservicePlacementLogic microservicePlacementLogic =
                        placementLogicFactory.getPlacementLogic(placementLogic, cdevice.getId());
                cdevice.initializeController(loadBalancer, microservicePlacementLogic,
                        getResourceInfo(monitoredDevices), applications, monitoredDevices);
            } else if (cdevice.getDeviceType().equals(MicroserviceFogDevice.FCN)
                    || cdevice.getDeviceType().equals(MicroserviceFogDevice.CLIENT)) {
                cdevice.initializeController(loadBalancer);
            }
        }
    }

    @Override
    protected void initiatePlacementRequestProcessing() {
        int placementFonId = getPrimaryPlacementFonId();
        for (PlacementRequest p : placementRequestDelayMap.keySet()) {
            processPlacedModules(p);
            if (placementRequestDelayMap.get(p) == 0) {
                sendNow(placementFonId, FogEvents.RECEIVE_PR, p);
            } else {
                send(getId(), placementRequestDelayMap.get(p), FogEvents.TRANSMIT_PR, p);
            }
        }
        if (DqnInterleavedCoordinator.isEnabledFor(placementLogic)) {
            DqnInterleavedCoordinator.scheduleStart(this, placementFonId);
            return;
        }
        if (MicroservicePlacementConfig.PR_PROCESSING_MODE == MicroservicePlacementConfig.PERIODIC) {
            sendNow(placementFonId, FogEvents.PROCESS_PRS);
        }
    }

    @Override
    protected void initiatePlacementRequestProcessingDynamic() {
        int placementFonId = getPrimaryPlacementFonId();
        for (PlacementRequest p : placementRequestDelayMap.keySet()) {
            processPlacedModules(p);
            if (placementRequestDelayMap.get(p) == 0) {
                sendNow(p.getGatewayDeviceId(), FogEvents.TRANSMIT_PR, p);
            } else {
                send(p.getGatewayDeviceId(), placementRequestDelayMap.get(p), FogEvents.TRANSMIT_PR, p);
            }
        }
        if (MicroservicePlacementConfig.PR_PROCESSING_MODE == MicroservicePlacementConfig.PERIODIC) {
            sendNow(placementFonId, FogEvents.PROCESS_PRS);
        }
    }

    protected void transmitPr(SimEvent ev) {
        PlacementRequest placementRequest = (PlacementRequest) ev.getData();
        sendNow(getPrimaryPlacementFonId(), FogEvents.RECEIVE_PR, placementRequest);
    }

    @Override
    public void submitPlacementRequests(List<PlacementRequest> placementRequests, int delay) {
        for (PlacementRequest p : placementRequests) {
            placementRequestDelayMap.put(p, delay);

            int clientDeviceId = p.getGatewayDeviceId();
            String app = p.getApplicationId();
            if (perClientDevicePrs.containsKey(clientDeviceId)) {
                perClientDevicePrs.get(clientDeviceId).put(app, p);
            } else {
                Map<String, PlacementRequest> map = new HashMap<>();
                map.put(app, p);
                perClientDevicePrs.put(clientDeviceId, map);
            }
        }
    }

    @Override
    protected void connectWithLatencies() {
        for (String dataId : locator.getDataIdsLevelReferences().keySet()) {
            for (int instenceId : locator.getInstenceDataIdReferences().keySet()) {
                if (locator.getInstenceDataIdReferences().get(instenceId).equals(dataId)) {
                    FogDevice fogDevice = getFogDeviceById(instenceId);
                    if (locator.getDataIdsLevelReferences().get(dataId) == locator.getLevelID("User") && fogDevice.getParentId() == References.NOT_SET) {
                        int parentID = locator.determineParent(fogDevice.getId(), References.INIT_TIME);
                        parentReference.put(fogDevice.getId(), parentID);
                        fogDevice.setParentId(parentID);
                    } else
                        parentReference.put(fogDevice.getId(), fogDevice.getParentId());
                }
            }
        }


        FogDevice cloud = getCloud();
        parentReference.put(cloud.getId(), cloud.getParentId());

        for (FogDevice fogDevice : fogDevices) {
            FogDevice parent = getFogDeviceById(parentReference.get(fogDevice.getId()));
            if (parent == null)
                continue;
            double latency = fogDevice.getUplinkLatency();
            parent.getChildToLatencyMap().put(fogDevice.getId(), latency);
            parent.getChildrenIds().add(fogDevice.getId());
            System.out.println("Child " + fogDevice.getName() + "\t----->\tParent " + parent.getName());
        }
    }

    private void assignGatewayOrchestrators() {
        for (FogDevice fogDevice : fogDevices) {
            if (!locator.isAMobileDevice(fogDevice.getId())) {
                continue;
            }
            FogDevice gateway = getFogDeviceById(fogDevice.getParentId());
            if (gateway == null) {
                continue;
            }
            int fonId = gateway.getParentId();
            if (fonId <= 0) {
                fonId = resolveLegacyFonId(gateway);
            }
            assignOrchestrator(fogDevice, fonId);
        }
    }

    private int resolveLegacyFonId(FogDevice gateway) {
        int parentId = gateway.getParentId();
        while (parentId != -1) {
            FogDevice current = getFogDeviceById(parentId);
            if (current == null) {
                break;
            }
            if (current instanceof MicroserviceFogDevice
                    && MicroserviceFogDevice.FON.equals(((MicroserviceFogDevice) current).getDeviceType())) {
                return current.getId();
            }
            parentId = current.getParentId();
        }
        return -1;
    }

    private void assignOrchestrator(FogDevice clientDevice, int leaderId) {
        if (!(clientDevice instanceof MicroserviceFogDevice) || leaderId <= 0) {
            return;
        }

        MicroserviceFogDevice client = (MicroserviceFogDevice) clientDevice;
        int currentFon = client.getFonId();
        if (currentFon == leaderId) {
            return;
        }

        if (currentFon > 0) {
            FogDevice previousLeader = getFogDeviceById(currentFon);
            if (previousLeader instanceof MicroserviceFogDevice) {
                ((MicroserviceFogDevice) previousLeader).removeMonitoredDevice(clientDevice);
            }
        }

        client.setFonID(leaderId);
        FogDevice leader = getFogDeviceById(leaderId);
        if (leader instanceof MicroserviceFogDevice) {
            ((MicroserviceFogDevice) leader).addMonitoredDevice(clientDevice);
            System.out.println("Orchestrator for " + clientDevice.getName() + " -> " + leader.getName());
        }
    }

    @Override
    protected List<FogDevice> getDevicesForFON(FogDevice fonDevice) {
        return new ArrayList<>(fogDevices);
    }

    private void processMobility(SimEvent ev) {

        // TODO Auto-generated method stub
        FogDevice fogDevice = (FogDevice) ev.getData();
        FogDevice prevParent = getFogDeviceById(parentReference.get(fogDevice.getId()));
        FogDevice newParent = getFogDeviceById(locator.determineParent(fogDevice.getId(), CloudSim.clock()));
        if (prevParent == null || newParent == null) {
            return;
        }
        System.out.println(CloudSim.clock() + " Starting Mobility Management for " + fogDevice.getName());
        parentReference.put(fogDevice.getId(), newParent.getId());
        Map<String, Integer> migratingModules = new HashMap<>(); // migrating module _> it's device (can be preParent or  device the same cluster
        setNewOrchestratorNode(fogDevice,newParent);

        if (prevParent.getId() != newParent.getId()) {
            //printFogDeviceChildren(newParent.getId());
            //printFogDeviceChildren(prevParent.getId());

            //common ancestor policy
            List<Integer> newParentPath = getPathsToCloud(newParent.getId());
            List<Integer> prevParentPath = getPathsToCloud(prevParent.getId());
            int commonAncestor = determineAncestor(newParentPath, prevParentPath);


            fogDevice.setParentId(newParent.getId());
            System.out.println("Child " + fogDevice.getName() + "\t----->\tParent " + newParent.getName());
            newParent.getChildToLatencyMap().put(fogDevice.getId(), fogDevice.getUplinkLatency());
            newParent.addChild(fogDevice.getId());
            prevParent.removeChild(fogDevice.getId());

            for (String applicationName : fogDevice.getActiveApplications()) {

                migratingModules = getModulesToMigrate(fogDevice, commonAncestor, applicationName);
                migratingModules = filterPlacementHostedModules(migratingModules);
                HashMap<String, Double> upDelays = new HashMap<>(); // per migrating module
                HashMap<String, Double> downDelays = new HashMap<>(); // per migrating module
                Map<String, Integer> migrationTargets = new HashMap<>();

                for (String moduleName : migratingModules.keySet()) {
                    int computeTarget = resolveMigrationComputeTarget(moduleName, newParent, fogDevice);
                    migrationTargets.put(moduleName, computeTarget);

                    double upDelay = getUpDelay(migratingModules.get(moduleName), commonAncestor, applications.get(applicationName).getModuleByName(moduleName));
                    double downDelay = getDownDelay(computeTarget, commonAncestor, applications.get(applicationName).getModuleByName(moduleName));
                    upDelays.put(moduleName, upDelay);
                    downDelays.put(moduleName, downDelay);
                    JSONObject jsonSend = new JSONObject();
                    jsonSend.put("module", applications.get(applicationName).getModuleByName(moduleName));
                    jsonSend.put("delay", upDelay);

                    JSONObject jsonReceive = new JSONObject();
                    jsonReceive.put("module", new AppModule(applications.get(applicationName).getModuleByName(moduleName)));
                    jsonReceive.put("delay", downDelay);
                    jsonReceive.put("application", applications.get(applicationName));

                    send(migratingModules.get(moduleName), upDelay, FogEvents.MODULE_SEND, jsonSend);
                    send(computeTarget, downDelay, FogEvents.MODULE_RECEIVE, jsonReceive);
                    System.out.println("Migrating " + moduleName + " from " + prevParent.getName() + " to "
                            + getFogDeviceById(computeTarget).getName());
                }

                serviceDiscoveryUpdate(fogDevice, migratingModules, applicationName, migrationTargets, upDelays, downDelays);
                for (String moduleName : migratingModules.keySet()) {
                    perClientDevicePrs.get(fogDevice.getId()).get(applicationName).getPlacedMicroservices()
                            .put(moduleName, migrationTargets.get(moduleName));
                }
            }

            // = get
            //printFogDeviceChildren(newParent.getId());
            //printFogDeviceChildren(prevParent.getId());

            updateRoutingTable(fogDevice);
        }

    }

    private void updateRoutingTable(FogDevice fogDevice) {
        if (!(fogDevice instanceof MicroserviceFogDevice)) {
            return;
        }

        int parentId = fogDevice.getParentId();
        if (parentId <= 0) {
            return;
        }

        MicroserviceFogDevice mobile = (MicroserviceFogDevice) fogDevice;
        boolean needsFullRegen = false;

        for (FogDevice f : fogDevices) {
            if (f.getId() == fogDevice.getId() || !(f instanceof MicroserviceFogDevice)) {
                continue;
            }

            MicroserviceFogDevice other = (MicroserviceFogDevice) f;
            mobile.updateRoutingTable(f.getId(), parentId);

            Map<Integer, Integer> routingTable = other.getRoutingTable();
            if (routingTable == null) {
                needsFullRegen = true;
                break;
            }

            Integer nextHop = routingTable.get(parentId);
            if (nextHop == null) {
                needsFullRegen = true;
                break;
            }

            if (f.getId() != nextHop) {
                other.updateRoutingTable(fogDevice.getId(), nextHop);
            } else {
                other.updateRoutingTable(fogDevice.getId(), fogDevice.getId());
            }
        }

        if (needsFullRegen) {
            GatewayFogAssociationManager.regenerateRoutingTables(fogDevices);
        }
    }

    private int resolveMigrationComputeTarget(String moduleName, FogDevice newParentGateway, FogDevice mobileDevice) {
        if ("clientModule".equals(moduleName)) {
            return mobileDevice.getId();
        }

        Map<String, PlacementRequest> appRequests = perClientDevicePrs.get(mobileDevice.getId());
        if (appRequests != null) {
            for (PlacementRequest pr : appRequests.values()) {
                if (pr.getPlacedMicroservices().containsKey(moduleName)) {
                    return pr.getPlacedMicroservices().get(moduleName);
                }
            }
        }

        int parentFogId = newParentGateway.getParentId();
        if (parentFogId > 0 && isFogComputeHost(getFogDeviceById(parentFogId))) {
            return parentFogId;
        }

        return newParentGateway.getId();
    }

    /**
     * Heavy microservices placed on fog nodes stay there when the mobile only changes gateway.
     */
    private Map<String, Integer> filterPlacementHostedModules(Map<String, Integer> migratingModules) {
        Map<String, Integer> filtered = new HashMap<>();
        for (Map.Entry<String, Integer> entry : migratingModules.entrySet()) {
            FogDevice hostDevice = getFogDeviceById(entry.getValue());
            if (shouldPreservePlacement(entry.getKey(), hostDevice)) {
                continue;
            }
            filtered.put(entry.getKey(), entry.getValue());
        }
        return filtered;
    }

    private boolean shouldPreservePlacement(String moduleName, FogDevice hostDevice) {
        if ("clientModule".equals(moduleName)) {
            return false;
        }
        return isFogComputeHost(hostDevice);
    }

    private void setNewOrchestratorNode(FogDevice fogDevice, FogDevice newParentGateway) {
        int fonId = newParentGateway.getParentId();
        if (fonId <= 0) {
            fonId = resolveLegacyFonId(newParentGateway);
        }
        assignOrchestrator(fogDevice, fonId);
    }

    private void serviceDiscoveryUpdate(FogDevice fogDevice, Map<String, Integer> migratingModules, String applicationName,
                                          Map<String, Integer> migrationTargets, HashMap<String, Double> upDelays,
                                          HashMap<String, Double> downDelays) {
        PlacementRequest pr = perClientDevicePrs.get(fogDevice.getId()).get(applicationName);

        for (String m : migratingModules.keySet()) {
            List<String> clientMs = getClientMicroservices(m, applicationName);
            for (String clientM : clientMs) {
                JSONObject serviceDiscoveryRemove = new JSONObject();
                serviceDiscoveryRemove.put("service data", new Pair<>(m, migratingModules.get(m)));
                serviceDiscoveryRemove.put("action", "REMOVE");
                send(pr.getPlacedMicroservices().get(clientM), downDelays.get(m), FogEvents.UPDATE_SERVICE_DISCOVERY, serviceDiscoveryRemove);
            }
        }

        for (String m : pr.getPlacedMicroservices().keySet()) {
            if (pr.getPlacedMicroservices().get(m) == fogDevice.getId()) {
                List<String> services = getServiceMicroservice(m, applicationName);
                for (String service : services) {
                    if (migratingModules.containsKey(service)) {
                        JSONObject serviceDiscoveryAdd = new JSONObject();
                        serviceDiscoveryAdd.put("service data", new Pair<>(service, migrationTargets.get(service)));
                        serviceDiscoveryAdd.put("action", "ADD");
                        send(fogDevice.getId(), upDelays.get(service), FogEvents.UPDATE_SERVICE_DISCOVERY, serviceDiscoveryAdd);
                    }
                }
            }
        }

        for (String m : migratingModules.keySet()) {
            List<String> services = getServiceMicroservice(m, applicationName);
            for (String service : services) {
                if (migratingModules.containsKey(service)) {
                    JSONObject serviceDiscoveryAdd = new JSONObject();
                    serviceDiscoveryAdd.put("service data", new Pair<>(service, migrationTargets.get(service)));
                    serviceDiscoveryAdd.put("action", "ADD");
                    send(migrationTargets.get(m), upDelays.get(service), FogEvents.UPDATE_SERVICE_DISCOVERY, serviceDiscoveryAdd);
                } else {
                    int d = pr.getPlacedMicroservices().get(service);
                    JSONObject serviceDiscoveryAdd = new JSONObject();
                    serviceDiscoveryAdd.put("service data", new Pair<>(service, d));
                    serviceDiscoveryAdd.put("action", "ADD");
                    sendNow(migrationTargets.get(m), FogEvents.UPDATE_SERVICE_DISCOVERY, serviceDiscoveryAdd);
                }
            }
        }
    }

    private List<String> getClientMicroservices(String m, String applicationName) {
        List<String> services = new ArrayList<>();
        Application app = applications.get(applicationName);
        for (AppEdge appEdge : app.getEdges()) {
            if (appEdge.getDestination().equals(m) && appEdge.getDirection() == Tuple.UP) {
                if (app.getModuleNames().contains(appEdge.getSource()))
                    services.add(appEdge.getSource());
            }
        }
        return services;
    }

    private List<String> getServiceMicroservice(String m, String applicationName) {
        List<String> services = new ArrayList<>();
        Application app = applications.get(applicationName);
        for (AppEdge appEdge : app.getEdges()) {
            if (appEdge.getSource().equals(m) && appEdge.getDirection() == Tuple.UP) {
                if (app.getModuleNames().contains(appEdge.getDestination()))
                    services.add(appEdge.getDestination());
            }
        }
        return services;
    }

    private Map<String, Integer> getModulesToMigrate(FogDevice mobileDevice, int commonAncestor, String applicationName) {
        Map<String, Integer> migratingModules = new HashMap<>();

        PlacementRequest pr = perClientDevicePrs.get(mobileDevice.getId()).get(applicationName);
        for (String microservice : pr.getPlacedMicroservices().keySet()) {
            int deviceid = pr.getPlacedMicroservices().get(microservice);
            if (deviceid != mobileDevice.getId() && beforeCommonAncestor(deviceid, commonAncestor)) {
                migratingModules.put(microservice, deviceid);
            }
        }

        return migratingModules;
    }

    private boolean beforeCommonAncestor(Integer deviceid, int commonAncestor) {
        FogDevice f = getFogDeviceById(deviceid);
        if (f.getId() == commonAncestor)
            return false;
        while (f.getParentId() != -1) {
            f = getFogDeviceById(f.getParentId());
            if (f.getId() == commonAncestor)
                return true;
        }
        return false;
    }

    private double getDownDelay(int deviceID, int commonAncestorID, AppModule module) {
        // TODO Auto-generated method stub
        double networkDelay = 0.0;
        while (deviceID != commonAncestorID) {
            networkDelay = networkDelay + module.getSize() / getFogDeviceById(deviceID).getDownlinkBandwidth();
            deviceID = getFogDeviceById(deviceID).getParentId();
        }
        return networkDelay;
    }

    private double getUpDelay(int deviceID, int commonAncestorID, AppModule module) {
        // TODO Auto-generated method stub
        double networkDelay = 0.0;
        while (deviceID != commonAncestorID) {
            networkDelay = networkDelay + module.getSize() / getFogDeviceById(deviceID).getUplinkBandwidth();
            deviceID = getFogDeviceById(deviceID).getParentId();
        }
        return networkDelay;
    }

    private int determineAncestor(List<Integer> newParentPath, List<Integer> prevParentPath) {
        // TODO Auto-generated method stub
        List<Integer> common = newParentPath.stream().filter(prevParentPath::contains).collect(Collectors.toList());
        return common.get(0);
    }

    private List<Integer> getPathsToCloud(int deviceID) {
        // TODO Auto-generated method stub
        List<Integer> path = new ArrayList<Integer>();
        while (!locator.isCloud(deviceID)) {
            path.add(deviceID);
            deviceID = getFogDeviceById(deviceID).getParentId();
        }
        path.add(getCloud().getId());
        return path;
    }

    private void processMobilityData() {
        // TODO Auto-generated method stub
        List<Double> timeSheet = new ArrayList<Double>();
        for (FogDevice fogDevice : fogDevices) {
            if (locator.isAMobileDevice(fogDevice.getId())) {
                timeSheet = locator.getTimeSheet(fogDevice.getId());
                for (double timeEntry : timeSheet)
                    send(getId(), timeEntry, FogEvents.MOBILITY_MANAGEMENT, fogDevice);
            }
        }
    }


    public void clusteringSubmit(List Levels) {
        System.out.println(CloudSim.clock() + " Start sending Clustering Request to Fog Devices in level: " + Levels);
        for (int i = 0; i < Levels.size(); i++) {
            int clusterLevel = (int) Levels.get(i);
            for (FogDevice fogDevice : fogDevices) {
                System.out.println(CloudSim.clock() + " fog Device: " + fogDevice.getName() + " with id: " + fogDevice.getId() + " is at level: " + fogDevice.getLevel());
                if ((int) fogDevice.getLevel() == clusterLevel) {
                    JSONObject jsonMessage = new JSONObject();
                    jsonMessage.put("locationsInfo", getLocator());
                    sendNow(fogDevice.getId(), FogEvents.START_DYNAMIC_CLUSTERING, jsonMessage);
                }
            }
        }
    }

    public LocationHandler getLocator() {
        return locator;
    }

    public void setLocator(LocationHandler locator) {
        this.locator = locator;
    }

}
