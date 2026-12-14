package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.Pe;
import org.cloudbus.cloudsim.power.PowerHost;
import org.cloudbus.cloudsim.Storage;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.power.models.PowerModel;
import org.cloudbus.cloudsim.provisioners.RamProvisionerSimple;
import org.cloudbus.cloudsim.sdn.overbooking.BwProvisionerOverbooking;
import org.cloudbus.cloudsim.sdn.overbooking.PeProvisionerOverbooking;
import org.fog.application.AppEdge;
import org.fog.application.AppLoop;
import org.fog.application.Application;
import org.fog.application.selectivity.FractionalSelectivity;
import org.fog.entities.*;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.entities.PlacementRequest;
import org.fog.mobilitydata.DataParser;
import org.fog.mobilitydata.RandomMobilityGenerator;
import org.fog.mobilitydata.References;
import org.fog.placement.FogGatewayManager;
import org.fog.placement.LocationHandler;
import org.fog.placement.MicroservicesController;
import org.fog.placement.MicroservicesMobilityClusteringController;
import org.fog.placement.PlacementLogicFactory;
import org.fog.policy.AppModuleAllocationPolicy;
import org.fog.scheduler.StreamOperatorScheduler;
import org.fog.utils.ResourceProfile;
import org.fog.utils.ResourceProfile.FclResources;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.utils.FogLinearPowerModel;
import org.fog.utils.FogUtils;
import org.fog.utils.SimulationBenchmarkResults;
import org.fog.utils.TimeKeeper;
import org.fog.utils.distribution.DeterministicDistribution;
import org.json.simple.parser.ParseException;

import java.io.File;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.*;

/**
 * Simulation setup for Microservices Application
 * This test covers featured such as,
 * 1. creation of clusters among fog nodes
 * 2. horizontally scaling microservices (instead of vertical scaling) and load balancing among them
 * 3. routing based on destination device id using service discovery.
 * 4. heterogeneity of device resources.
 *
 * @author Samodha Pallewatta
 */

/**
 * Config properties
 * SIMULATION_MODE -> dynamic or static
 * PR_PROCESSING_MODE -> PERIODIC
 * ENABLE_RESOURCE_DATA_SHARING -> false (not needed as FONs placed at the highest level.
 * DYNAMIC_CLUSTERING -> true (for clustered) and false (for not clustered) * (also compatible with static clustering)
 */
public class CardiovascularHealthMonitoringApplication {
    static List<FogDevice> fogDevices = new ArrayList<FogDevice>();
    static List<Sensor> sensors = new ArrayList<Sensor>();
    static List<Actuator> actuators = new ArrayList<Actuator>();

    static Map<Integer, Integer> userMobilityPattern = new HashMap<Integer, Integer>();
    static LocationHandler locator;

    static boolean CLOUD = false;

    static double SENSOR_TRANSMISSION_TIME = 10;
    static int numberOfMobileUser = 60;
    static final int NUMBER_OF_GATEWAYS = 20;
    static final String NODES_EXPORT_CSV = "./dataset/created_nodes-melbCBD.csv";

    //cluster link latency 2ms
    static Double clusterLatency = 2.0;

    // TODO: 8/8/2021  not required for this scenario
    // if random mobility generator for users is True, new random dataset will be created for each user
    static boolean randomMobility_generator = true; // To use random datasets
    static boolean renewDataset = false; // To overwrite existing random datasets
    static List<Integer> clusteringLevels = new ArrayList<Integer>(); // The selected fog layers for clustering

    static List<Application> applications = new ArrayList<>();
    static final int SINGLE_SERVICE_PATIENTS = 3;
    static final int TWO_SERVICE_PATIENTS = 3;


    public static void main(String[] args) {

        Log.printLine("Starting Cardiovascular Health Monitoring Application...");

        try {
            runBenchmark(PlacementLogicFactory.FIRST_FIT_MICROSERVICES_PLACEMENT,
                    "First-Fit", null);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Unwanted errors happen");
        }
    }

    public static void runBenchmark(int placementAlgo, String policyName, String resultOutputPath) throws Exception {
        resetBenchmarkState();

        if (placementAlgo == PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT) {
            DqnBridgeConfig.enableForRun();
            DqnCsvBridge.reset();
            System.out.println("DQN bridge active — export vers " + DqnBridgeConfig.DATA_DIR + "/");
        }

        Log.disable();
        int num_user = 1;
        Calendar calendar = Calendar.getInstance();
        boolean trace_flag = false;

        CloudSim.init(num_user, calendar, trace_flag);

        FogBroker broker = new FogBroker("broker");

        applications = createHeterogeneousApplications(broker.getId());

        DataParser dataObject = new DataParser();
        locator = new LocationHandler(dataObject);

        String datasetReference = References.dataset_random;

        if (randomMobility_generator) {
            createRandomMobilityDatasets(References.random_walk_mobility_model, datasetReference, renewDataset);
        }

        createMobileUser(broker.getId(), applications, datasetReference);
        createFogDevices(broker.getId());

        FogGatewayManager.setupGateways(fogDevices, locator);
        exportNodesToCsv(NODES_EXPORT_CSV);

        List<Integer> clusterLevelIdentifier = new ArrayList<>();
        clusterLevelIdentifier.add(2);

        List<Application> appList = new ArrayList<>(applications);

        if (resultOutputPath != null) {
            MicroservicesController.configureBenchmarkExport(policyName, resultOutputPath);
        }

        try {
            MicroservicesMobilityClusteringController microservicesController =
                    new MicroservicesMobilityClusteringController("controller", fogDevices, sensors, appList,
                            clusterLevelIdentifier, clusterLatency, placementAlgo, locator);

            List<PlacementRequest> placementRequests = new ArrayList<>();
            for (Sensor s : sensors) {
                Map<String, Integer> placedMicroservicesMap = new HashMap<>();
                placedMicroservicesMap.put("clientModule", s.getGatewayDeviceId());
                PlacementRequest p = new PlacementRequest(s.getAppId(), s.getId(), s.getGatewayDeviceId(), placedMicroservicesMap);
                placementRequests.add(p);
            }

            microservicesController.submitPlacementRequests(placementRequests, 0);

            TimeKeeper.getInstance().setSimulationStartTime(Calendar.getInstance().getTimeInMillis());

            CloudSim.startSimulation();
            CloudSim.stopSimulation();

            Log.printLine("CHM benchmark finished for " + policyName);
        } finally {
            MicroservicesController.clearBenchmarkExport();
        }
    }

    private static void resetBenchmarkState() {
        fogDevices.clear();
        sensors.clear();
        actuators.clear();
        userMobilityPattern.clear();
        applications.clear();
        locator = null;
        DqnCsvBridge.reset();
    }

    private static void createRandomMobilityDatasets(int mobilityModel, String datasetReference, boolean renewDataset) throws IOException, ParseException {
        RandomMobilityGenerator randMobilityGenerator = new RandomMobilityGenerator();
        for (int i = 0; i < numberOfMobileUser; i++) {

            randMobilityGenerator.createRandomData(mobilityModel, i + 1, datasetReference, renewDataset);
        }
    }

    /**
     * Creates the fog devices in the physical topology of the simulation.
     *
     * @param userId
     */
    private static void createFogDevices(int userId) throws NumberFormatException, IOException {
        locator.parseResourceInfo();


        if (locator.getLevelWiseResources(locator.getLevelID("Cloud")).size() == 1) {

            FogDevice cloud = createFogDevice("cloud",
                    ResourceProfile.CLOUD_MIPS, ResourceProfile.CLOUD_RAM,
                    ResourceProfile.CLOUD_UP_BW, ResourceProfile.CLOUD_DOWN_BW,
                    0.01, ResourceProfile.CLOUD_BUSY_POWER, ResourceProfile.CLOUD_IDLE_POWER,
                    MicroserviceFogDevice.CLOUD);
            cloud.setParentId(References.NOT_SET);
            locator.linkDataWithInstance(cloud.getId(), locator.getLevelWiseResources(locator.getLevelID("Cloud")).get(0));
            cloud.setLevel(0);
            fogDevices.add(cloud);

            int fogNodeCount = locator.getLevelWiseResources(locator.getLevelID("Proxy")).size();
            System.out.println("=========================================");
            System.out.println("FOG NODES (FCL — Table 8)");
            System.out.println("CPU: " + ResourceProfile.FCL_MIPS_MIN + "-" + ResourceProfile.FCL_MIPS_MAX
                    + " MIPS | RAM: " + ResourceProfile.FCL_RAM_MIN + "-" + ResourceProfile.FCL_RAM_MAX
                    + " MB | BW: " + ResourceProfile.FCL_BW_MIN + "-" + ResourceProfile.FCL_BW_MAX + " Kb/s");
            System.out.println("=========================================");

            for (int i = 0; i < fogNodeCount; i++) {
                FclResources fcl = ResourceProfile.fclResourcesForNode(i, fogNodeCount);
                FogDevice proxy = createFogDevice("fog" + (i + 1), fcl.mips, fcl.ram, fcl.upBw, fcl.downBw,
                        0.0, ResourceProfile.FCL_BUSY_POWER, ResourceProfile.FCL_IDLE_POWER,
                        MicroserviceFogDevice.FON);
                locator.linkDataWithInstance(proxy.getId(), locator.getLevelWiseResources(locator.getLevelID("Proxy")).get(i));
                proxy.setParentId(cloud.getId());
                proxy.setUplinkLatency(ResourceProfile.fclCloudLatencyForNode(i, fogNodeCount));
                proxy.setLevel(1);
                fogDevices.add(proxy);
                System.out.println(proxy.getName() + " -> CPU=" + fcl.mips + " MIPS, RAM=" + fcl.ram
                        + " MB, UpBw=" + fcl.upBw + ", DownBw=" + fcl.downBw);
            }
            System.out.println("=========================================");

            int totalGateways = locator.getLevelWiseResources(locator.getLevelID("Gateway")).size();
            int gatewayCount = Math.min(NUMBER_OF_GATEWAYS, totalGateways);
            System.out.println("Gateways actifs : " + gatewayCount + " / " + totalGateways + " (dataset conserve)");
            for (int i = 0; i < gatewayCount; i++) {

                FogDevice gateway = createFogDevice("gateway_" + i,
                        ResourceProfile.GATEWAY_MIPS, ResourceProfile.GATEWAY_RAM,
                        ResourceProfile.GATEWAY_BW, ResourceProfile.GATEWAY_BW,
                        0.0, ResourceProfile.GATEWAY_BUSY_POWER, ResourceProfile.GATEWAY_IDLE_POWER,
                        MicroserviceFogDevice.FCN);
                locator.linkDataWithInstance(gateway.getId(), locator.getLevelWiseResources(locator.getLevelID("Gateway")).get(i));
                gateway.setParentId(locator.determineParent(gateway.getId(), References.SETUP_TIME));
                gateway.setUplinkLatency(ResourceProfile.gatewayLatencyForNode(i, gatewayCount));
                gateway.setLevel(2);
                fogDevices.add(gateway);
            }

        }
    }

    private static void createMobileUser(int userId, List<Application> apps, String datasetReference) throws IOException {

        for (int id = 1; id <= numberOfMobileUser; id++)
            userMobilityPattern.put(id, References.DIRECTIONAL_MOBILITY);

        locator.parseUserInfo(userMobilityPattern, datasetReference);

        List<String> mobileUserDataIds = locator.getMobileUserDataId();

        System.out.println("=========================================");
        System.out.println("APPLICATIONS HETEROGENES PAR PATIENT");
        System.out.println("=========================================");

        for (int i = 0; i < numberOfMobileUser; i++) {
            Application app = apps.get(i);
            FogDevice mobile = addMobile("mobile_" + i, userId, app, References.NOT_SET);
            mobile.setUplinkLatency(ResourceProfile.MOBILE_UPLINK_LATENCY_MS);
            locator.linkDataWithInstance(mobile.getId(), mobileUserDataIds.get(i));
            mobile.setLevel(3);

            fogDevices.add(mobile);
            System.out.println(mobile.getName() + " -> " + app.getAppId()
                    + " (" + describeApplicationType(i) + ")");
        }
        System.out.println("=========================================");

    }

    private static String fogServiceName(String appId, int serviceIndex) {
        return "mService" + serviceIndex + appId;
    }

    private static String describeApplicationType(int patientIndex) {
        if (patientIndex < SINGLE_SERVICE_PATIENTS) {
            return "1 service fog";
        }
        if (patientIndex < SINGLE_SERVICE_PATIENTS + TWO_SERVICE_PATIENTS) {
            return "2 services fog";
        }
        return "3 services fog (CHM)";
    }

    private static List<Application> createHeterogeneousApplications(int userId) {
        List<Application> apps = new ArrayList<>();
        for (int i = 0; i < numberOfMobileUser; i++) {
            String appId = "app" + (i + 1);
            if (i < SINGLE_SERVICE_PATIENTS) {
                apps.add(createSingleServiceApplication(appId, userId));
            } else if (i < SINGLE_SERVICE_PATIENTS + TWO_SERVICE_PATIENTS) {
                apps.add(createTwoServiceApplication(appId, userId));
            } else {
                apps.add(createThreeServiceApplication(appId, userId));
            }
        }
        return apps;
    }

    /**
     * Creates a vanilla fog device
     *
     * @param nodeName    name of the device to be used in simulation
     * @param mips        MIPS
     * @param ram         RAM
     * @param upBw        uplink bandwidth
     * @param downBw      downlink bandwidth
     * @param ratePerMips cost rate per MIPS used
     * @param busyPower
     * @param idlePower
     * @return
     */
    private static MicroserviceFogDevice createFogDevice(String nodeName, long mips,
                                                         int ram, long upBw, long downBw, double ratePerMips, double busyPower, double idlePower, String deviceType) {

        List<Pe> peList = new ArrayList<Pe>();

        // 3. Create PEs and add these into a list.
        peList.add(new Pe(0, new PeProvisionerOverbooking(mips))); // need to store Pe id and MIPS Rating

        int hostId = FogUtils.generateEntityId();
        long storage = 1000000; // host storage
        int bw = 10000;

        PowerHost host = new PowerHost(
                hostId,
                new RamProvisionerSimple(ram),
                new BwProvisionerOverbooking(bw),
                storage,
                peList,
                new StreamOperatorScheduler(peList),
                new FogLinearPowerModel(busyPower, idlePower)
        );

        List<Host> hostList = new ArrayList<Host>();
        hostList.add(host);

        String arch = "x86"; // system architecture
        String os = "Linux"; // operating system
        String vmm = "Xen";
        double time_zone = 10.0; // time zone this resource located
        double cost = 3.0; // the cost of using processing in this resource
        double costPerMem = 0.05; // the cost of using memory in this resource
        double costPerStorage = 0.001; // the cost of using storage in this
        // resource
        double costPerBw = 0.0; // the cost of using bw in this resource
        LinkedList<Storage> storageList = new LinkedList<Storage>(); // we are not adding SAN
        // devices by now

        FogDeviceCharacteristics characteristics = new FogDeviceCharacteristics(
                arch, os, vmm, host, time_zone, cost, costPerMem,
                costPerStorage, costPerBw);

        MicroserviceFogDevice fogdevice = null;
        try {
            fogdevice = new MicroserviceFogDevice(nodeName, characteristics,
                    new AppModuleAllocationPolicy(hostList), storageList, 10, upBw, downBw, 10000, 0, ratePerMips, deviceType);
        } catch (Exception e) {
            e.printStackTrace();
        }

        return fogdevice;
    }

    private static FogDevice addMobile(String name, int userId, Application app, int parentId) {
        FogDevice mobile = createFogDevice(name, ResourceProfile.MOBILE_MIPS, ResourceProfile.MOBILE_RAM,
                10000, 270, 0, 87.53, 82.44, MicroserviceFogDevice.CLIENT);
        mobile.setParentId(parentId);
        //locator.setInitialLocation(name,drone.getId());
        Sensor mobileSensor = new Sensor("s-" + name, "SENSOR", userId, app.getAppId(), new DeterministicDistribution(SENSOR_TRANSMISSION_TIME)); // inter-transmission time of EEG sensor follows a deterministic distribution
        mobileSensor.setApp(app);
        sensors.add(mobileSensor);
        Actuator mobileDisplay = new Actuator("a-" + name, userId, app.getAppId(), "DISPLAY");
        actuators.add(mobileDisplay);

        mobileSensor.setGatewayDeviceId(mobile.getId());
        mobileSensor.setLatency(6.0);  // latency of connection between EEG sensors and the parent Smartphone is 6 ms

        mobileDisplay.setGatewayDeviceId(mobile.getId());
        mobileDisplay.setLatency(1.0);  // latency of connection between Display actuator and the parent Smartphone is 1 ms
        mobileDisplay.setApp(app);

        return mobile;
    }


    @SuppressWarnings({"serial"})
    private static Application createSingleServiceApplication(String appId, int userId) {
        Application application = Application.createApplication(appId, userId);
        String mService1 = fogServiceName(appId, 1);

        application.addAppModule("clientModule", 128, 150, 100);
        application.addAppModule(mService1, 512, 250, 200);

        application.addAppEdge("SENSOR", "clientModule", 1000, 500, "SENSOR", Tuple.UP, AppEdge.SENSOR);
        application.addAppEdge("clientModule", mService1, 2000, 500, "RAW_DATA", Tuple.UP, AppEdge.MODULE);
        application.addAppEdge(mService1, "clientModule", 14, 500, "RESULT", Tuple.DOWN, AppEdge.MODULE);
        application.addAppEdge("clientModule", "DISPLAY", 14, 500, "RESULT_DISPLAY", Tuple.DOWN, AppEdge.ACTUATOR);

        application.addTupleMapping("clientModule", "SENSOR", "RAW_DATA", new FractionalSelectivity(0.9));
        application.addTupleMapping(mService1, "RAW_DATA", "RESULT", new FractionalSelectivity(1.0));
        application.addTupleMapping("clientModule", "RESULT", "RESULT_DISPLAY", new FractionalSelectivity(1.0));

        if (CLOUD) {
            application.setSpecialPlacementInfo(mService1, "cloud");
        }

        final String service1 = mService1;
        application.setLoops(new ArrayList<AppLoop>() {{
            add(new AppLoop(new ArrayList<String>() {{
                add("SENSOR");
                add("clientModule");
                add(service1);
                add("clientModule");
                add("DISPLAY");
            }}));
        }});

        return application;
    }

    @SuppressWarnings({"serial"})
    private static Application createTwoServiceApplication(String appId, int userId) {
        Application application = Application.createApplication(appId, userId);
        String mService1 = fogServiceName(appId, 1);
        String mService2 = fogServiceName(appId, 2);

        application.addAppModule("clientModule", 128, 150, 100);
        application.addAppModule(mService1, 512, 250, 200);
        application.addAppModule(mService2, 512, 350, 200);

        application.addAppEdge("SENSOR", "clientModule", 1000, 500, "SENSOR", Tuple.UP, AppEdge.SENSOR);
        application.addAppEdge("clientModule", mService1, 2000, 500, "RAW_DATA", Tuple.UP, AppEdge.MODULE);
        application.addAppEdge(mService1, mService2, 2500, 500, "FILTERED_DATA1", Tuple.UP, AppEdge.MODULE);
        application.addAppEdge(mService2, "clientModule", 14, 500, "RESULT1", Tuple.DOWN, AppEdge.MODULE);
        application.addAppEdge("clientModule", "DISPLAY", 14, 500, "RESULT1_DISPLAY", Tuple.DOWN, AppEdge.ACTUATOR);

        application.addTupleMapping("clientModule", "SENSOR", "RAW_DATA", new FractionalSelectivity(0.9));
        application.addTupleMapping(mService1, "RAW_DATA", "FILTERED_DATA1", new FractionalSelectivity(1.0));
        application.addTupleMapping(mService2, "FILTERED_DATA1", "RESULT1", new FractionalSelectivity(1.0));
        application.addTupleMapping("clientModule", "RESULT1", "RESULT1_DISPLAY", new FractionalSelectivity(1.0));

        if (CLOUD) {
            application.setSpecialPlacementInfo(mService1, "cloud");
            application.setSpecialPlacementInfo(mService2, "cloud");
        }

        final String service1 = mService1;
        final String service2 = mService2;
        application.setLoops(new ArrayList<AppLoop>() {{
            add(new AppLoop(new ArrayList<String>() {{
                add("SENSOR");
                add("clientModule");
                add(service1);
                add(service2);
                add("clientModule");
                add("DISPLAY");
            }}));
        }});

        return application;
    }

    @SuppressWarnings({"serial"})
    private static Application createThreeServiceApplication(String appId, int userId) {

        Application application = Application.createApplication(appId, userId);
        String mService1 = fogServiceName(appId, 1);
        String mService2 = fogServiceName(appId, 2);
        String mService3 = fogServiceName(appId, 3);

        /*
         * Adding modules (vertices) to the application model (directed graph)
         */
        application.addAppModule("clientModule", 128, 150, 100);
        application.addAppModule(mService1, 512, 250, 200);
        application.addAppModule(mService2, 512, 350, 200);
        application.addAppModule(mService3, 2048, 450, 1000);

        /*
         * Connecting the application modules (vertices) in the application model (directed graph) with edges
         */

        application.addAppEdge("SENSOR", "clientModule", 1000, 500, "SENSOR", Tuple.UP, AppEdge.SENSOR);
        application.addAppEdge("clientModule", mService1, 2000, 500, "RAW_DATA", Tuple.UP, AppEdge.MODULE);
        application.addAppEdge(mService1, mService2, 2500, 500, "FILTERED_DATA1", Tuple.UP, AppEdge.MODULE);
        application.addAppEdge(mService1, mService3, 4000, 500, "FILTERED_DATA2", Tuple.UP, AppEdge.MODULE);

        application.addAppEdge(mService2, "clientModule", 14, 500, "RESULT1", Tuple.DOWN, AppEdge.MODULE);
        application.addAppEdge(mService3, "clientModule", 28, 500, "RESULT2", Tuple.DOWN, AppEdge.MODULE);
        application.addAppEdge("clientModule", "DISPLAY", 14, 500, "RESULT1_DISPLAY", Tuple.DOWN, AppEdge.ACTUATOR);
        application.addAppEdge("clientModule", "DISPLAY", 14, 500, "RESULT2_DISPLAY", Tuple.DOWN, AppEdge.ACTUATOR);


        /*
         * Defining the input-output relationships (represented by selectivity) of the application modules.
         */
        application.addTupleMapping("clientModule", "SENSOR", "RAW_DATA", new FractionalSelectivity(0.9));
        application.addTupleMapping(mService1, "RAW_DATA", "FILTERED_DATA1", new FractionalSelectivity(1.0));
        application.addTupleMapping(mService1, "RAW_DATA", "FILTERED_DATA2", new FractionalSelectivity(1.0));
        application.addTupleMapping(mService2, "FILTERED_DATA1", "RESULT1", new FractionalSelectivity(1.0));
        application.addTupleMapping(mService3, "FILTERED_DATA2", "RESULT2", new FractionalSelectivity(1.0));
        application.addTupleMapping("clientModule", "RESULT1", "RESULT1_DISPLAY", new FractionalSelectivity(1.0));
        application.addTupleMapping("clientModule", "RESULT2", "RESULT2_DISPLAY", new FractionalSelectivity(1.0));

        if (CLOUD) {
            application.setSpecialPlacementInfo(mService1, "cloud");
            application.setSpecialPlacementInfo(mService2, "cloud");
            application.setSpecialPlacementInfo(mService3, "cloud");
        }

        final String service1 = mService1;
        final String service2 = mService2;
        final AppLoop loop1 = new AppLoop(new ArrayList<String>() {{
            add("SENSOR");
            add("clientModule");
            add(service1);
            add(service2);
            add("clientModule");
            add("DISPLAY");
        }});

        List<AppLoop> loops = new ArrayList<AppLoop>() {{
            add(loop1);
        }};
        application.setLoops(loops);


//        application.createDAG();

        return application;
    }

    private static void exportNodesToCsv(String filePath) throws IOException {
        File outFile = DqnBridgeConfig.resolveProjectOutputFile(filePath);
        try (PrintWriter writer = new PrintWriter(outFile)) {
            writer.println("node_name,device_type,mips,ram_mb,storage,host_bw,uplink_bandwidth,downlink_bandwidth,uplink_latency_ms,rate_per_mips,power_busy_w,power_idle_w,level,parent_id");

            for (FogDevice device : fogDevices) {
                Host host = device.getHost();
                PowerModel powerModel = ((PowerHost) host).getPowerModel();

                String deviceType = "NONE";
                if (device instanceof MicroserviceFogDevice) {
                    deviceType = ((MicroserviceFogDevice) device).getDeviceType();
                }

                writer.printf(Locale.US, "%s,%s,%.0f,%d,%d,%d,%.0f,%.0f,%.2f,%.4f,%.4f,%.4f,%d,%d%n",
                        device.getName(),
                        deviceType,
                        host.getTotalMips(),
                        host.getRam(),
                        host.getStorage(),
                        host.getBw(),
                        device.getUplinkBandwidth(),
                        device.getDownlinkBandwidth(),
                        device.getUplinkLatency(),
                        device.getRatePerMips(),
                        powerModel.getPower(1.0),
                        powerModel.getPower(0.0),
                        device.getLevel(),
                        device.getParentId());
            }
        }

        System.out.println("Noeuds exportes (config createFogDevice) dans " + outFile.getPath() + " (" + fogDevices.size() + " noeuds)");
    }

    private static void afficherNoeud(String nom) {
        for (FogDevice d : fogDevices) {
            if (d.getName().equals(nom)) {
                System.out.println(d.getName() + " | MIPS=" + d.getHost().getTotalMips()
                        + " | RAM=" + d.getHost().getRam() + " | level=" + d.getLevel());
                return;
            }
        }
        System.out.println("Noeud '" + nom + "' introuvable.");
    }

    /**
     * Initialise uniquement la topologie fog (sans simulation) et affiche un noeud.
     */
    public static void afficherNoeudSeul(String nom) throws Exception {
        resetBenchmarkState();
        Log.disable();
        CloudSim.init(1, Calendar.getInstance(), false);
        FogBroker broker = new FogBroker("broker");
        locator = new LocationHandler(new DataParser());
        createFogDevices(broker.getId());
        afficherNoeud(nom);
    }

}