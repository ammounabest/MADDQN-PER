package org.fog.placement;

import org.fog.entities.FogDevice;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.utils.ShortestPathRoutingGenerator;

import java.util.List;
import java.util.Map;

/**
 * Updates gateway-to-fog physical links after microservice placement.
 */
public class GatewayFogAssociationManager {

    private GatewayFogAssociationManager() {
    }

    public static void updateGatewayToFog(FogDevice gateway, FogDevice newFogParent, List<FogDevice> allDevices) {
        if (gateway == null || newFogParent == null || gateway.getParentId() == newFogParent.getId()) {
            return;
        }

        FogDevice oldParent = findDeviceById(allDevices, gateway.getParentId());
        if (oldParent != null) {
            oldParent.removeChild(gateway.getId());
            oldParent.getChildToLatencyMap().remove(gateway.getId());
        }

        gateway.setParentId(newFogParent.getId());
        newFogParent.getChildToLatencyMap().put(gateway.getId(), gateway.getUplinkLatency());
        newFogParent.addChild(gateway.getId());

        System.out.println("Gateway " + gateway.getName() + " reassocie vers " + newFogParent.getName()
                + " (apres placement)");
    }

    public static void updateMobileOrchestrator(FogDevice mobile, int fonId, List<FogDevice> allDevices) {
        if (!(mobile instanceof MicroserviceFogDevice) || fonId <= 0) {
            return;
        }

        MicroserviceFogDevice client = (MicroserviceFogDevice) mobile;
        int previousFonId = client.getFonId();
        if (previousFonId == fonId) {
            return;
        }

        if (previousFonId > 0) {
            FogDevice previousFon = findDeviceById(allDevices, previousFonId);
            if (previousFon instanceof MicroserviceFogDevice) {
                ((MicroserviceFogDevice) previousFon).removeMonitoredDevice(mobile);
            }
        }

        client.setFonID(fonId);
        FogDevice newFon = findDeviceById(allDevices, fonId);
        if (newFon instanceof MicroserviceFogDevice) {
            ((MicroserviceFogDevice) newFon).addMonitoredDevice(mobile);
        }
    }

    public static void regenerateRoutingTables(List<FogDevice> allDevices) {
        Map<Integer, Map<Integer, Integer>> routing =
                ShortestPathRoutingGenerator.generateRoutingTable(allDevices, false);
        for (FogDevice device : allDevices) {
            if (device instanceof MicroserviceFogDevice) {
                ((MicroserviceFogDevice) device).addRoutingTable(routing.get(device.getId()));
            }
        }
    }

    private static FogDevice findDeviceById(List<FogDevice> devices, int id) {
        for (FogDevice device : devices) {
            if (device.getId() == id) {
                return device;
            }
        }
        return null;
    }
}
