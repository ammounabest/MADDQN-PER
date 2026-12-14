package org.fog.placement;

import org.fog.entities.FogDevice;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.mobilitydata.References;

import java.util.ArrayList;
import java.util.List;

/**
 * Simplified 4-layer topology setup: Cloud -> Fog (FON) -> Gateway (relay) -> Mobile.
 * Each gateway is initially linked to its geographically nearest fog node via determineParent().
 */
public class FogGatewayManager {

    public static void setupGateways(List<FogDevice> fogDevices, LocationHandler locator) {
        List<Integer> allFonIds = new ArrayList<>();
        List<FogDevice> gateways = new ArrayList<>();

        for (FogDevice device : fogDevices) {
            if (!(device instanceof MicroserviceFogDevice)) {
                continue;
            }
            String type = ((MicroserviceFogDevice) device).getDeviceType();
            if (MicroserviceFogDevice.FON.equals(type)) {
                allFonIds.add(device.getId());
            } else if (MicroserviceFogDevice.FCN.equals(type)) {
                gateways.add(device);
            }
        }

        for (FogDevice gateway : gateways) {
            gateway.setRelay(true);
            gateway.setLinkedFogNodes(new ArrayList<>(allFonIds));

            int nearestFogId = gateway.getParentId();
            if (nearestFogId == References.NOT_SET && locator != null) {
                nearestFogId = locator.determineParent(gateway.getId(), References.SETUP_TIME);
                gateway.setParentId(nearestFogId);
            }
        }

        printGatewaySummary(gateways, fogDevices);
    }

    private static void printGatewaySummary(List<FogDevice> gateways, List<FogDevice> fogDevices) {
        System.out.println("=========================================");
        System.out.println("GATEWAY SETUP (Table 8: GW 500 MIPS, 1000 RAM, relais)");
        System.out.println("=========================================");
        for (FogDevice gateway : gateways) {
            FogDevice parentFog = findDeviceById(fogDevices, gateway.getParentId());
            String parentName = parentFog != null ? parentFog.getName() : "n/a";
            System.out.println(gateway.getName() + " [Relay] -> fog initial: " + parentName);
        }
        System.out.println("=========================================");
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
