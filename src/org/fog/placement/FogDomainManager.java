package org.fog.placement;

import org.fog.entities.FogDevice;
import org.fog.entities.MicroserviceFogDevice;
import org.fog.mobilitydata.Location;

import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Queue;

/**
 * Forms Fog Domains from proxy (FON) nodes by geographic proximity and assigns
 * gateways as edge relays linked to their domain members.
 */
public class FogDomainManager {

    public static final double DEFAULT_DOMAIN_RANGE_KM = 0.350;

    private static final List<FogDomain> domains = new ArrayList<>();

    public static List<FogDomain> getDomains() {
        return domains;
    }

    public static void setupFogDomains(List<FogDevice> fogDevices, LocationHandler locator, double domainRangeKm) {
        domains.clear();

        List<FogDevice> proxies = new ArrayList<>();
        List<FogDevice> gateways = new ArrayList<>();

        for (FogDevice device : fogDevices) {
            if (device instanceof MicroserviceFogDevice
                    && MicroserviceFogDevice.FON.equals(((MicroserviceFogDevice) device).getDeviceType())) {
                proxies.add(device);
            } else if (device instanceof MicroserviceFogDevice
                    && MicroserviceFogDevice.FCN.equals(((MicroserviceFogDevice) device).getDeviceType())) {
                gateways.add(device);
            }
        }

        boolean[] assigned = new boolean[proxies.size()];
        int domainId = 1;

        for (int i = 0; i < proxies.size(); i++) {
            if (assigned[i]) {
                continue;
            }

            FogDomain domain = new FogDomain(domainId++);
            Queue<Integer> queue = new LinkedList<>();
            queue.add(i);
            assigned[i] = true;
            domain.addMember(proxies.get(i));

            while (!queue.isEmpty()) {
                int currentIdx = queue.poll();
                Location currentLoc = getDeviceLocation(proxies.get(currentIdx), locator);

                for (int j = 0; j < proxies.size(); j++) {
                    if (assigned[j]) {
                        continue;
                    }
                    Location candidateLoc = getDeviceLocation(proxies.get(j), locator);
                    if (LocationHandler.calculateDistance(currentLoc, candidateLoc) <= domainRangeKm) {
                        assigned[j] = true;
                        domain.addMember(proxies.get(j));
                        queue.add(j);
                    }
                }
            }

            domain.setLeaderId(electLeader(domain.getMemberDevices(), locator));
            domains.add(domain);
        }

        for (FogDomain domain : domains) {
            List<Integer> memberIds = domain.getMemberIds();
            int leaderId = domain.getLeaderId();

            for (FogDevice proxy : domain.getMemberDevices()) {
                proxy.setFogDomainId(domain.getId());
                proxy.setFogDomainLeaderId(leaderId);
                proxy.setLinkedFogNodes(memberIds);
            }
        }

        for (FogDevice gateway : gateways) {
            FogDomain nearestDomain = findNearestDomain(gateway, domains, locator);
            if (nearestDomain == null) {
                continue;
            }
            gateway.setFogDomainId(nearestDomain.getId());
            gateway.setFogDomainLeaderId(nearestDomain.getLeaderId());
            gateway.setLinkedFogNodes(nearestDomain.getMemberIds());
            gateway.setRelay(true);
            nearestDomain.addGateway(gateway);
        }

        printDomainSummary();
    }

    private static int electLeader(List<FogDevice> members, LocationHandler locator) {
        int leaderId = members.get(0).getId();
        double bestScore = Double.MAX_VALUE;

        for (FogDevice candidate : members) {
            Location candidateLoc = getDeviceLocation(candidate, locator);
            double totalDistance = 0.0;

            for (FogDevice other : members) {
                if (candidate.getId() == other.getId()) {
                    continue;
                }
                totalDistance += LocationHandler.calculateDistance(candidateLoc, getDeviceLocation(other, locator));
            }

            double score = members.size() <= 1 ? 0.0 : totalDistance / (members.size() - 1);
            if (score < bestScore) {
                bestScore = score;
                leaderId = candidate.getId();
            }
        }

        return leaderId;
    }

    private static FogDomain findNearestDomain(FogDevice gateway, List<FogDomain> domainList, LocationHandler locator) {
        Location gatewayLoc = getDeviceLocation(gateway, locator);
        FogDomain nearest = null;
        double minDistance = Double.MAX_VALUE;

        for (FogDomain domain : domainList) {
            for (FogDevice proxy : domain.getMemberDevices()) {
                double distance = LocationHandler.calculateDistance(gatewayLoc, getDeviceLocation(proxy, locator));
                if (distance < minDistance) {
                    minDistance = distance;
                    nearest = domain;
                }
            }
        }

        return nearest;
    }

    private static Location getDeviceLocation(FogDevice device, LocationHandler locator) {
        String dataId = locator.getDataIdByInstanceID(device.getId());
        return locator.getDataObject().resourceLocationData.get(dataId);
    }

    private static void printDomainSummary() {
        System.out.println("=========================================");
        System.out.println("FOG DOMAIN SETUP");
        System.out.println("=========================================");
        for (FogDomain domain : domains) {
            StringBuilder proxyNames = new StringBuilder();
            for (FogDevice proxy : domain.getMemberDevices()) {
                if (proxyNames.length() > 0) {
                    proxyNames.append(", ");
                }
                proxyNames.append(proxy.getName());
            }

            FogDevice leader = domain.getMemberDevices().stream()
                    .filter(d -> d.getId() == domain.getLeaderId())
                    .findFirst()
                    .orElse(domain.getMemberDevices().get(0));

            System.out.println("Domain-" + domain.getId()
                    + ": proxies [" + proxyNames + "]"
                    + ", leader=" + leader.getName()
                    + ", gateways=" + domain.getGatewayCount());
        }
        System.out.println("=========================================");
    }

    public static class FogDomain {
        private final int id;
        private final List<FogDevice> memberDevices = new ArrayList<>();
        private final List<FogDevice> gatewayDevices = new ArrayList<>();
        private int leaderId = -1;

        public FogDomain(int id) {
            this.id = id;
        }

        public int getId() {
            return id;
        }

        public void addMember(FogDevice proxy) {
            memberDevices.add(proxy);
        }

        public void addGateway(FogDevice gateway) {
            gatewayDevices.add(gateway);
        }

        public List<FogDevice> getMemberDevices() {
            return memberDevices;
        }

        public List<Integer> getMemberIds() {
            List<Integer> ids = new ArrayList<>();
            for (FogDevice device : memberDevices) {
                ids.add(device.getId());
            }
            return ids;
        }

        public int getLeaderId() {
            return leaderId;
        }

        public void setLeaderId(int leaderId) {
            this.leaderId = leaderId;
        }

        public int getGatewayCount() {
            return gatewayDevices.size();
        }
    }
}
