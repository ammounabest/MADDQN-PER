package org.fog.placement;

import org.fog.application.Application;
import org.fog.entities.FogDevice;
import org.fog.entities.PlacementRequest;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * First-Fit placement across all fog nodes: try FON nodes in fixed numeric order (fog1, fog2, ...),
 * place on the first with sufficient CPU and RAM, otherwise fall back to cloud.
 */
public class FirstFitMicroservicePlacementLogic extends DomainMicroservicePlacementLogic {

    public FirstFitMicroservicePlacementLogic(int fonID) {
        super(fonID);
    }

    @Override
    public void mapModules() {
        initResourceLoadTracking();
        for (PlacementRequest placementRequest : placementRequests) {
            mappedMicroservices.put(placementRequest.getPlacementRequestId(),
                    new java.util.HashMap<>(placementRequest.getPlacedMicroservices()));

            Application app = applicationInfo.get(placementRequest.getApplicationId());
            placeSpecialModules(placementRequest, app);

            List<Integer> orderedCandidates = sortByFogIndex(getFogCandidates(placementRequest));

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
                    if (tryPlaceOnCandidates(placementRequest, app, microservice, orderedCandidates)) {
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
                    System.out.println("First-Fit placement: could not place remaining modules for PR "
                            + placementRequest.getPlacementRequestId());
                    placementComplete = 1;
                }
            }

            updateGatewayFogAssociation(placementRequest);
        }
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
