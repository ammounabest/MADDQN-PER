package org.fog.placement;

import org.fog.application.Application;
import org.fog.entities.PlacementRequest;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Random placement across all fog nodes: pick a FON at random, retry until success or cloud fallback.
 */
public class RandomMicroservicePlacementLogic extends DomainMicroservicePlacementLogic {

    private final Random random = new Random();

    public RandomMicroservicePlacementLogic(int fonID) {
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

            List<Integer> fogCandidates = getFogCandidates(placementRequest);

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
                    if (tryPlaceOnRandomCandidates(placementRequest, app, microservice, fogCandidates)) {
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
                    System.out.println("Random placement: could not place remaining modules for PR "
                            + placementRequest.getPlacementRequestId());
                    placementComplete = 1;
                }
            }

            updateGatewayFogAssociation(placementRequest);
        }
    }

    private boolean tryPlaceOnRandomCandidates(PlacementRequest placementRequest, Application app, String microservice,
                                               List<Integer> candidates) {
        List<Integer> remaining = new ArrayList<>(candidates);
        while (!remaining.isEmpty()) {
            int index = random.nextInt(remaining.size());
            int deviceId = remaining.remove(index);
            if (tryPlaceModule(placementRequest, app, microservice, deviceId)) {
                return true;
            }
        }
        return false;
    }
}
