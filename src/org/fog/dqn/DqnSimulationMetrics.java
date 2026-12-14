package org.fog.dqn;

import org.fog.application.AppLoop;
import org.fog.application.Application;
import org.fog.entities.FogDevice;
import org.fog.placement.MicroservicesController;
import org.fog.utils.TimeKeeper;

import java.util.Map;

/**
 * Cumulative latency (TimeKeeper) and energy (FogDevice) as reported at end of simulation.
 */
public final class DqnSimulationMetrics {

    private DqnSimulationMetrics() {
    }

    public static double cumulativeLatencyMs(MicroservicesController controller) {
        return computeTotalCumulativeLatency(controller);
    }

    public static double cumulativeEnergy(MicroservicesController controller) {
        return computeTotalEnergy(controller);
    }

    private static double computeTotalCumulativeLatency(MicroservicesController controller) {
        double total = 0;
        Map<String, Application> applications = controller.getApplicationsMap();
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

    private static double computeTotalEnergy(MicroservicesController controller) {
        double total = 0;
        for (FogDevice device : controller.getFogDevicesList()) {
            total += device.getEnergyConsumption();
        }
        return total;
    }
}
