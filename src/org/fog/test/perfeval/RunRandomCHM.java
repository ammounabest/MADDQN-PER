package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Lance la simulation CHM avec la politique Random et sauvegarde les resultats.
 */
public class RunRandomCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - Random");
        try {
            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.RANDOM_MICROSERVICES_PLACEMENT,
                    "Random",
                    SimulationBenchmarkResults.RANDOM_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation Random");
        }
    }
}
