package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Lance la simulation CHM avec la politique First-Fit et sauvegarde les resultats.
 */
public class RunFirstFitCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - First-Fit");
        try {
            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.FIRST_FIT_MICROSERVICES_PLACEMENT,
                    "First-Fit",
                    SimulationBenchmarkResults.FIRST_FIT_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation First-Fit");
        }
    }
}
