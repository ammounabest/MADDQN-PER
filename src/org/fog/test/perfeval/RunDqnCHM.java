package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Lance la simulation CHM avec placement DQN (pont CSV Java/Python) et sauvegarde les resultats.
 */
public class RunDqnCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - DQN");
        boolean failed = false;
        try {
            DqnBridgeConfig.setPredictModelFile(DqnBridgeConfig.DQN_CLASSIC_MODEL);
            DqnBridgeConfig.enableForRun();
            DqnCsvBridge.reset();

            if (args.length >= 1 && "nopython".equalsIgnoreCase(args[0])) {
                DqnBridgeConfig.setInvokePython(false);
                Log.printLine("Mode DQN sans appel Python (greedy fallback)");
            }

            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT,
                    "DQN",
                    SimulationBenchmarkResults.DQN_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation DQN");
            failed = true;
        } finally {
            DqnBridgeConfig.disable();
        }
        if (failed) {
            System.exit(1);
        }
    }
}
