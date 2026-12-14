package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Evalue le modele Double DQN (meme pont Python que RunDqnCHM)
 * et sauvegarde dans results/ddqn_results.txt.
 *
 * Prealable : train_ddqn.py deja lance, epsilon=0.
 */
public class RunDoubleDqnCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - Double DQN");
        try {
            DqnBridgeConfig.setPredictModelFile(DqnBridgeConfig.DDQN_MODEL);
            DqnBridgeConfig.enableForRun();
            DqnCsvBridge.reset();

            if (args.length >= 1 && "nopython".equalsIgnoreCase(args[0])) {
                DqnBridgeConfig.setInvokePython(false);
                Log.printLine("Mode Double DQN sans appel Python (greedy fallback)");
            }

            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT,
                    "Double-DQN",
                    SimulationBenchmarkResults.DDQN_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation Double DQN");
        } finally {
            DqnBridgeConfig.disable();
        }
    }
}
