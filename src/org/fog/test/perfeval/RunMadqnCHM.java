package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Evalue le modele MADQN (IQL partage, un Q par noeud fog)
 * et sauvegarde dans results/madqn_results.txt.
 *
 * Prealable : train_madqn.py deja lance, epsilon=0.
 */
public class RunMadqnCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - MADQN");
        try {
            DqnBridgeConfig.setPredictModelFile(DqnBridgeConfig.MADQN_MODEL);
            DqnBridgeConfig.enableForRun();
            DqnCsvBridge.reset();

            if (args.length >= 1 && "nopython".equalsIgnoreCase(args[0])) {
                DqnBridgeConfig.setInvokePython(false);
                Log.printLine("Mode MADQN sans appel Python (greedy fallback)");
            }

            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT,
                    "MADQN+PER",
                    SimulationBenchmarkResults.MADQN_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation MADQN");
        } finally {
            DqnBridgeConfig.disable();
        }
    }
}
