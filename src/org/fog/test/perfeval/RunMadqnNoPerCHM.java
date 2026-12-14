package org.fog.test.perfeval;

import org.cloudbus.cloudsim.Log;
import org.fog.dqn.DqnBridgeConfig;
import org.fog.dqn.DqnCsvBridge;
import org.fog.placement.PlacementLogicFactory;
import org.fog.utils.SimulationBenchmarkResults;

/**
 * Evalue le modele MADQN sans PER (IQL partage, replay uniforme)
 * et sauvegarde dans results/madqn_no_per_results.txt.
 *
 * Prealable : train_madqn_no_per.py deja lance, epsilon=0.
 */
public class RunMadqnNoPerCHM {

    public static void main(String[] args) {
        Log.printLine("Lancement CHM - MADQN (sans PER)");
        try {
            DqnBridgeConfig.setPredictModelFile(DqnBridgeConfig.MADQN_NO_PER_MODEL);
            DqnBridgeConfig.enableForRun();
            DqnCsvBridge.reset();

            if (args.length >= 1 && "nopython".equalsIgnoreCase(args[0])) {
                DqnBridgeConfig.setInvokePython(false);
                Log.printLine("Mode MADQN sans PER sans appel Python (greedy fallback)");
            }

            CardiovascularHealthMonitoringApplication.runBenchmark(
                    PlacementLogicFactory.DQN_MICROSERVICES_PLACEMENT,
                    "MADQN",
                    SimulationBenchmarkResults.MADQN_NO_PER_RESULTS_FILE);
        } catch (Exception e) {
            e.printStackTrace();
            Log.printLine("Erreur pendant la simulation MADQN sans PER");
        } finally {
            DqnBridgeConfig.disable();
        }
    }
}
