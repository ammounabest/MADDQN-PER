package org.fog.test.perfeval;

/**
 * Affiche les criteres d'un noeud fog sans lancer la simulation complete.
 * Usage : java org.fog.test.perfeval.RunAfficherNoeud [nomNoeud]
 * Exemple : java org.fog.test.perfeval.RunAfficherNoeud fog1
 */
public class RunAfficherNoeud {

    public static void main(String[] args) {
        String nom = (args.length > 0) ? args[0] : "fog1";
        try {
            CardiovascularHealthMonitoringApplication.afficherNoeudSeul(nom);
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
