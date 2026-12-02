package com.olivesmart;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import com.sun.net.httpserver.HttpServer;

/** Faux service FastAPI pour les tests : réponses contrôlées, requêtes reçues enregistrées. */
public class FauxServiceInference {
    public enum Mode { ACCEPTE, SUSPENDU, ECHEC, REJET_400, REJET_422 }

    public volatile Mode mode = Mode.ACCEPTE;

    /** Détection de couronnes (parcours distinct) : réponses du faux /couronnes/detections. */
    public enum ModeCouronnes { TERMINEE, EN_COURS, ECHEC, REFUS_ECHELLE }

    public volatile ModeCouronnes modeCouronnes = ModeCouronnes.TERMINEE;
    public final List<String> requetesCouronnes = new CopyOnWriteArrayList<>();
    public final List<String> requetesPost = new CopyOnWriteArrayList<>();
    /** corps reçus sur POST /images/profil (contrôle d'entrée multi-source) */
    public final List<String> requetesProfil = new CopyOnWriteArrayList<>();
    /** faux : /images/profil répond 503 (service indisponible) */
    public volatile boolean profilIndisponible = false;
    /** identifiants d'arbres (tree_id) à renvoyer dans les résultats */
    public volatile List<Long> treeIds = new ArrayList<>();
    private final HttpServer serveur;

    /** Port du premier faux service : une nouvelle instance (après arreter()) le réutilise, car le contexte Spring
     *  garde l'URL résolue au démarrage ; sinon les tests exécutés après serviceInjoignable n'atteindraient plus le faux. */
    private static volatile int portInitial = 0;

    public FauxServiceInference() throws IOException {
        HttpServer s;
        try {
            s = HttpServer.create(new InetSocketAddress("127.0.0.1", portInitial), 0);
        } catch (java.net.BindException e) {
            s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        }
        serveur = s;
        if (portInitial == 0) portInitial = serveur.getAddress().getPort();
        serveur.createContext("/", ex -> {
            String p = ex.getRequestURI().getPath();
            String m = ex.getRequestMethod();
            int code = 200;
            String corps;
            if (p.equals("/health")) {
                corps = "{\"statut\":\"ok\",\"modele_charge\":true}";
            } else if (p.equals("/model/info")) {
                corps = "{\"nom\":\"faux\",\"seuil\":0.718514}";
            } else if (p.equals("/analyses") && m.equals("POST")) {
                requetesPost.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                if (mode == Mode.REJET_400) {
                    code = 400;
                    corps = "{\"detail\":{\"code\":\"FICHIER_INVALIDE\",\"message\":\"Fichier introuvable\"}}";
                } else if (mode == Mode.REJET_422) {     // refus du contrôle d'entrée multi-source : aucune analyse créée
                    code = 422;
                    corps = "{\"detail\":{\"code\":\"EXPLORATOIRE_DESACTIVE\",\"route\":\"EXPLORATORY\","
                            + "\"message\":\"Entrées hors du domaine validé\",\"compatibilite\":{\"codes\":[\"PRETRAITEMENT_REQUIS\"]}}}";
                } else {
                    code = 202;
                    corps = "{\"id\":\"abc123\",\"statut\":\"EN_ATTENTE\",\"etape\":\"en file d'attente\"}";
                }
            } else if (p.equals("/images/profil") && m.equals("POST")) {
                requetesProfil.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                if (profilIndisponible) {
                    code = 503;
                    corps = "{\"detail\":{\"code\":\"MODELE_INDISPONIBLE\"}}";
                } else {
                    corps = "{\"profil\":{\"type_detecte\":\"satellite_rgb\",\"type_retenu\":\"satellite_rgb\","
                            + "\"roles_bandes\":[\"R\",\"G\",\"B\"],\"resolution_native_m\":0.5},"
                            + "\"controles_siamese_v2\":{\"C2_bandes_rgb\":\"ok\"},"
                            + "\"route_si_paire_homogene\":{\"route\":\"IN_DOMAIN\"}}";
                }
            } else if (p.equals("/analyses/abc123")) {
                corps = mode == Mode.ECHEC
                        ? "{\"id\":\"abc123\",\"statut\":\"ECHEC\",\"etape\":\"échec\",\"erreur\":{\"type\":\"DONNEES_INVALIDES\",\"message\":\"Aucun arbre dans l'emprise des rasters.\"}}"
                        : "{\"id\":\"abc123\",\"statut\":\"TERMINEE\",\"etape\":\"terminée\"}";
            } else if (p.equals("/analyses/abc123/results")) {
                corps = resultats();
            } else if (p.equals("/couronnes/modele")) {
                corps = "{\"nom\":\"couronnes_yolo11n\",\"seuil_score\":0.39451,\"onnx_sha256\":\"78c19475\"}";
            } else if (p.equals("/couronnes/detections") && m.equals("POST")) {
                requetesCouronnes.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                if (modeCouronnes == ModeCouronnes.REFUS_ECHELLE) {   // contrôle d'entrée : aucune détection créée
                    code = 422;
                    corps = "{\"detail\":{\"code\":\"ECHELLE_INCOMPATIBLE\",\"message\":\"Résolution 50.0 cm/px hors de la plage d'utilisation\"}}";
                } else {
                    code = 202;
                    corps = "{\"id\":\"det123\",\"statut\":\"EN_ATTENTE\",\"etape\":\"en file d'attente\",\"statut_compatibilite\":\"DOMAINE_VALIDE\","
                            + "\"avertissements\":[],\"tuiles_prevues\":108}";
                }
            } else if (p.equals("/couronnes/detections/det123")) {
                corps = switch (modeCouronnes) {
                    case EN_COURS -> "{\"id\":\"det123\",\"statut\":\"EN_COURS\",\"etape\":\"tuile 26/108\"}";
                    case ECHEC -> "{\"id\":\"det123\",\"statut\":\"ECHEC\",\"etape\":\"échec\",\"erreur\":{\"type\":\"FICHIER_ILLISIBLE\",\"message\":\"Décodage impossible\"}}";
                    default -> "{\"id\":\"det123\",\"statut\":\"TERMINEE\",\"etape\":\"terminée\"}";
                };
            } else if (p.equals("/couronnes/detections/det123/resultats")) {
                corps = "{\"id\":\"det123\",\"modele\":{\"nom\":\"couronnes_yolo11n\",\"onnx_sha256\":\"78c19475\"},\"seuil_score\":0.39451,"
                        + "\"image\":{\"fichier\":\"ortho.tif\",\"largeur_px\":5472,\"hauteur_px\":3648,\"gsd_cm\":1.673,\"georeference\":true,\"crs\":\"EPSG:32629\"},"
                        + "\"statut_compatibilite\":\"DOMAINE_VALIDE\",\"avertissements\":[],\"tuiles\":{\"nombre\":108,\"chevauchement_px\":320},"
                        + "\"nb_couronnes\":3,\"confiance\":{\"moyenne\":0.7,\"mediane\":0.7,\"min\":0.5,\"max\":0.9},"
                        + "\"apercu\":{\"facteur\":0.2924,\"largeur_px\":1600,\"hauteur_px\":1067},\"duree_s\":9.1,\"message\":\"Image dans les conditions évaluées\","
                        + "\"avertissement\":\"pas un diagnostic\",\"couronnes\":["
                        + "{\"id\":1,\"x1\":10,\"y1\":20,\"x2\":160,\"y2\":170,\"score\":0.9,\"coupee_bord_tuile\":false,\"diametre_m\":2.51,"
                        + "\"lon\":-11.35,\"lat\":32.88,\"x_crs\":280001.4,\"y_crs\":3639998.5,"
                        + "\"contour_wgs84\":[[-11.351,32.881],[-11.350,32.881],[-11.350,32.880],[-11.351,32.880],[-11.351,32.881]]},"
                        + "{\"id\":2,\"x1\":300,\"y1\":20,\"x2\":450,\"y2\":170,\"score\":0.7,\"coupee_bord_tuile\":true,\"diametre_m\":2.51,"
                        + "\"lon\":-11.349,\"lat\":32.88},"
                        + "{\"id\":3,\"x1\":600,\"y1\":20,\"x2\":750,\"y2\":170,\"score\":0.5,\"coupee_bord_tuile\":false,\"diametre_m\":2.51,"
                        + "\"lon\":-11.348,\"lat\":32.88},"
                        // score sous le seuil (ne doit jamais arriver) : Spring doit l'écarter
                        + "{\"id\":4,\"x1\":900,\"y1\":20,\"x2\":1050,\"y2\":170,\"score\":0.2,\"coupee_bord_tuile\":false}]}";
            } else {
                code = 404;
                corps = "{\"detail\":{\"code\":\"ANALYSE_INCONNUE\"}}";
            }
            byte[] b = corps.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(code, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        serveur.start();
    }

    private String resultats() {
        boolean susp = mode == Mode.SUSPENDU;
        StringBuilder sb = new StringBuilder();
        String[][] cas = {   // score, décision hors G4, catégorie hors G4
                {"0.95", "alerte_forte", "alerte"}, {"0.80", "alerte_a_verifier", "alerte"},
                {"0.10", "pas_d_alerte", "non_alerte"}, {"0.50", "image_non_exploitable", "non_evaluable"}};
        for (int i = 0; i < treeIds.size(); i++) {
            String[] c = cas[i % cas.length];
            if (i > 0) sb.append(',');
            // en mode SUSPENDU, on renvoie volontairement la catégorie « hors G4 » pour vérifier que Spring la neutralise
            sb.append(String.format(java.util.Locale.ROOT,
                    "{\"tree_id\":%d,\"lon\":17.5,\"lat\":40.72,\"score\":%s,\"decision\":\"%s\",\"decision_hors_G4\":\"%s\",\"categorie\":\"%s\","
                            + "\"G1\":%s,\"G2\":false,\"G5\":false,\"recalage_verifiable\":true,\"decalage_px\":0.01,\"dlum\":1.0,\"noir_max\":0.0,\"bloc\":\"1_1\"}",
                    treeIds.get(i), c[0], susp ? "lot_suspendu" : c[1], c[1], c[2], c[1].equals("image_non_exploitable")));
        }
        return "{\"id\":\"abc123\",\"statut_lot\":\"" + (susp ? "SUSPENDU" : "ACCEPTE") + "\",\"message_lot\":\"msg\",\"avertissement\":\"x\","
                + "\"seuil\":0.718514,\"bande_incertitude_G3\":[0.506,0.931],\"modele\":{\"checkpoint_sha256\":\"889543\"},"
                + "\"resume\":{\"taux_alerte_lot\":" + (susp ? "0.13" : "0.04") + ",\"G4_lot_suspendu\":" + susp + "},\"arbres\":[" + sb + "]}";
    }

    public String url() {
        return "http://127.0.0.1:" + serveur.getAddress().getPort();
    }

    public void arreter() {
        serveur.stop(0);
    }
}
