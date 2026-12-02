package com.olivesmart.service;

import java.time.Instant;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionTemplate;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.olivesmart.domain.Analyse;
import com.olivesmart.domain.ImageParcelle;
import com.olivesmart.domain.Olivier;
import com.olivesmart.domain.Parcelle;
import com.olivesmart.domain.ResultatArbre;
import com.olivesmart.repository.AnalyseRepository;
import com.olivesmart.repository.ImageParcelleRepository;
import com.olivesmart.repository.OlivierRepository;
import com.olivesmart.repository.ParcelleRepository;
import com.olivesmart.repository.ResultatArbreRepository;
import com.olivesmart.service.InferenceClient.InferenceException;
import com.olivesmart.web.ApiException;

/**
 * Orchestration des analyses : préparation des arbres, soumission à FastAPI, suivi (sondage périodique),
 * enregistrement des résultats. Un lot suspendu par G4 est enregistré avec statutLot = SUSPENDU et toutes ses
 * décisions en catégorie « suspendu » : il n'est jamais présenté comme une prédiction exploitable.
 */
@Service
public class AnalyseService {
    private static final Logger log = LoggerFactory.getLogger(AnalyseService.class);
    private static final int ECHECS_SONDAGE_MAX = 20;

    private final AnalyseRepository analyses;
    private final ParcelleRepository parcelles;
    private final ImageParcelleRepository images;
    private final OlivierRepository oliviers;
    private final ResultatArbreRepository resultats;
    private final InferenceClient inference;
    private final StockageService stockage;
    private final ObjectMapper json;
    private final TransactionTemplate tx;
    private final Map<Long, Integer> echecsSondage = new java.util.concurrent.ConcurrentHashMap<>();

    public AnalyseService(AnalyseRepository analyses, ParcelleRepository parcelles, ImageParcelleRepository images,
                          OlivierRepository oliviers, ResultatArbreRepository resultats, InferenceClient inference,
                          StockageService stockage, ObjectMapper json, TransactionTemplate tx) {
        this.analyses = analyses; this.parcelles = parcelles; this.images = images; this.oliviers = oliviers;
        this.resultats = resultats; this.inference = inference; this.stockage = stockage; this.json = json; this.tx = tx;
    }

    // ------------------------------------------------------------------------------------------ lancement
    public Analyse lancer(Long parcelleId, Long imageAvantId, Long imageApresId, boolean corrigerRecalage) {
        Analyse a = tx.execute(s -> {
            Parcelle p = parcelles.findById(parcelleId).orElseThrow(() -> ApiException.introuvable("Parcelle", parcelleId));
            ImageParcelle av = images.findById(imageAvantId).orElseThrow(() -> ApiException.introuvable("Image", imageAvantId));
            ImageParcelle ap = images.findById(imageApresId).orElseThrow(() -> ApiException.introuvable("Image", imageApresId));
            if (!av.parcelle.id.equals(parcelleId) || !ap.parcelle.id.equals(parcelleId)) {
                throw ApiException.invalide("IMAGE_HORS_PARCELLE", "Les deux images doivent appartenir à la parcelle " + parcelleId + ".");
            }
            if (av.id.equals(ap.id)) throw ApiException.invalide("IMAGES_IDENTIQUES", "Choisir deux images différentes.");
            if (av.dateAcquisition != null && ap.dateAcquisition != null && !av.dateAcquisition.isBefore(ap.dateAcquisition)) {
                throw ApiException.invalide("ORDRE_DES_DATES", "L'image « avant » doit être antérieure à l'image « après ».");
            }
            if (oliviers.countByParcelleId(parcelleId) == 0) {
                throw ApiException.invalide("AUCUN_OLIVIER", "Importer les oliviers de la parcelle avant de lancer une analyse.");
            }
            Analyse n = new Analyse();
            n.parcelle = p; n.imageAvant = av; n.imageApres = ap; n.corrigerRecalage = corrigerRecalage;
            n.statut = Analyse.Statut.SOUMISE; n.etape = "préparation";
            return analyses.save(n);
        });
        soumettre(a.id);
        return analyses.findById(a.id).orElseThrow();
    }

    /** Relance une analyse en échec (par exemple service d'inférence indisponible au moment de la soumission). */
    public Analyse relancer(Long id) {
        tx.executeWithoutResult(s -> {
            Analyse a = charger(id);
            if (a.statut != Analyse.Statut.ECHEC) throw ApiException.conflit("NON_RELANCABLE", "Seule une analyse en échec peut être relancée.");
            resultats.supprimerDeAnalyse(id);
            a.statut = Analyse.Statut.SOUMISE; a.erreurType = null; a.erreurMessage = null; a.inferenceId = null;
            a.statutLot = null; a.termineeLe = null; a.etape = "relance";
        });
        soumettre(id);
        return charger(id);
    }

    private void soumettre(Long id) {
        // 1) GeoJSON des oliviers (tree_id = identifiant interne de l'olivier)
        record Prep(String arbres, String avant, String apres, boolean corriger, int n,
                    String capteurAvant, String capteurApres, String dateAvant, String dateApres, String typeAvant, String typeApres) {}
        Prep prep = tx.execute(s -> {
            Analyse a = charger(id);
            List<Olivier> liste = oliviers.findByParcelleIdOrderById(a.parcelle.id);
            ObjectNode fc = json.createObjectNode().put("type", "FeatureCollection");
            ArrayNode feats = fc.putArray("features");
            for (Olivier o : liste) {
                ObjectNode f = feats.addObject().put("type", "Feature");
                f.putObject("properties").put("tree_id", o.id).put("identifiant", o.identifiantExterne);
                f.putObject("geometry").put("type", "Point").putArray("coordinates").add(o.longitude).add(o.latitude);
            }
            String chemin;
            try {
                chemin = stockage.ecrire("spring/analyses/" + id + "/arbres.geojson", json.writeValueAsBytes(fc));
            } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                throw new IllegalStateException(e);
            }
            a.nbArbresEnvoyes = liste.size();
            ImageParcelle av = a.imageAvant, ap = a.imageApres;
            return new Prep(chemin, av.chemin, ap.chemin, a.corrigerRecalage, liste.size(), av.capteur, ap.capteur,
                    av.dateAcquisition == null ? null : av.dateAcquisition.toString(),
                    ap.dateAcquisition == null ? null : ap.dateAcquisition.toString(), av.typeDeclare, ap.typeDeclare);
        });
        // 2) soumission HTTP (hors transaction)
        try {
            var st = inference.soumettre(new InferenceClient.DemandeAnalyse(prep.avant, prep.apres, prep.arbres, prep.corriger,
                    "spring-" + id, prep.capteurAvant, prep.capteurApres, prep.dateAvant, prep.dateApres, prep.typeAvant, prep.typeApres));
            tx.executeWithoutResult(s -> {
                Analyse a = charger(id);
                a.inferenceId = st.id(); a.statut = Analyse.Statut.SOUMISE; a.etape = st.etape(); a.route = st.route();
            });
        } catch (InferenceException e) {
            // refus du contrôle d'entrée (422) : aucune analyse n'existe côté FastAPI, donc aucun score ; la route est conservée
            if (e.route != null) tx.executeWithoutResult(s -> charger(id).route = e.route);
            marquerEchec(id, e.type, e.getMessage());
        }
    }

    // ------------------------------------------------------------------------------------------ suivi
    @Scheduled(fixedDelayString = "${olivesmart.inference.poll-interval-ms:3000}")
    public void sonder() {
        for (Analyse a : analyses.findByStatutIn(EnumSet.of(Analyse.Statut.SOUMISE, Analyse.Statut.EN_COURS))) {
            if (a.inferenceId == null) continue;
            try {
                synchroniser(a.id);
            } catch (RuntimeException e) {
                log.warn("Sondage de l'analyse {} : {}", a.id, e.getMessage());
            }
        }
    }

    /** Met à jour une analyse depuis FastAPI ; enregistre les résultats quand elle est terminée. */
    public Analyse synchroniser(Long id) {
        Analyse a = charger(id);
        if (a.inferenceId == null || !(a.statut == Analyse.Statut.SOUMISE || a.statut == Analyse.Statut.EN_COURS)) return a;
        InferenceClient.StatutAnalyse st;
        try {
            st = inference.statut(a.inferenceId);
            echecsSondage.remove(id);
        } catch (InferenceException e) {
            if ("ANALYSE_INCONNUE".equals(e.type)) {
                marquerEchec(id, "ANALYSE_INCONNUE", "Le service d'inférence ne connaît plus cette analyse (stockage réinitialisé ?).");
            } else if (echecsSondage.merge(id, 1, Integer::sum) >= ECHECS_SONDAGE_MAX) {
                marquerEchec(id, e.type, e.getMessage());
            } else {
                tx.executeWithoutResult(s -> charger(id).etape = "service d'inférence momentanément injoignable, nouvel essai");
            }
            return charger(id);
        }
        switch (st.statut()) {
            case "EN_ATTENTE", "EN_COURS" -> tx.executeWithoutResult(s -> {
                Analyse x = charger(id);
                x.statut = "EN_COURS".equals(st.statut()) ? Analyse.Statut.EN_COURS : Analyse.Statut.SOUMISE;
                x.etape = st.etape();
            });
            case "ECHEC" -> {
                Map<String, Object> err = st.erreur() == null ? Map.of() : st.erreur();
                marquerEchec(id, String.valueOf(err.getOrDefault("type", "ECHEC_INFERENCE")), String.valueOf(err.getOrDefault("message", "échec")));
            }
            case "TERMINEE" -> enregistrerResultats(id);
            default -> log.warn("Statut inattendu {} pour l'analyse {}", st.statut(), id);
        }
        return charger(id);
    }

    private void enregistrerResultats(Long id) {
        InferenceClient.Resultats r;
        try {
            r = inference.resultats(charger(id).inferenceId);
        } catch (InferenceException e) {
            marquerEchec(id, e.type, e.getMessage());
            return;
        }
        tx.executeWithoutResult(s -> {
            Analyse a = charger(id);
            if (a.statut == Analyse.Statut.TERMINEE) return;           // déjà enregistrée (sondages concurrents)
            Map<String, Olivier> parId = oliviers.findByParcelleIdOrderById(a.parcelle.id).stream()
                    .collect(Collectors.toMap(o -> String.valueOf(o.id), Function.identity()));
            boolean suspendu = "SUSPENDU".equals(r.statutLot());
            List<ResultatArbre> lignes = new ArrayList<>(r.arbres().size());
            int alertes = 0, fortes = 0, nonEval = 0;
            for (var t : r.arbres()) {
                ResultatArbre ra = new ResultatArbre();
                ra.analyse = a;
                ra.olivier = parId.get(t.treeId());
                ra.identifiantExterne = ra.olivier != null ? ra.olivier.identifiantExterne : t.treeId();
                ra.longitude = t.lon(); ra.latitude = t.lat(); ra.score = t.score();
                ra.decision = t.decision(); ra.decisionHorsG4 = t.decisionHorsG4();
                // Ceinture et bretelles : un lot suspendu ne produit jamais de catégorie « alerte » ou « non_alerte ».
                ra.categorie = suspendu ? ResultatArbre.Categorie.suspendu : ResultatArbre.Categorie.valueOf(t.categorie());
                ra.g1 = t.g1(); ra.g2 = t.g2(); ra.g5 = t.g5(); ra.recalageVerifiable = t.recalageVerifiable();
                ra.decalagePx = t.decalagePx(); ra.dlum = t.dlum(); ra.noirMax = t.noirMax(); ra.bloc = t.bloc();
                if (ra.categorie == ResultatArbre.Categorie.alerte) { alertes++; if ("alerte_forte".equals(t.decision())) fortes++; }
                if (ra.categorie == ResultatArbre.Categorie.non_evaluable) nonEval++;
                lignes.add(ra);
            }
            resultats.saveAll(lignes);
            a.statut = Analyse.Statut.TERMINEE; a.etape = "terminée"; a.termineeLe = Instant.now();
            a.statutLot = suspendu ? Analyse.StatutLot.SUSPENDU : Analyse.StatutLot.ACCEPTE;
            a.messageLot = r.messageLot();
            a.nbArbresAnalyses = lignes.size();
            a.nbAlertes = suspendu ? 0 : alertes; a.nbAlertesFortes = suspendu ? 0 : fortes; a.nbNonEvaluables = nonEval;
            a.seuil = r.seuil();
            a.tauxAlerteLot = r.resume() != null ? r.resume().path("taux_alerte_lot").asDouble() : null;
            a.modeleSha256 = r.modele() != null ? String.valueOf(r.modele().get("checkpoint_sha256")) : null;
            if (r.resume() != null) {
                ObjectNode res = r.resume().deepCopy();
                if (r.bandeG3() != null) res.set("bande_incertitude_G3", json.valueToTree(r.bandeG3()));
                a.resumeJson = res.toString();
            }
        });
    }

    private void marquerEchec(Long id, String type, String message) {
        tx.executeWithoutResult(s -> {
            Analyse a = charger(id);
            a.statut = Analyse.Statut.ECHEC; a.erreurType = type; a.etape = "échec";
            a.erreurMessage = message != null && message.length() > 1900 ? message.substring(0, 1900) : message;
            a.termineeLe = Instant.now();
        });
        echecsSondage.remove(id);
    }

    private Analyse charger(Long id) {
        return analyses.findById(id).orElseThrow(() -> ApiException.introuvable("Analyse", id));
    }
}
