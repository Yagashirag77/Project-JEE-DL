package com.olivesmart.service;

import java.time.Instant;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionTemplate;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.domain.CouronneDetectee;
import com.olivesmart.domain.DetectionCouronnes;
import com.olivesmart.domain.Parcelle;
import com.olivesmart.repository.CouronneDetecteeRepository;
import com.olivesmart.repository.DetectionCouronnesRepository;
import com.olivesmart.repository.ParcelleRepository;
import com.olivesmart.service.InferenceClient.InferenceException;
import com.olivesmart.web.ApiException;

/**
 * Parcours « Détection des oliviers » : soumission à FastAPI (/couronnes/detections), suivi par sondage, enregistrement des
 * couronnes. Indépendant de l'analyse temporelle (AnalyseService) : autres entités, autre modèle, aucune décision de santé.
 * Une image refusée par le contrôle d'entrée (HTTP 422) donne une détection en ECHEC avec le code du refus : aucune
 * couronne n'est enregistrée ni inventée.
 */
@Service
public class DetectionCouronnesService {
    private static final Logger log = LoggerFactory.getLogger(DetectionCouronnesService.class);
    private static final int ECHECS_SONDAGE_MAX = 20;
    public static final List<String> EXTENSIONS = List.of("jpg", "jpeg", "png", "tif", "tiff");

    private final DetectionCouronnesRepository detections;
    private final CouronneDetecteeRepository couronnes;
    private final ParcelleRepository parcelles;
    private final InferenceClient inference;
    private final StockageService stockage;
    private final ObjectMapper json;
    private final TransactionTemplate tx;
    private final Map<Long, Integer> echecsSondage = new java.util.concurrent.ConcurrentHashMap<>();

    public DetectionCouronnesService(DetectionCouronnesRepository detections, CouronneDetecteeRepository couronnes,
                                     ParcelleRepository parcelles, InferenceClient inference, StockageService stockage,
                                     ObjectMapper json, TransactionTemplate tx) {
        this.detections = detections; this.couronnes = couronnes; this.parcelles = parcelles; this.inference = inference;
        this.stockage = stockage; this.json = json; this.tx = tx;
    }

    /** Crée la détection (fichier déjà enregistré ou référencé) et la soumet à FastAPI. */
    public DetectionCouronnes lancer(String chemin, String nomOriginal, long taille, String origine, Long parcelleId,
                                     String libelle, Double gsdCm, Integer chevauchementPx) {
        if (gsdCm != null && (gsdCm < 0.1 || gsdCm > 100)) {
            throw ApiException.invalide("REQUETE_INVALIDE", "Résolution déclarée invraisemblable : " + gsdCm + " cm/px.");
        }
        if (chevauchementPx != null && (chevauchementPx < 0 || chevauchementPx > 600)) {
            throw ApiException.invalide("REQUETE_INVALIDE", "Chevauchement attendu entre 0 et 600 px.");
        }
        DetectionCouronnes d = tx.execute(s -> {
            DetectionCouronnes n = new DetectionCouronnes();
            if (parcelleId != null) {
                n.parcelle = parcelles.findById(parcelleId).orElseThrow(() -> ApiException.introuvable("Parcelle", parcelleId));
            }
            n.chemin = chemin; n.nomOriginal = nomOriginal; n.tailleOctets = taille; n.origine = origine;
            n.libelle = libelle; n.gsdCmDeclaree = gsdCm; n.chevauchementPx = chevauchementPx;
            n.statut = DetectionCouronnes.Statut.SOUMISE; n.etape = "préparation";
            return detections.save(n);
        });
        soumettre(d.id);
        return charger(d.id);
    }

    public DetectionCouronnes relancer(Long id) {
        tx.executeWithoutResult(s -> {
            DetectionCouronnes d = charger(id);
            if (d.statut != DetectionCouronnes.Statut.ECHEC) {
                throw ApiException.conflit("NON_RELANCABLE", "Seule une détection en échec peut être relancée.");
            }
            couronnes.supprimerDeDetection(id);
            d.statut = DetectionCouronnes.Statut.SOUMISE; d.erreurType = null; d.erreurMessage = null; d.inferenceId = null;
            d.termineeLe = null; d.etape = "relance"; d.nbCouronnes = null;
        });
        soumettre(id);
        return charger(id);
    }

    private void soumettre(Long id) {
        DetectionCouronnes d = charger(id);
        try {
            var st = inference.soumettreDetection(new InferenceClient.DemandeDetection(d.chemin, d.gsdCmDeclaree, d.chevauchementPx,
                    "spring-couronnes-" + id));
            tx.executeWithoutResult(s -> {
                DetectionCouronnes x = charger(id);
                x.inferenceId = st.id(); x.etape = st.etape(); x.statutCompatibilite = st.statutCompatibilite();
                x.avertissements = joindre(st.avertissements()); x.nbTuiles = st.tuilesPrevues();
            });
        } catch (InferenceException e) {
            marquerEchec(id, e.type, e.getMessage());     // 422 : refus du contrôle d'entrée, aucune détection côté FastAPI
        }
    }

    @Scheduled(fixedDelayString = "${olivesmart.inference.poll-interval-ms:3000}")
    public void sonder() {
        for (DetectionCouronnes d : detections.findByStatutIn(EnumSet.of(DetectionCouronnes.Statut.SOUMISE, DetectionCouronnes.Statut.EN_COURS))) {
            if (d.inferenceId == null) continue;
            try {
                synchroniser(d.id);
            } catch (RuntimeException e) {
                log.warn("Sondage de la détection {} : {}", d.id, e.getMessage());
            }
        }
    }

    public DetectionCouronnes synchroniser(Long id) {
        DetectionCouronnes d = charger(id);
        if (d.inferenceId == null || !(d.statut == DetectionCouronnes.Statut.SOUMISE || d.statut == DetectionCouronnes.Statut.EN_COURS)) {
            return d;
        }
        InferenceClient.StatutDetection st;
        try {
            st = inference.statutDetection(d.inferenceId);
            echecsSondage.remove(id);
        } catch (InferenceException e) {
            if (e.httpStatus == 404) {
                marquerEchec(id, "DETECTION_INCONNUE", "Le service d'inférence ne connaît plus cette détection (stockage réinitialisé ?).");
            } else if (echecsSondage.merge(id, 1, Integer::sum) >= ECHECS_SONDAGE_MAX) {
                marquerEchec(id, e.type, e.getMessage());
            } else {
                tx.executeWithoutResult(s -> charger(id).etape = "service d'inférence momentanément injoignable, nouvel essai");
            }
            return charger(id);
        }
        switch (st.statut()) {
            case "EN_ATTENTE", "EN_COURS" -> tx.executeWithoutResult(s -> {
                DetectionCouronnes x = charger(id);
                x.statut = "EN_COURS".equals(st.statut()) ? DetectionCouronnes.Statut.EN_COURS : DetectionCouronnes.Statut.SOUMISE;
                x.etape = st.etape();
            });
            case "ECHEC" -> {
                Map<String, Object> err = st.erreur() == null ? Map.of() : st.erreur();
                marquerEchec(id, String.valueOf(err.getOrDefault("type", "ECHEC_DETECTION")), String.valueOf(err.getOrDefault("message", "échec")));
            }
            case "TERMINEE" -> enregistrer(id);
            default -> log.warn("Statut inattendu {} pour la détection {}", st.statut(), id);
        }
        return charger(id);
    }

    private void enregistrer(Long id) {
        InferenceClient.ResultatsDetection r;
        try {
            r = inference.resultatsDetection(charger(id).inferenceId);
        } catch (InferenceException e) {
            marquerEchec(id, e.type, e.getMessage());
            return;
        }
        tx.executeWithoutResult(s -> {
            DetectionCouronnes d = charger(id);
            if (d.statut == DetectionCouronnes.Statut.TERMINEE) return;
            List<CouronneDetectee> lignes = new ArrayList<>();
            for (var c : r.couronnes() == null ? List.<InferenceClient.CouronneResultat>of() : r.couronnes()) {
                if (c.score() < r.seuilScore()) continue;            // ceinture et bretelles : jamais sous le seuil validé
                CouronneDetectee x = new CouronneDetectee();
                x.detection = d; x.numero = c.id(); x.x1 = c.x1(); x.y1 = c.y1(); x.x2 = c.x2(); x.y2 = c.y2(); x.score = c.score();
                x.coupeeBordTuile = c.coupeeBordTuile(); x.diametreM = c.diametreM(); x.longitude = c.lon(); x.latitude = c.lat();
                x.xCrs = c.xCrs(); x.yCrs = c.yCrs();
                try {
                    x.contourWgs84 = c.contourWgs84() == null ? null : json.writeValueAsString(c.contourWgs84());
                } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                    throw new IllegalStateException(e);
                }
                lignes.add(x);
            }
            couronnes.saveAll(lignes);
            d.statut = DetectionCouronnes.Statut.TERMINEE; d.etape = "terminée"; d.termineeLe = Instant.now();
            d.nbCouronnes = lignes.size(); d.seuil = r.seuilScore(); d.statutCompatibilite = r.statutCompatibilite();
            d.avertissements = joindre(r.avertissements()); d.message = tronquer(r.message(), 1000); d.dureeS = r.dureeS();
            d.modeleSha256 = r.modele() == null ? null : String.valueOf(r.modele().get("onnx_sha256"));
            JsonNode im = r.image();
            if (im != null) {
                d.largeurPx = im.path("largeur_px").isNumber() ? im.path("largeur_px").asInt() : null;
                d.hauteurPx = im.path("hauteur_px").isNumber() ? im.path("hauteur_px").asInt() : null;
                d.gsdCm = im.path("gsd_cm").isNumber() ? im.path("gsd_cm").asDouble() : null;
                d.georeference = im.path("georeference").asBoolean(false);
                d.crs = im.path("crs").isTextual() ? im.path("crs").asText() : null;
            }
            JsonNode cf = r.confiance();
            if (cf != null && !cf.isNull()) {
                d.confianceMoyenne = cf.path("moyenne").asDouble(); d.confianceMin = cf.path("min").asDouble(); d.confianceMax = cf.path("max").asDouble();
            }
            if (r.tuiles() != null) d.nbTuiles = r.tuiles().path("nombre").asInt();
            if (r.apercu() != null) d.apercuFacteur = r.apercu().path("facteur").asDouble();
        });
    }

    private void marquerEchec(Long id, String type, String message) {
        tx.executeWithoutResult(s -> {
            DetectionCouronnes d = charger(id);
            d.statut = DetectionCouronnes.Statut.ECHEC; d.erreurType = tronquer(type, 40); d.etape = "échec";
            d.erreurMessage = tronquer(message, 1900); d.termineeLe = Instant.now();
        });
        echecsSondage.remove(id);
    }

    /** Fichier d'aperçu écrit par FastAPI dans le stockage partagé (storage/couronnes/<id>/apercu.jpg). */
    public java.nio.file.Path apercu(DetectionCouronnes d) {
        if (d.statut != DetectionCouronnes.Statut.TERMINEE || d.inferenceId == null) {
            throw ApiException.conflit("RESULTATS_NON_DISPONIBLES", "La détection est " + d.statut + " : pas d'aperçu.");
        }
        java.nio.file.Path p = stockage.racine().resolve("couronnes").resolve(d.inferenceId).resolve("apercu.jpg").normalize();
        if (!p.startsWith(stockage.racine()) || !java.nio.file.Files.isRegularFile(p)) {
            throw ApiException.introuvable("Aperçu de la détection", d.id);
        }
        return p;
    }

    public DetectionCouronnes charger(Long id) {
        return detections.findById(id).orElseThrow(() -> ApiException.introuvable("Détection", id));
    }

    public Parcelle parcelleOuNull(Long id) {
        return id == null ? null : parcelles.findById(id).orElseThrow(() -> ApiException.introuvable("Parcelle", id));
    }

    private static String joindre(List<String> l) {
        return l == null || l.isEmpty() ? null : tronquer(String.join(" | ", l), 2000);
    }

    private static String tronquer(String s, int n) {
        return s != null && s.length() > n ? s.substring(0, n) : s;
    }
}
