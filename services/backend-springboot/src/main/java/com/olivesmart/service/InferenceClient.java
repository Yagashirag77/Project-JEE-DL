package com.olivesmart.service;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.springframework.http.HttpStatusCode;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.JsonNode;
import com.olivesmart.config.OliveSmartProperties;

/** Client HTTP du service FastAPI d'inférence. Toutes les erreurs réseau ou HTTP deviennent une InferenceException typée. */
@Component
public class InferenceClient {

    public static class InferenceException extends RuntimeException {
        /** SERVICE_INFERENCE_INJOIGNABLE | REQUETE_REJETEE | ANALYSE_INCONNUE | REPONSE_INVALIDE | SERVICE_INFERENCE_EN_ERREUR,
         *  ou, pour un refus du contrôle d'entrée (HTTP 422), son code : ENTREE_REJETEE | MODELE_SPECIALISE_REQUIS |
         *  EXPLORATOIRE_DESACTIVE | EXPLORATOIRE_NON_DEMANDE | INFERENCE_NON_AUTORISEE. */
        public final String type;
        public final int httpStatus;
        /** Route du contrôle d'entrée multi-source (IN_DOMAIN | EXPLORATORY | SPECIALIZED_MODEL_REQUIRED | REJECTED), si connue. */
        public final String route;

        public InferenceException(String type, int httpStatus, String message) {
            this(type, httpStatus, message, null);
        }

        public InferenceException(String type, int httpStatus, String message, String route) {
            super(message);
            this.type = type;
            this.httpStatus = httpStatus;
            this.route = route;
        }
    }

    /** Demande d'analyse. Capteurs et dates proviennent d'ImageParcelle : FastAPI les confronte aux métadonnées des fichiers. */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record DemandeAnalyse(@JsonProperty("image_avant") String imageAvant, @JsonProperty("image_apres") String imageApres,
                                 String arbres, @JsonProperty("corriger_recalage") boolean corrigerRecalage,
                                 @JsonProperty("reference_externe") String referenceExterne,
                                 @JsonProperty("capteur_avant") String capteurAvant, @JsonProperty("capteur_apres") String capteurApres,
                                 @JsonProperty("date_avant") String dateAvant, @JsonProperty("date_apres") String dateApres,
                                 @JsonProperty("type_image_avant") String typeImageAvant,
                                 @JsonProperty("type_image_apres") String typeImageApres) {
        public DemandeAnalyse(String imageAvant, String imageApres, String arbres, boolean corrigerRecalage, String referenceExterne) {
            this(imageAvant, imageApres, arbres, corrigerRecalage, referenceExterne, null, null, null, null, null, null);
        }
    }

    /** Demande de profil d'une image (POST /images/profil). */
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record DemandeProfil(String chemin, @JsonProperty("type_declare") String typeDeclare, String capteur, String date) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record StatutAnalyse(String id, String statut, String etape, @JsonProperty("statut_lot") String statutLot,
                                Map<String, Object> erreur, String route) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ArbreResultat(@JsonProperty("tree_id") String treeId, double lon, double lat, double score, String decision,
                                @JsonProperty("decision_hors_G4") String decisionHorsG4, String categorie,
                                @JsonProperty("G1") boolean g1, @JsonProperty("G2") boolean g2, @JsonProperty("G5") boolean g5,
                                @JsonProperty("recalage_verifiable") boolean recalageVerifiable,
                                @JsonProperty("decalage_px") double decalagePx, double dlum,
                                @JsonProperty("noir_max") double noirMax, String bloc) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Resultats(String id, @JsonProperty("statut_lot") String statutLot, @JsonProperty("message_lot") String messageLot,
                            String avertissement, double seuil, Map<String, Object> modele, JsonNode resume,
                            @JsonProperty("bande_incertitude_G3") List<Double> bandeG3,
                            List<ArbreResultat> arbres) {}

    // ------------------------------------------------------------------ détection de couronnes (YOLO11n, parcours distinct)
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record DemandeDetection(String image, @JsonProperty("gsd_cm") Double gsdCm,
                                   @JsonProperty("chevauchement_px") Integer chevauchementPx,
                                   @JsonProperty("reference_externe") String referenceExterne) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record StatutDetection(String id, String statut, String etape, Map<String, Object> erreur,
                                  @JsonProperty("statut_compatibilite") String statutCompatibilite,
                                  List<String> avertissements, @JsonProperty("tuiles_prevues") Integer tuilesPrevues) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record CouronneResultat(int id, double x1, double y1, double x2, double y2, double score,
                                   @JsonProperty("coupee_bord_tuile") boolean coupeeBordTuile,
                                   @JsonProperty("diametre_m") Double diametreM, Double lon, Double lat,
                                   @JsonProperty("x_crs") Double xCrs, @JsonProperty("y_crs") Double yCrs,
                                   @JsonProperty("contour_wgs84") List<List<Double>> contourWgs84) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ResultatsDetection(String id, Map<String, Object> modele, @JsonProperty("seuil_score") double seuilScore,
                                     JsonNode image, @JsonProperty("statut_compatibilite") String statutCompatibilite,
                                     List<String> avertissements, JsonNode tuiles, @JsonProperty("nb_couronnes") int nbCouronnes,
                                     JsonNode confiance, JsonNode apercu, @JsonProperty("duree_s") Double dureeS, String message,
                                     String avertissement, List<CouronneResultat> couronnes) {}

    public JsonNode infoDetecteur() {
        return appel(() -> http.get().uri("/couronnes/modele").retrieve().body(JsonNode.class));
    }

    public StatutDetection soumettreDetection(DemandeDetection demande) {
        return appel(() -> http.post().uri("/couronnes/detections").contentType(MediaType.APPLICATION_JSON).body(demande)
                .retrieve().body(StatutDetection.class));
    }

    public StatutDetection statutDetection(String id) {
        return appel(() -> http.get().uri("/couronnes/detections/{id}", id).retrieve().body(StatutDetection.class));
    }

    public ResultatsDetection resultatsDetection(String id) {
        return appel(() -> http.get().uri("/couronnes/detections/{id}/resultats", id).retrieve().body(ResultatsDetection.class));
    }

    private final RestClient http;

    public InferenceClient(OliveSmartProperties props) {
        var inf = props.inference();
        HttpClient jdk = HttpClient.newBuilder().connectTimeout(Duration.ofMillis(inf.connectTimeoutMs())).build();
        var factory = new JdkClientHttpRequestFactory(jdk);
        factory.setReadTimeout(Duration.ofMillis(inf.readTimeoutMs()));
        this.http = RestClient.builder().baseUrl(inf.url()).requestFactory(factory).build();
    }

    public JsonNode sante() {
        return appel(() -> http.get().uri("/health").retrieve()
                .onStatus(s -> s.value() == 503, (req, res) -> {}).body(JsonNode.class));
    }

    public JsonNode infoModele() {
        return appel(() -> http.get().uri("/model/info").retrieve().body(JsonNode.class));
    }

    public StatutAnalyse soumettre(DemandeAnalyse demande) {
        return appel(() -> http.post().uri("/analyses").contentType(MediaType.APPLICATION_JSON).body(demande)
                .retrieve().body(StatutAnalyse.class));
    }

    /** Profil d'une image (bandes, résolution native, CRS, type…) et route indicative ; aucune inférence. */
    public JsonNode profiler(DemandeProfil demande) {
        return appel(() -> http.post().uri("/images/profil").contentType(MediaType.APPLICATION_JSON).body(demande)
                .retrieve().body(JsonNode.class));
    }

    /** Route qu'obtiendrait une paire d'images, sans créer d'analyse. */
    public JsonNode compatibilite(DemandeAnalyse demande) {
        return appel(() -> http.post().uri("/compatibilite").contentType(MediaType.APPLICATION_JSON).body(demande)
                .retrieve().body(JsonNode.class));
    }

    public StatutAnalyse statut(String id) {
        return appel(() -> http.get().uri("/analyses/{id}", id).retrieve().body(StatutAnalyse.class));
    }

    public Resultats resultats(String id) {
        return appel(() -> http.get().uri("/analyses/{id}/results", id).retrieve().body(Resultats.class));
    }

    private <T> T appel(java.util.function.Supplier<T> f) {
        try {
            T r = f.get();
            if (r == null) throw new InferenceException("REPONSE_INVALIDE", 0, "Réponse vide du service d'inférence.");
            return r;
        } catch (ResourceAccessException e) {
            throw new InferenceException("SERVICE_INFERENCE_INJOIGNABLE", 0, "Service d'inférence injoignable : " + e.getMessage());
        } catch (RestClientResponseException e) {
            HttpStatusCode s = e.getStatusCode();
            String type = s.value() == 404 ? "ANALYSE_INCONNUE" : s.is4xxClientError() ? "REQUETE_REJETEE" : "SERVICE_INFERENCE_EN_ERREUR";
            String route = null;
            if (s.value() == 422) {      // refus du contrôle d'entrée multi-source : code et route explicites
                try {
                    JsonNode d = e.getResponseBodyAs(JsonNode.class);
                    JsonNode detail = d == null ? null : d.get("detail");
                    if (detail != null && detail.isObject() && detail.hasNonNull("code")) {
                        type = detail.get("code").asText();
                        route = detail.hasNonNull("route") ? detail.get("route").asText() : null;
                    }
                } catch (RuntimeException ignored) { /* corps illisible : type générique conservé */ }
            }
            throw new InferenceException(type, s.value(), "Service d'inférence (" + s.value() + ") : " + e.getResponseBodyAsString(), route);
        }
    }
}
