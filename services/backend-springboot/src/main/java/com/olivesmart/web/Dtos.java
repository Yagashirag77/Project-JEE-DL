package com.olivesmart.web;

import java.time.Instant;
import java.time.LocalDate;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.domain.Analyse;
import com.olivesmart.domain.Exploitation;
import com.olivesmart.domain.ImageParcelle;
import com.olivesmart.domain.Olivier;
import com.olivesmart.domain.Parcelle;
import com.olivesmart.domain.ResultatArbre;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.PositiveOrZero;
import jakarta.validation.constraints.Size;

/** Objets échangés avec l'interface (les entités JPA ne sont jamais sérialisées directement). */
public final class Dtos {
    private Dtos() {}

    public static final String AVERTISSEMENT = "Les résultats estiment la disparition apparente d'une couronne d'olivier entre deux dates. "
            + "Ce n'est pas un diagnostic phytosanitaire : toute alerte doit être vérifiée sur le terrain.";

    // ------------------------------------------------------------------ exploitations et parcelles
    public record ExploitationForm(@NotBlank @Size(max = 200) String nom, @Size(max = 200) String region,
                                   @Size(max = 200) String commune, @Size(max = 2000) String description) {}

    public record ExploitationDto(Long id, String nom, String region, String commune, String description, Instant creeLe,
                                  long nbParcelles) {
        public static ExploitationDto of(Exploitation e, long nbParcelles) {
            return new ExploitationDto(e.id, e.nom, e.region, e.commune, e.description, e.creeLe, nbParcelles);
        }
    }

    public record ParcelleForm(@NotBlank @Size(max = 200) String nom, @Size(max = 200) String variete,
                               @PositiveOrZero Double surfaceHa) {}

    public record ParcelleDto(Long id, Long exploitationId, String exploitationNom, String nom, String variete, Double surfaceHa,
                              Instant creeLe, long nbOliviers, long nbAnalyses) {
        public static ParcelleDto of(Parcelle p, long nbOliviers, long nbAnalyses) {
            return new ParcelleDto(p.id, p.exploitation.id, p.exploitation.nom, p.nom, p.variete, p.surfaceHa, p.creeLe, nbOliviers, nbAnalyses);
        }
    }

    // ------------------------------------------------------------------ oliviers et images
    public record OlivierDto(Long id, String identifiant, double longitude, double latitude) {
        public static OlivierDto of(Olivier o) {
            return new OlivierDto(o.id, o.identifiantExterne, o.longitude, o.latitude);
        }
    }

    public record ImageReferenceForm(@NotBlank String chemin, LocalDate dateAcquisition, @Size(max = 100) String capteur,
                                     @Size(max = 40) String typeDeclare) {}

    /** typeDeclare / typeRetenu / routeIndicative : contrôle d'entrée multi-source (null si le profil n'a pas pu être calculé). */
    public record ImageDto(Long id, Long parcelleId, LocalDate dateAcquisition, String capteur, String nomOriginal, Long tailleOctets,
                           String origine, String chemin, Instant creeLe, String typeDeclare, String typeRetenu,
                           String routeIndicative) {
        public static ImageDto of(ImageParcelle i) {
            return new ImageDto(i.id, i.parcelle.id, i.dateAcquisition, i.capteur, i.nomOriginal, i.tailleOctets, i.origine, i.chemin,
                    i.creeLe, i.typeDeclare, i.typeRetenu, i.routeIndicative);
        }
    }

    /** Types d'image reconnus par le contrôle d'entrée (miroir de scripts/olv6_multisource.py TYPES). */
    public static final java.util.Set<String> TYPES_IMAGE = java.util.Set.of(
            "satellite_rgb", "satellite_multispectrale", "aerien_ou_satellite_tres_fin", "drone_orthomosaique_rgb",
            "drone_orthomosaique_multispectrale", "drone_image_brute", "photo_sol_arbre", "photo_feuille_branche",
            "photo_non_georeferencee", "rendu_cartographique", "inconnu");

    // ------------------------------------------------------------------ analyses
    public record AnalyseForm(@NotNull Long imageAvantId, @NotNull Long imageApresId, boolean corrigerRecalage) {}

    public record AnalyseDto(Long id, Long parcelleId, String parcelleNom, String exploitationNom,
                             ImageDto imageAvant, ImageDto imageApres, boolean corrigerRecalage,
                             String statut, String etape, String statutLot, String messageLot,
                             /** vrai seulement si l'analyse est terminée et le lot accepté par les garde-fous */
                             boolean decisionsExploitables,
                             Integer nbArbresEnvoyes, Integer nbArbresAnalyses, Integer nbAlertes, Integer nbAlertesFortes,
                             Integer nbNonEvaluables, Double tauxAlerteLot, Double seuil, String modeleSha256,
                             JsonNode resume, String erreurType, String erreurMessage, Instant creeLe, Instant termineeLe,
                             String inferenceId, String avertissement, String route) {
        public static AnalyseDto of(Analyse a, ObjectMapper json) {
            JsonNode resume = null;
            try {
                if (a.resumeJson != null) resume = json.readTree(a.resumeJson);
            } catch (Exception ignored) { /* résumé illisible : non bloquant */ }
            return new AnalyseDto(a.id, a.parcelle.id, a.parcelle.nom, a.parcelle.exploitation.nom,
                    ImageDto.of(a.imageAvant), ImageDto.of(a.imageApres), a.corrigerRecalage,
                    a.statut.name(), a.etape, a.statutLot == null ? null : a.statutLot.name(), a.messageLot,
                    a.decisionsExploitables(), a.nbArbresEnvoyes, a.nbArbresAnalyses, a.nbAlertes, a.nbAlertesFortes,
                    a.nbNonEvaluables, a.tauxAlerteLot, a.seuil, a.modeleSha256, resume, a.erreurType, a.erreurMessage,
                    a.creeLe, a.termineeLe, a.inferenceId, AVERTISSEMENT, a.route);
        }
    }

    public record ResultatDto(Long id, Long olivierId, String identifiant, double longitude, double latitude, double score,
                              String decision, String decisionHorsG4, String categorie, boolean g1, boolean g2, boolean g5,
                              boolean recalageVerifiable, double decalagePx, double dlum, double noirMax, String bloc) {
        public static ResultatDto of(ResultatArbre r) {
            return new ResultatDto(r.id, r.olivierId, r.identifiantExterne, r.longitude, r.latitude, r.score, r.decision, r.decisionHorsG4,
                    r.categorie.name(), r.g1, r.g2, r.g5, r.recalageVerifiable, r.decalagePx, r.dlum, r.noirMax, r.bloc);
        }
    }

    public record ResultatsDto(Long analyseId, String statutLot, boolean decisionsExploitables, String messageLot, Double seuil,
                               JsonNode bandeIncertitudeG3, java.util.Map<String, Long> parCategorie, java.util.List<ResultatDto> arbres,
                               String avertissement) {}
}
