package com.olivesmart.web;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import org.springframework.core.io.FileSystemResource;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.olivesmart.domain.CouronneDetectee;
import com.olivesmart.domain.DetectionCouronnes;
import com.olivesmart.repository.CouronneDetecteeRepository;
import com.olivesmart.repository.DetectionCouronnesRepository;
import com.olivesmart.service.DetectionCouronnesService;
import com.olivesmart.service.InferenceClient;
import com.olivesmart.service.StockageService;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

/** Parcours « Détection des oliviers » (couronnes sur images drone, YOLO11n). Distinct de l'« Analyse temporelle ». */
@RestController
@RequestMapping("/api/detections-couronnes")
public class DetectionCouronnesController {

    public static final String AVERTISSEMENT = "Détection de couronnes d'olivier (localisation uniquement) : ce n'est pas un diagnostic "
            + "de santé ni de maladie. Performances mesurées sur un seul vol drone marocain (OliveTreeCrownsDb, ≈ 1,7 cm/px) : "
            + "non validées sur d'autres vergers, capteurs ou orthomosaïques. Les détections restent à vérifier visuellement.";

    public record ReferenceForm(@NotBlank String chemin, Long parcelleId, @Size(max = 200) String libelle, Double gsdCm,
                                Integer chevauchementPx) {}

    public record DetectionDto(Long id, Long parcelleId, String parcelleNom, String libelle, String nomOriginal, Long tailleOctets,
                               String origine, String statut, String etape, String statutCompatibilite, List<String> avertissements,
                               String message, Integer nbCouronnes, Double seuil, Double confianceMoyenne, Double confianceMin,
                               Double confianceMax, Integer largeurPx, Integer hauteurPx, Double gsdCm, Double gsdCmDeclaree,
                               Boolean georeference, String crs, Integer nbTuiles, Integer chevauchementPx, Double apercuFacteur,
                               Double dureeS, String modeleSha256, String erreurType, String erreurMessage, Instant creeLe,
                               Instant termineeLe, String inferenceId, String avertissement) {
        static DetectionDto of(DetectionCouronnes d) {
            return new DetectionDto(d.id, d.parcelle == null ? null : d.parcelle.id, d.parcelle == null ? null : d.parcelle.nom, d.libelle,
                    d.nomOriginal, d.tailleOctets, d.origine, d.statut.name(), d.etape, d.statutCompatibilite,
                    d.avertissements == null ? List.of() : List.of(d.avertissements.split(" \\| ")), d.message, d.nbCouronnes, d.seuil,
                    d.confianceMoyenne, d.confianceMin, d.confianceMax, d.largeurPx, d.hauteurPx, d.gsdCm, d.gsdCmDeclaree, d.georeference,
                    d.crs, d.nbTuiles, d.chevauchementPx, d.apercuFacteur, d.dureeS, d.modeleSha256, d.erreurType, d.erreurMessage,
                    d.creeLe, d.termineeLe, d.inferenceId, AVERTISSEMENT);
        }
    }

    public record CouronneDto(int numero, double x1, double y1, double x2, double y2, double score, boolean coupeeBordTuile,
                              Double diametreM, Double longitude, Double latitude) {
        static CouronneDto of(CouronneDetectee c) {
            return new CouronneDto(c.numero, c.x1, c.y1, c.x2, c.y2, c.score, c.coupeeBordTuile, c.diametreM, c.longitude, c.latitude);
        }
    }

    public record CouronnesDto(Long detectionId, int nbCouronnes, Double seuil, String statutCompatibilite, Integer largeurPx,
                               Integer hauteurPx, Double apercuFacteur, List<CouronneDto> couronnes, String avertissement) {}

    private final DetectionCouronnesService service;
    private final DetectionCouronnesRepository detections;
    private final CouronneDetecteeRepository couronnes;
    private final StockageService stockage;
    private final InferenceClient inference;
    private final ObjectMapper json;

    public DetectionCouronnesController(DetectionCouronnesService service, DetectionCouronnesRepository detections,
                                        CouronneDetecteeRepository couronnes, StockageService stockage, InferenceClient inference,
                                        ObjectMapper json) {
        this.service = service; this.detections = detections; this.couronnes = couronnes; this.stockage = stockage;
        this.inference = inference; this.json = json;
    }

    /** Import d'une image drone (JPEG, PNG, GeoTIFF) puis lancement de la détection → 202. */
    @PostMapping(consumes = "multipart/form-data")
    public ResponseEntity<DetectionDto> importerEtDetecter(@RequestParam("fichier") MultipartFile fichier,
                                                           @RequestParam(value = "parcelleId", required = false) Long parcelleId,
                                                           @RequestParam(value = "libelle", required = false) String libelle,
                                                           @RequestParam(value = "gsdCm", required = false) Double gsdCm,
                                                           @RequestParam(value = "chevauchementPx", required = false) Integer chevauchementPx) {
        service.parcelleOuNull(parcelleId);
        String chemin = stockage.enregistrer(fichier, "couronnes", DetectionCouronnesService.EXTENSIONS);
        DetectionCouronnes d = service.lancer(chemin, fichier.getOriginalFilename(), fichier.getSize(), "IMPORTE", parcelleId,
                libelle, gsdCm, chevauchementPx);
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(DetectionDto.of(d));
    }

    /** Référence d'une grande image déjà présente sur le serveur (orthomosaïque) : aucune copie. */
    @PostMapping("/reference")
    public ResponseEntity<DetectionDto> referencerEtDetecter(@Valid @RequestBody ReferenceForm f) throws IOException {
        Path p = stockage.verifierReference(f.chemin());
        String nom = p.getFileName().toString();
        String ext = nom.contains(".") ? nom.substring(nom.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT) : "";
        if (!DetectionCouronnesService.EXTENSIONS.contains(ext)) {
            throw ApiException.invalide("FORMAT_NON_SUPPORTE", "Extension ." + ext + " non acceptée (attendu : JPEG, PNG, GeoTIFF).");
        }
        service.parcelleOuNull(f.parcelleId());
        DetectionCouronnes d = service.lancer(p.toString(), nom, Files.size(p), "REFERENCE", f.parcelleId(), f.libelle(), f.gsdCm(),
                f.chevauchementPx());
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(DetectionDto.of(d));
    }

    @GetMapping
    public List<DetectionDto> historique(@RequestParam(value = "parcelleId", required = false) Long parcelleId) {
        var liste = parcelleId == null ? detections.findAllByOrderByCreeLeDesc() : detections.findByParcelleIdOrderByCreeLeDesc(parcelleId);
        return liste.stream().map(DetectionDto::of).toList();
    }

    @GetMapping("/{id}")
    public DetectionDto lire(@PathVariable Long id) {
        return DetectionDto.of(service.charger(id));
    }

    @PostMapping("/{id}/rafraichir")
    public DetectionDto rafraichir(@PathVariable Long id) {
        service.charger(id);
        return DetectionDto.of(service.synchroniser(id));
    }

    @PostMapping("/{id}/relancer")
    public ResponseEntity<DetectionDto> relancer(@PathVariable Long id) {
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(DetectionDto.of(service.relancer(id)));
    }

    @GetMapping("/{id}/couronnes")
    public CouronnesDto couronnes(@PathVariable Long id) {
        DetectionCouronnes d = terminee(id);
        List<CouronneDto> l = couronnes.findByDetectionIdOrderByNumero(id).stream().map(CouronneDto::of).toList();
        return new CouronnesDto(id, l.size(), d.seuil, d.statutCompatibilite, d.largeurPx, d.hauteurPx, d.apercuFacteur, l, AVERTISSEMENT);
    }

    @GetMapping("/{id}/apercu")
    public ResponseEntity<FileSystemResource> apercu(@PathVariable Long id) {
        Path p = service.apercu(service.charger(id));
        return ResponseEntity.ok().contentType(MediaType.IMAGE_JPEG).body(new FileSystemResource(p));
    }

    @GetMapping(value = "/{id}/export.csv", produces = "text/csv")
    public ResponseEntity<byte[]> exportCsv(@PathVariable Long id) {
        DetectionCouronnes d = terminee(id);
        StringBuilder sb = new StringBuilder("# ").append(AVERTISSEMENT).append('\n')
                .append("# image=").append(d.nomOriginal).append(" ; seuil=").append(d.seuil).append(" ; compatibilite=")
                .append(d.statutCompatibilite).append(" ; modele_sha256=").append(d.modeleSha256).append('\n')
                .append("numero;x1;y1;x2;y2;score;coupee_bord_tuile;diametre_m;longitude;latitude\n");
        for (CouronneDetectee c : couronnes.findByDetectionIdOrderByNumero(id)) {
            sb.append(String.format(Locale.ROOT, "%d;%.1f;%.1f;%.1f;%.1f;%.4f;%s;%s;%s;%s%n", c.numero, c.x1, c.y1, c.x2, c.y2, c.score,
                    c.coupeeBordTuile, val(c.diametreM), val(c.longitude), val(c.latitude)));
        }
        return fichier(sb.toString().getBytes(StandardCharsets.UTF_8), "couronnes_" + id + ".csv", "text/csv; charset=utf-8");
    }

    @GetMapping(value = "/{id}/export.geojson")
    public ResponseEntity<byte[]> exportGeojson(@PathVariable Long id) throws IOException {
        DetectionCouronnes d = terminee(id);
        if (!Boolean.TRUE.equals(d.georeference)) {
            throw ApiException.conflit("IMAGE_NON_GEOREFERENCEE", "Image sans géoréférencement : export CSV en pixels seulement.");
        }
        ObjectNode fc = json.createObjectNode().put("type", "FeatureCollection");
        fc.putObject("properties").put("avertissement", AVERTISSEMENT).put("image", d.nomOriginal).put("seuil", d.seuil)
                .put("statut_compatibilite", d.statutCompatibilite).put("modele_sha256", d.modeleSha256);
        ArrayNode feats = fc.putArray("features");
        for (CouronneDetectee c : couronnes.findByDetectionIdOrderByNumero(id)) {
            ObjectNode f = feats.addObject().put("type", "Feature");
            f.putObject("properties").put("numero", c.numero).put("score", c.score).put("coupee_bord_tuile", c.coupeeBordTuile)
                    .put("diametre_m", c.diametreM);
            ObjectNode g = f.putObject("geometry");
            if (c.contourWgs84 != null) {
                g.put("type", "Polygon").putArray("coordinates").add(json.readTree(c.contourWgs84));
            } else {
                g.put("type", "Point").putArray("coordinates").add(c.longitude).add(c.latitude);
            }
        }
        return fichier(json.writeValueAsBytes(fc), "couronnes_" + id + ".geojson", "application/geo+json");
    }

    /** Modèle de détection vu depuis Spring (empreinte, seuil, domaine, licence). */
    @GetMapping("/modele")
    public Map<String, Object> modele() {
        Map<String, Object> m = new LinkedHashMap<>();
        try {
            JsonNode info = inference.infoDetecteur();
            m.put("joignable", true);
            m.put("modele", info);
        } catch (InferenceClient.InferenceException e) {
            m.put("joignable", false);
            m.put("erreur", e.getMessage());
        }
        return m;
    }

    private DetectionCouronnes terminee(Long id) {
        DetectionCouronnes d = service.charger(id);
        if (d.statut != DetectionCouronnes.Statut.TERMINEE) {
            throw ApiException.conflit("RESULTATS_NON_DISPONIBLES", "La détection est " + d.statut + " : pas de résultats.");
        }
        return d;
    }

    private static String val(Double v) {
        return v == null ? "" : String.format(Locale.ROOT, "%.8f", v).replaceAll("0+$", "").replaceAll("\\.$", "");
    }

    private static ResponseEntity<byte[]> fichier(byte[] b, String nom, String type) {
        return ResponseEntity.ok().header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=\"" + nom + "\"")
                .contentType(MediaType.parseMediaType(type)).body(b);
    }
}
