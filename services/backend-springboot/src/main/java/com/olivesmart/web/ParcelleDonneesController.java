package com.olivesmart.web;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.List;
import java.util.Map;

import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.http.HttpStatus;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import com.olivesmart.domain.ImageParcelle;
import com.olivesmart.domain.Parcelle;
import com.olivesmart.repository.AnalyseRepository;
import com.olivesmart.repository.ImageParcelleRepository;
import com.olivesmart.repository.OlivierRepository;
import com.olivesmart.repository.ParcelleRepository;
import com.olivesmart.repository.ResultatArbreRepository;
import com.olivesmart.service.ImportOliviersService;
import com.olivesmart.service.ProfilageService;
import com.olivesmart.service.StockageService;
import com.olivesmart.web.Dtos.*;

import jakarta.validation.Valid;

/** Oliviers et images d'une parcelle. */
@RestController
@RequestMapping("/api/parcelles/{parcelleId}")
public class ParcelleDonneesController {
    private static final List<String> EXT_IMAGES = List.of("tif", "tiff");

    private final ParcelleRepository parcelles;
    private final OlivierRepository oliviers;
    private final ImageParcelleRepository images;
    private final AnalyseRepository analyses;
    private final ResultatArbreRepository resultats;
    private final ImportOliviersService importOliviers;
    private final StockageService stockage;
    private final ProfilageService profilage;

    public ParcelleDonneesController(ParcelleRepository parcelles, OlivierRepository oliviers, ImageParcelleRepository images,
                                     AnalyseRepository analyses, ResultatArbreRepository resultats,
                                     ImportOliviersService importOliviers, StockageService stockage, ProfilageService profilage) {
        this.parcelles = parcelles; this.oliviers = oliviers; this.images = images; this.analyses = analyses;
        this.resultats = resultats; this.importOliviers = importOliviers; this.stockage = stockage; this.profilage = profilage;
    }

    private static String typeValide(String t) {
        if (t == null || t.isBlank()) return null;
        if (!Dtos.TYPES_IMAGE.contains(t)) {
            throw ApiException.invalide("TYPE_IMAGE_INCONNU", "Type d'image inconnu : " + t + ". Types admis : " + Dtos.TYPES_IMAGE);
        }
        return t;
    }

    // ------------------------------------------------------------------ oliviers
    @GetMapping("/oliviers")
    public List<OlivierDto> oliviers(@PathVariable Long parcelleId) {
        parcelle(parcelleId);
        return oliviers.findByParcelleIdOrderById(parcelleId).stream().map(OlivierDto::of).toList();
    }

    @PostMapping(value = "/oliviers/import", consumes = "multipart/form-data")
    public ImportOliviersService.Bilan importer(@PathVariable Long parcelleId, @RequestParam("fichier") MultipartFile fichier) throws IOException {
        return importOliviers.importer(parcelle(parcelleId), fichier.getOriginalFilename(), fichier.getInputStream());
    }

    @DeleteMapping("/oliviers")
    @Transactional
    public Map<String, Integer> supprimerOliviers(@PathVariable Long parcelleId) {
        parcelle(parcelleId);
        resultats.detacherOliviersDeParcelle(parcelleId);     // l'historique des résultats est conservé
        return Map.of("supprimes", oliviers.supprimerDeParcelle(parcelleId));
    }

    // ------------------------------------------------------------------ images
    @GetMapping("/images")
    public List<ImageDto> images(@PathVariable Long parcelleId) {
        parcelle(parcelleId);
        return images.findByParcelleIdOrderByDateAcquisition(parcelleId).stream().map(ImageDto::of).toList();
    }

    /** Import d'un GeoTIFF (copié dans le stockage partagé). */
    @PostMapping(value = "/images", consumes = "multipart/form-data")
    @ResponseStatus(HttpStatus.CREATED)
    public ImageDto importerImage(@PathVariable Long parcelleId, @RequestParam("fichier") MultipartFile fichier,
                                  @RequestParam(value = "dateAcquisition", required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate date,
                                  @RequestParam(value = "capteur", required = false) String capteur,
                                  @RequestParam(value = "typeDeclare", required = false) String typeDeclare) {
        Parcelle p = parcelle(parcelleId);
        ImageParcelle i = new ImageParcelle();
        i.parcelle = p; i.dateAcquisition = date; i.capteur = capteur; i.origine = "IMPORTE"; i.typeDeclare = typeValide(typeDeclare);
        i.nomOriginal = fichier.getOriginalFilename(); i.tailleOctets = fichier.getSize();
        i.chemin = stockage.enregistrer(fichier, "parcelle-" + parcelleId, EXT_IMAGES);
        return ImageDto.of(profilage.profiler(images.save(i)));     // profil au mieux : jamais bloquant
    }

    /** Référence d'un GeoTIFF déjà présent sur le serveur (fichiers volumineux) : aucune copie, aucune modification. */
    @PostMapping("/images/reference")
    @ResponseStatus(HttpStatus.CREATED)
    public ImageDto referencerImage(@PathVariable Long parcelleId, @Valid @RequestBody ImageReferenceForm f) throws IOException {
        Parcelle p = parcelle(parcelleId);
        Path chemin = stockage.verifierReference(f.chemin());
        String nom = chemin.getFileName().toString().toLowerCase();
        if (!(nom.endsWith(".tif") || nom.endsWith(".tiff"))) {
            throw ApiException.invalide("FORMAT_NON_SUPPORTE", "Une image GeoTIFF (.tif) est attendue.");
        }
        ImageParcelle i = new ImageParcelle();
        i.parcelle = p; i.dateAcquisition = f.dateAcquisition(); i.capteur = f.capteur(); i.origine = "REFERENCE";
        i.typeDeclare = typeValide(f.typeDeclare());
        i.nomOriginal = chemin.getFileName().toString(); i.tailleOctets = Files.size(chemin);
        i.chemin = chemin.toString();
        return ImageDto.of(profilage.profiler(images.save(i)));     // profil au mieux : jamais bloquant
    }

    /** Profil complet de l'image (contrôle d'entrée multi-source). Recalculé s'il manque (service indisponible à l'import). */
    @GetMapping("/images/{imageId}/profil")
    public Map<String, Object> profilImage(@PathVariable Long parcelleId, @PathVariable Long imageId) {
        ImageParcelle i = images.findById(imageId).orElseThrow(() -> ApiException.introuvable("Image", imageId));
        if (!i.parcelle.id.equals(parcelleId)) throw ApiException.introuvable("Image", imageId);
        if (i.profilJson == null) i = profilage.profiler(i);
        if (i.profilJson == null) {
            throw new ApiException(org.springframework.http.HttpStatus.SERVICE_UNAVAILABLE, "PROFIL_INDISPONIBLE",
                    "Profil non calculé : service d'inférence indisponible.");
        }
        try {
            return Map.of("imageId", i.id, "typeDeclare", String.valueOf(i.typeDeclare), "typeRetenu", String.valueOf(i.typeRetenu),
                    "routeIndicative", String.valueOf(i.routeIndicative),
                    "profil", new com.fasterxml.jackson.databind.ObjectMapper().readTree(i.profilJson));
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }

    @DeleteMapping("/images/{imageId}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    public void supprimerImage(@PathVariable Long parcelleId, @PathVariable Long imageId) {
        ImageParcelle i = images.findById(imageId).orElseThrow(() -> ApiException.introuvable("Image", imageId));
        if (!i.parcelle.id.equals(parcelleId)) throw ApiException.introuvable("Image", imageId);
        if (analyses.existsByImageAvantIdOrImageApresId(imageId, imageId)) {
            throw ApiException.conflit("IMAGE_UTILISEE", "Cette image est utilisée par une analyse : elle est conservée.");
        }
        images.delete(i);     // le fichier n'est pas effacé du disque (traçabilité)
    }

    private Parcelle parcelle(Long id) {
        return parcelles.findById(id).orElseThrow(() -> ApiException.introuvable("Parcelle", id));
    }
}
