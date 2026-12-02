package com.olivesmart.web;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.domain.Analyse;
import com.olivesmart.domain.ResultatArbre;
import com.olivesmart.repository.AnalyseRepository;
import com.olivesmart.repository.ParcelleRepository;
import com.olivesmart.repository.ResultatArbreRepository;
import com.olivesmart.service.AnalyseService;
import com.olivesmart.service.InferenceClient;
import com.olivesmart.web.Dtos.*;

import jakarta.validation.Valid;

@RestController
@RequestMapping("/api")
public class AnalyseController {
    private final AnalyseService service;
    private final AnalyseRepository analyses;
    private final ParcelleRepository parcelles;
    private final ResultatArbreRepository resultats;
    private final InferenceClient inference;
    private final ObjectMapper json;

    public AnalyseController(AnalyseService service, AnalyseRepository analyses, ParcelleRepository parcelles,
                             ResultatArbreRepository resultats, InferenceClient inference, ObjectMapper json) {
        this.service = service; this.analyses = analyses; this.parcelles = parcelles; this.resultats = resultats;
        this.inference = inference; this.json = json;
    }

    @PostMapping("/parcelles/{parcelleId}/analyses")
    public ResponseEntity<AnalyseDto> lancer(@PathVariable Long parcelleId, @Valid @RequestBody AnalyseForm f) {
        Analyse a = service.lancer(parcelleId, f.imageAvantId(), f.imageApresId(), f.corrigerRecalage());
        // 202 : traitement asynchrone ; l'analyse peut déjà être en ECHEC (service d'inférence injoignable)
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(AnalyseDto.of(a, json));
    }

    @GetMapping("/parcelles/{parcelleId}/analyses")
    public List<AnalyseDto> historiqueParcelle(@PathVariable Long parcelleId) {
        if (!parcelles.existsById(parcelleId)) throw ApiException.introuvable("Parcelle", parcelleId);
        return analyses.findByParcelleIdOrderByCreeLeDesc(parcelleId).stream().map(a -> AnalyseDto.of(a, json)).toList();
    }

    @GetMapping("/analyses")
    public List<AnalyseDto> historique() {
        return analyses.findAllByOrderByCreeLeDesc().stream().map(a -> AnalyseDto.of(a, json)).toList();
    }

    @GetMapping("/analyses/{id}")
    public AnalyseDto lire(@PathVariable Long id) {
        return AnalyseDto.of(analyse(id), json);
    }

    /** Force une synchronisation immédiate avec FastAPI (sinon faite automatiquement toutes les 3 s). */
    @PostMapping("/analyses/{id}/rafraichir")
    public AnalyseDto rafraichir(@PathVariable Long id) {
        analyse(id);
        return AnalyseDto.of(service.synchroniser(id), json);
    }

    @PostMapping("/analyses/{id}/relancer")
    public ResponseEntity<AnalyseDto> relancer(@PathVariable Long id) {
        return ResponseEntity.status(HttpStatus.ACCEPTED).body(AnalyseDto.of(service.relancer(id), json));
    }

    /**
     * Résultats par arbre. Pour un lot SUSPENDU, toutes les lignes sont en catégorie « suspendu » et
     * decisionsExploitables = false : decisionHorsG4 n'est qu'une indication non validée.
     */
    @GetMapping("/analyses/{id}/resultats")
    public ResultatsDto resultats(@PathVariable Long id, @RequestParam(value = "categorie", required = false) String categorie) {
        Analyse a = analyse(id);
        if (a.statut != Analyse.Statut.TERMINEE) {
            throw ApiException.conflit("RESULTATS_NON_DISPONIBLES", "L'analyse est " + a.statut + " : pas de résultats.");
        }
        List<ResultatArbre> lignes;
        if (categorie == null || categorie.isBlank()) {
            lignes = resultats.findByAnalyseIdOrderByScoreDesc(id);
        } else {
            ResultatArbre.Categorie c = Arrays.stream(ResultatArbre.Categorie.values()).filter(v -> v.name().equals(categorie)).findFirst()
                    .orElseThrow(() -> ApiException.invalide("CATEGORIE_INCONNUE", "Catégories : alerte, non_alerte, non_evaluable, suspendu."));
            lignes = resultats.findByAnalyseIdAndCategorieOrderByScoreDesc(id, c);
        }
        Map<String, Long> parCat = new LinkedHashMap<>();
        for (ResultatArbre.Categorie c : ResultatArbre.Categorie.values()) parCat.put(c.name(), 0L);
        resultats.findByAnalyseIdOrderByScoreDesc(id).stream()
                .collect(Collectors.groupingBy(r -> r.categorie.name(), Collectors.counting())).forEach(parCat::put);
        JsonNode bande = null;
        try {
            if (a.resumeJson != null) bande = json.readTree(a.resumeJson).path("bande_incertitude_G3");
        } catch (Exception ignored) { /* non bloquant */ }
        return new ResultatsDto(id, a.statutLot == null ? null : a.statutLot.name(), a.decisionsExploitables(), a.messageLot, a.seuil,
                bande == null || bande.isMissingNode() ? null : bande, parCat, lignes.stream().map(ResultatDto::of).toList(), Dtos.AVERTISSEMENT);
    }

    // ------------------------------------------------------------------ état du service d'inférence
    @GetMapping("/inference/etat")
    public Map<String, Object> etatInference() {
        Map<String, Object> m = new LinkedHashMap<>();
        try {
            m.put("sante", inference.sante());
            m.put("modele", inference.infoModele());
            m.put("joignable", true);
        } catch (InferenceClient.InferenceException e) {
            m.put("joignable", false);
            m.put("erreur", e.getMessage());
        }
        return m;
    }

    private Analyse analyse(Long id) {
        return analyses.findById(id).orElseThrow(() -> ApiException.introuvable("Analyse", id));
    }
}
