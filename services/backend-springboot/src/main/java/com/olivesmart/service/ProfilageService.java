package com.olivesmart.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.fasterxml.jackson.databind.JsonNode;
import com.olivesmart.domain.ImageParcelle;
import com.olivesmart.repository.ImageParcelleRepository;
import com.olivesmart.service.InferenceClient.InferenceException;

/**
 * Profil d'une image (contrôle d'entrée multi-source, phase 1) via POST /images/profil du service FastAPI.
 *
 * Appel « au mieux » : un import d'image ne doit jamais échouer parce que le service d'inférence est indisponible.
 * Dans ce cas le profil reste vide (null) et pourra être recalculé ; aucune valeur n'est inventée. Le contrôle qui fait foi
 * reste celui de POST /analyses, exécuté par FastAPI au moment de la soumission.
 */
@Service
public class ProfilageService {
    private static final Logger log = LoggerFactory.getLogger(ProfilageService.class);

    private final InferenceClient inference;
    private final ImageParcelleRepository images;

    public ProfilageService(InferenceClient inference, ImageParcelleRepository images) {
        this.inference = inference;
        this.images = images;
    }

    /** Calcule et enregistre le profil ; renvoie l'image (profil null si le service n'a pas répondu). */
    public ImageParcelle profiler(ImageParcelle i) {
        try {
            JsonNode r = inference.profiler(new InferenceClient.DemandeProfil(i.chemin, i.typeDeclare, i.capteur,
                    i.dateAcquisition == null ? null : i.dateAcquisition.toString()));
            JsonNode p = r.path("profil");
            i.typeRetenu = p.hasNonNull("type_retenu") ? p.get("type_retenu").asText() : null;
            JsonNode route = r.path("route_si_paire_homogene").path("route");
            i.routeIndicative = route.isTextual() ? route.asText() : null;
            i.profilJson = r.toString();
            return images.save(i);
        } catch (InferenceException e) {
            log.info("Profil de l'image {} non calculé ({}) : {}", i.id, e.type, e.getMessage());
            return i;
        }
    }
}
