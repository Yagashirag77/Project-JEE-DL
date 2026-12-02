package com.olivesmart;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.repository.AnalyseRepository;
import com.olivesmart.repository.CouronneDetecteeRepository;

/** Parcours « Détection des oliviers » : communication avec FastAPI (faux service HTTP réel), persistance, historique, exports. */
@SpringBootTest
@AutoConfigureMockMvc
class DetectionCouronnesApiTest {

    static FauxServiceInference faux;
    static Path stockage, racineRef;

    @DynamicPropertySource
    static void proprietes(DynamicPropertyRegistry r) throws Exception {
        faux = new FauxServiceInference();
        stockage = Files.createTempDirectory("olivesmart-couronnes-stockage");
        racineRef = Files.createTempDirectory("olivesmart-couronnes-ref");
        r.add("olivesmart.inference.url", faux::url);
        r.add("olivesmart.storage-dir", stockage::toString);
        r.add("olivesmart.reference-roots", racineRef::toString);
        r.add("olivesmart.inference.poll-interval-ms", () -> "3600000");
        r.add("spring.datasource.url", () -> "jdbc:h2:mem:olivesmart-couronnes;DB_CLOSE_DELAY=-1");
    }

    @AfterAll
    static void fin() {
        faux.arreter();
    }

    @Autowired MockMvc mvc;
    @Autowired ObjectMapper json;
    @Autowired CouronneDetecteeRepository couronnes;
    @Autowired AnalyseRepository analyses;

    @BeforeEach
    void reinit() {
        faux.modeCouronnes = FauxServiceInference.ModeCouronnes.TERMINEE;
        faux.requetesCouronnes.clear();
        faux.requetesPost.clear();
    }

    JsonNode appel(org.springframework.test.web.servlet.RequestBuilder rb, int statut) throws Exception {
        MvcResult r = mvc.perform(rb).andExpect(status().is(statut)).andReturn();
        String s = r.getResponse().getContentAsString(StandardCharsets.UTF_8);
        return s.isEmpty() || !r.getResponse().getContentType().contains("json") ? null : json.readTree(s);
    }

    MockMultipartFile image(String nom) {
        return new MockMultipartFile("fichier", nom, "image/jpeg", new byte[]{(byte) 0xFF, (byte) 0xD8, 1, 2});
    }

    @Test
    void importDetectionPersistanceHistoriqueEtExports() throws Exception {
        JsonNode d = appel(multipart("/api/detections-couronnes").file(image("vol 1.jpg")).param("libelle", "Vol test")
                .param("gsdCm", "1.7"), 202);
        long id = d.get("id").asLong();
        assertThat(d.get("statut").asText()).isEqualTo("SOUMISE");
        assertThat(d.get("inferenceId").asText()).isEqualTo("det123");
        assertThat(d.get("avertissement").asText()).contains("pas un diagnostic");
        // requête transmise à FastAPI : chemin du fichier (jamais son contenu), échelle déclarée, traçabilité
        JsonNode req = json.readTree(faux.requetesCouronnes.get(0));
        assertThat(req.get("image").asText()).startsWith("uploads/couronnes/").endsWith("vol_1.jpg");
        assertThat(req.get("gsd_cm").asDouble()).isEqualTo(1.7);
        assertThat(req.get("reference_externe").asText()).isEqualTo("spring-couronnes-" + id);
        assertThat(Files.exists(stockage.resolve(req.get("image").asText()))).isTrue();
        // résultats indisponibles avant la fin
        assertThat(appel(get("/api/detections-couronnes/" + id + "/couronnes"), 409).get("code").asText()).isEqualTo("RESULTATS_NON_DISPONIBLES");
        // synchronisation : enregistrement des couronnes (la boîte sous le seuil est écartée)
        JsonNode s = appel(post("/api/detections-couronnes/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("TERMINEE");
        assertThat(s.get("nbCouronnes").asInt()).isEqualTo(3);
        assertThat(s.get("seuil").asDouble()).isEqualTo(0.39451);
        assertThat(s.get("statutCompatibilite").asText()).isEqualTo("DOMAINE_VALIDE");
        assertThat(s.get("confianceMoyenne").asDouble()).isEqualTo(0.7);
        assertThat(s.get("largeurPx").asInt()).isEqualTo(5472);
        assertThat(s.get("georeference").asBoolean()).isTrue();
        assertThat(couronnes.countByDetectionId(id)).isEqualTo(3);
        JsonNode c = appel(get("/api/detections-couronnes/" + id + "/couronnes"), 200);
        assertThat(c.get("couronnes").size()).isEqualTo(3);
        assertThat(c.get("couronnes").get(0).get("x2").asDouble()).isEqualTo(160.0);
        assertThat(c.get("apercuFacteur").asDouble()).isEqualTo(0.2924);
        // historique (relu depuis la base)
        assertThat(appel(get("/api/detections-couronnes"), 200).size()).isGreaterThanOrEqualTo(1);
        assertThat(appel(get("/api/detections-couronnes/" + id), 200).get("libelle").asText()).isEqualTo("Vol test");
        // exports
        MvcResult csv = mvc.perform(get("/api/detections-couronnes/" + id + "/export.csv")).andExpect(status().isOk()).andReturn();
        String t = csv.getResponse().getContentAsString(StandardCharsets.UTF_8);
        assertThat(t).contains("pas un diagnostic").contains("numero;x1;y1;x2;y2;score");
        assertThat(t.lines().filter(l -> !l.startsWith("#")).count()).isEqualTo(4);
        assertThat(csv.getResponse().getHeader("Content-Disposition")).contains("couronnes_" + id + ".csv");
        MvcResult gj = mvc.perform(get("/api/detections-couronnes/" + id + "/export.geojson")).andExpect(status().isOk()).andReturn();
        JsonNode fc = json.readTree(gj.getResponse().getContentAsString(StandardCharsets.UTF_8));
        assertThat(fc.get("features").size()).isEqualTo(3);
        assertThat(fc.get("features").get(0).get("geometry").get("type").asText()).isEqualTo("Polygon");
        assertThat(fc.get("features").get(1).get("geometry").get("type").asText()).isEqualTo("Point");
        // aperçu écrit par FastAPI dans le stockage partagé
        assertThat(appel(get("/api/detections-couronnes/" + id + "/apercu"), 404).get("code").asText()).isEqualTo("INTROUVABLE");
        Path ap = stockage.resolve("couronnes/det123/apercu.jpg");
        Files.createDirectories(ap.getParent());
        Files.write(ap, new byte[]{(byte) 0xFF, (byte) 0xD8, (byte) 0xFF});
        MvcResult img = mvc.perform(get("/api/detections-couronnes/" + id + "/apercu")).andExpect(status().isOk()).andReturn();
        assertThat(img.getResponse().getContentType()).isEqualTo("image/jpeg");
        // le parcours n'a créé aucune analyse temporelle
        assertThat(analyses.count()).isZero();
        assertThat(faux.requetesPost).isEmpty();
    }

    @Test
    void imageRefuseeParLeControleDEntreeSansCouronne() throws Exception {
        faux.modeCouronnes = FauxServiceInference.ModeCouronnes.REFUS_ECHELLE;
        JsonNode d = appel(multipart("/api/detections-couronnes").file(image("satellite.jpg")), 202);
        assertThat(d.get("statut").asText()).isEqualTo("ECHEC");
        assertThat(d.get("erreurType").asText()).isEqualTo("ECHELLE_INCOMPATIBLE");
        assertThat(d.get("inferenceId").isNull()).isTrue();
        assertThat(couronnes.countByDetectionId(d.get("id").asLong())).isZero();
        assertThat(appel(get("/api/detections-couronnes/" + d.get("id").asLong() + "/export.csv"), 409).get("code").asText())
                .isEqualTo("RESULTATS_NON_DISPONIBLES");
    }

    @Test
    void echecEnCoursEtRelance() throws Exception {
        long id = appel(multipart("/api/detections-couronnes").file(image("a.png")), 202).get("id").asLong();
        faux.modeCouronnes = FauxServiceInference.ModeCouronnes.EN_COURS;
        JsonNode s = appel(post("/api/detections-couronnes/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("EN_COURS");
        assertThat(s.get("etape").asText()).isEqualTo("tuile 26/108");
        faux.modeCouronnes = FauxServiceInference.ModeCouronnes.ECHEC;
        s = appel(post("/api/detections-couronnes/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("ECHEC");
        assertThat(s.get("erreurType").asText()).isEqualTo("FICHIER_ILLISIBLE");
        faux.modeCouronnes = FauxServiceInference.ModeCouronnes.TERMINEE;
        assertThat(appel(post("/api/detections-couronnes/" + id + "/relancer"), 202).get("statut").asText()).isEqualTo("SOUMISE");
        assertThat(appel(post("/api/detections-couronnes/" + id + "/rafraichir"), 200).get("nbCouronnes").asInt()).isEqualTo(3);
        assertThat(appel(post("/api/detections-couronnes/" + id + "/relancer"), 409).get("code").asText()).isEqualTo("NON_RELANCABLE");
    }

    @Test
    void validationsEtReference() throws Exception {
        assertThat(appel(multipart("/api/detections-couronnes").file(new MockMultipartFile("fichier", "x.bmp", "image/bmp", new byte[]{1})), 400)
                .get("code").asText()).isEqualTo("FORMAT_NON_SUPPORTE");
        assertThat(appel(multipart("/api/detections-couronnes").file(image("a.jpg")).param("gsdCm", "-1"), 400).get("code").asText())
                .isEqualTo("REQUETE_INVALIDE");
        assertThat(appel(multipart("/api/detections-couronnes").file(image("a.jpg")).param("parcelleId", "999999"), 404).get("code").asText())
                .isEqualTo("INTROUVABLE");
        assertThat(appel(get("/api/detections-couronnes/999999"), 404).get("code").asText()).isEqualTo("INTROUVABLE");
        Path hors = Files.createTempFile("hors", ".tif");
        assertThat(appel(post("/api/detections-couronnes/reference").contentType(MediaType.APPLICATION_JSON)
                .content("{\"chemin\":\"" + hors.toString().replace("\\", "\\\\") + "\"}"), 400).get("code").asText()).isEqualTo("CHEMIN_NON_AUTORISE");
        Path ortho = racineRef.resolve("ortho.tif");
        Files.write(ortho, new byte[]{1, 2, 3});
        JsonNode d = appel(post("/api/detections-couronnes/reference").contentType(MediaType.APPLICATION_JSON)
                .content("{\"chemin\":\"" + ortho.toString().replace("\\", "\\\\") + "\",\"chevauchementPx\":256}"), 202);
        assertThat(d.get("origine").asText()).isEqualTo("REFERENCE");
        JsonNode req = json.readTree(faux.requetesCouronnes.get(faux.requetesCouronnes.size() - 1));
        assertThat(req.get("image").asText()).isEqualTo(ortho.toAbsolutePath().normalize().toString());
        assertThat(req.get("chevauchement_px").asInt()).isEqualTo(256);
        assertThat(appel(get("/api/detections-couronnes/modele"), 200).get("modele").get("seuil_score").asDouble()).isEqualTo(0.39451);
    }

    @Test
    void serviceInjoignable() throws Exception {
        faux.arreter();
        try {
            JsonNode d = appel(multipart("/api/detections-couronnes").file(image("b.jpg")), 202);
            assertThat(d.get("statut").asText()).isEqualTo("ECHEC");
            assertThat(d.get("erreurType").asText()).isEqualTo("SERVICE_INFERENCE_INJOIGNABLE");
            assertThat(appel(get("/api/detections-couronnes/modele"), 200).get("joignable").asBoolean()).isFalse();
        } finally {
            faux = new FauxServiceInference();
        }
    }
}
