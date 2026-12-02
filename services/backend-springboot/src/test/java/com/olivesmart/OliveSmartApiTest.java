package com.olivesmart;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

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
import com.olivesmart.repository.OlivierRepository;
import com.olivesmart.service.AnalyseService;

@SpringBootTest
@AutoConfigureMockMvc
class OliveSmartApiTest {

    static FauxServiceInference faux;
    static Path stockage, racineRef;

    @DynamicPropertySource
    static void proprietes(DynamicPropertyRegistry r) throws Exception {
        faux = new FauxServiceInference();
        stockage = Files.createTempDirectory("olivesmart-stockage");
        racineRef = Files.createTempDirectory("olivesmart-ref");
        r.add("olivesmart.inference.url", faux::url);
        r.add("olivesmart.storage-dir", stockage::toString);
        r.add("olivesmart.reference-roots", racineRef::toString);
        r.add("olivesmart.inference.poll-interval-ms", () -> "3600000");   // sondage manuel dans les tests
        r.add("spring.datasource.url", () -> "jdbc:h2:mem:olivesmart-test;DB_CLOSE_DELAY=-1");
    }

    @AfterAll
    static void fin() {
        faux.arreter();
    }

    @Autowired MockMvc mvc;
    @Autowired ObjectMapper json;
    @Autowired AnalyseService service;
    @Autowired OlivierRepository oliviers;

    @BeforeEach
    void reinit() {
        faux.mode = FauxServiceInference.Mode.ACCEPTE;
        faux.requetesPost.clear();
        faux.requetesProfil.clear();
        faux.profilIndisponible = false;
    }

    // ------------------------------------------------------------------ outils
    JsonNode appel(org.springframework.test.web.servlet.RequestBuilder rb, int statut) throws Exception {
        MvcResult r = mvc.perform(rb).andExpect(status().is(statut)).andReturn();
        String s = r.getResponse().getContentAsString(StandardCharsets.UTF_8);
        return s.isEmpty() ? null : json.readTree(s);
    }

    JsonNode envoyer(String url, String corps, int statut) throws Exception {
        return appel(post(url).contentType(MediaType.APPLICATION_JSON).content(corps), statut);
    }

    long parcelleAvecDonnees(int nbArbres) throws Exception {
        long e = envoyer("/api/exploitations", "{\"nom\":\"Exploitation test\",\"region\":\"Fès-Meknès\"}", 201).get("id").asLong();
        long p = envoyer("/api/exploitations/" + e + "/parcelles", "{\"nom\":\"P1\",\"surfaceHa\":12.5}", 201).get("id").asLong();
        StringBuilder csv = new StringBuilder("id,lon,lat\n");
        for (int i = 0; i < nbArbres; i++) csv.append("A").append(i).append(',').append(17.5 + i * 1e-4).append(",40.72\n");
        appel(multipart("/api/parcelles/" + p + "/oliviers/import")
                .file(new MockMultipartFile("fichier", "arbres.csv", "text/csv", csv.toString().getBytes())), 200);
        return p;
    }

    long image(long p, String nom, String date) throws Exception {
        Path f = racineRef.resolve(nom);
        Files.write(f, new byte[]{1, 2, 3});
        return envoyer("/api/parcelles/" + p + "/images/reference",
                "{\"chemin\":\"" + f.toString().replace("\\", "\\\\") + "\",\"dateAcquisition\":\"" + date + "\",\"capteur\":\"WV2\"}", 201).get("id").asLong();
    }

    // ------------------------------------------------------------------ exploitations, parcelles
    @Test
    void crudEtValidation() throws Exception {
        JsonNode e = envoyer("/api/exploitations", "{\"nom\":\"Domaine A\",\"region\":\"Meknès\"}", 201);
        long id = e.get("id").asLong();
        assertThat(appel(get("/api/exploitations/" + id), 200).get("nom").asText()).isEqualTo("Domaine A");
        assertThat(envoyer("/api/exploitations", "{\"nom\":\"\"}", 400).get("code").asText()).isEqualTo("REQUETE_INVALIDE");
        assertThat(appel(get("/api/exploitations/999999"), 404).get("code").asText()).isEqualTo("INTROUVABLE");
        long p = envoyer("/api/exploitations/" + id + "/parcelles", "{\"nom\":\"Parcelle 1\"}", 201).get("id").asLong();
        assertThat(appel(get("/api/exploitations/" + id + "/parcelles"), 200).size()).isEqualTo(1);
        assertThat(appel(delete("/api/exploitations/" + id), 409).get("code").asText()).isEqualTo("EXPLOITATION_NON_VIDE");
        appel(delete("/api/parcelles/" + p), 204);
        appel(delete("/api/exploitations/" + id), 204);
    }

    // ------------------------------------------------------------------ oliviers
    @Test
    void importOliviersGeoJsonCsvEtErreurs() throws Exception {
        long e = envoyer("/api/exploitations", "{\"nom\":\"Import\"}", 201).get("id").asLong();
        long p = envoyer("/api/exploitations/" + e + "/parcelles", "{\"nom\":\"P\"}", 201).get("id").asLong();
        String gj = "{\"type\":\"FeatureCollection\",\"features\":["
                + "{\"type\":\"Feature\",\"properties\":{\"tree_id\":43536.0},\"geometry\":{\"type\":\"Point\",\"coordinates\":[17.519,40.724]}},"
                + "{\"type\":\"Feature\",\"properties\":{\"tree_id\":43544},\"geometry\":{\"type\":\"Point\",\"coordinates\":[17.5195,40.7246]}}]}";
        JsonNode b = appel(multipart("/api/parcelles/" + p + "/oliviers/import")
                .file(new MockMultipartFile("fichier", "a.geojson", "application/json", gj.getBytes())), 200);
        assertThat(b.get("importes").asInt()).isEqualTo(2);
        JsonNode b2 = appel(multipart("/api/parcelles/" + p + "/oliviers/import")
                .file(new MockMultipartFile("fichier", "a.geojson", "application/json", gj.getBytes())), 200);
        assertThat(b2.get("doublonsIgnores").asInt()).isEqualTo(2);
        assertThat(appel(get("/api/parcelles/" + p + "/oliviers"), 200).get(0).get("identifiant").asText()).isEqualTo("43536");
        // coordonnées projetées (UTM) au lieu de WGS84 : refus explicite
        JsonNode err = appel(multipart("/api/parcelles/" + p + "/oliviers/import")
                .file(new MockMultipartFile("fichier", "b.csv", "text/csv", "id,lon,lat\n1,712757.75,4511243.0\n".getBytes())), 400);
        assertThat(err.get("code").asText()).isEqualTo("COORDONNEES_INVALIDES");
        err = appel(multipart("/api/parcelles/" + p + "/oliviers/import")
                .file(new MockMultipartFile("fichier", "b.txt", "text/plain", "x".getBytes())), 400);
        assertThat(err.get("code").asText()).isEqualTo("FORMAT_NON_SUPPORTE");
    }

    // ------------------------------------------------------------------ images
    @Test
    void imagesImportEtReference() throws Exception {
        long p = parcelleAvecDonnees(2);
        JsonNode im = appel(multipart("/api/parcelles/" + p + "/images")
                .file(new MockMultipartFile("fichier", "zone 2019.tif", "image/tiff", new byte[]{1, 2, 3, 4}))
                .param("dateAcquisition", "2019-06-01").param("capteur", "WV2"), 201);
        assertThat(im.get("origine").asText()).isEqualTo("IMPORTE");
        assertThat(Files.exists(stockage.resolve(im.get("chemin").asText()))).isTrue();
        assertThat(im.get("chemin").asText()).startsWith("uploads/parcelle-" + p + "/");
        JsonNode err = appel(multipart("/api/parcelles/" + p + "/images")
                .file(new MockMultipartFile("fichier", "x.png", "image/png", new byte[]{1})), 400);
        assertThat(err.get("code").asText()).isEqualTo("FORMAT_NON_SUPPORTE");
        Path hors = Files.createTempFile("hors", ".tif");
        err = envoyer("/api/parcelles/" + p + "/images/reference", "{\"chemin\":\"" + hors.toString().replace("\\", "\\\\") + "\"}", 400);
        assertThat(err.get("code").asText()).isEqualTo("CHEMIN_NON_AUTORISE");
        err = envoyer("/api/parcelles/" + p + "/images/reference",
                "{\"chemin\":\"" + racineRef.resolve("absent.tif").toString().replace("\\", "\\\\") + "\"}", 400);
        assertThat(err.get("code").asText()).isEqualTo("FICHIER_INTROUVABLE");
        image(p, "ok.tif", "2019-06-01");
    }

    // ------------------------------------------------------------------ analyses
    @Test
    void analyseAccepteeEnregistreeEtRelue() throws Exception {
        long p = parcelleAvecDonnees(8);
        long av = image(p, "a2019.tif", "2019-06-01"), ap = image(p, "a2021.tif", "2021-06-01");
        faux.treeIds = oliviers.findByParcelleIdOrderById(p).stream().map(o -> o.id).toList();
        JsonNode a = envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 202);
        long id = a.get("id").asLong();
        assertThat(a.get("statut").asText()).isEqualTo("SOUMISE");
        assertThat(a.get("inferenceId").asText()).isEqualTo("abc123");
        // requête envoyée à FastAPI : références de fichiers (pas de contenu), arbres = identifiants internes
        JsonNode req = json.readTree(faux.requetesPost.get(0));
        assertThat(req.get("image_avant").asText()).endsWith("a2019.tif");
        assertThat(req.get("arbres").asText()).isEqualTo("spring/analyses/" + id + "/arbres.geojson");
        JsonNode gj = json.readTree(stockage.resolve(req.get("arbres").asText()).toFile());
        assertThat(gj.get("features").size()).isEqualTo(8);
        // résultats pas encore disponibles
        assertThat(appel(get("/api/analyses/" + id + "/resultats"), 409).get("code").asText()).isEqualTo("RESULTATS_NON_DISPONIBLES");
        JsonNode s = appel(post("/api/analyses/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("TERMINEE");
        assertThat(s.get("statutLot").asText()).isEqualTo("ACCEPTE");
        assertThat(s.get("decisionsExploitables").asBoolean()).isTrue();
        assertThat(s.get("nbAlertes").asInt()).isEqualTo(4);
        assertThat(s.get("nbAlertesFortes").asInt()).isEqualTo(2);
        assertThat(s.get("nbNonEvaluables").asInt()).isEqualTo(2);
        assertThat(s.get("resume").get("bande_incertitude_G3").get(1).asDouble()).isEqualTo(0.931);
        JsonNode r = appel(get("/api/analyses/" + id + "/resultats"), 200);
        assertThat(r.get("arbres").size()).isEqualTo(8);
        assertThat(r.get("parCategorie").get("alerte").asInt()).isEqualTo(4);
        assertThat(r.get("arbres").get(0).get("olivierId").asLong()).isIn(faux.treeIds);
        assertThat(r.get("avertissement").asText()).contains("pas un diagnostic");
        assertThat(appel(get("/api/analyses/" + id + "/resultats?categorie=alerte"), 200).get("arbres").size()).isEqualTo(4);
        assertThat(appel(get("/api/analyses/" + id + "/resultats?categorie=xx"), 400).get("code").asText()).isEqualTo("CATEGORIE_INCONNUE");
        assertThat(appel(get("/api/parcelles/" + p + "/analyses"), 200).size()).isEqualTo(1);
        // l'historique des résultats survit à la suppression des oliviers
        appel(delete("/api/parcelles/" + p + "/oliviers"), 200);
        assertThat(appel(get("/api/analyses/" + id + "/resultats"), 200).get("arbres").size()).isEqualTo(8);
    }

    @Test
    void lotSuspenduJamaisPresenteCommeExploitable() throws Exception {
        long p = parcelleAvecDonnees(8);
        long av = image(p, "s2019.tif", "2019-06-01"), ap = image(p, "s2021.tif", "2021-06-01");
        faux.treeIds = oliviers.findByParcelleIdOrderById(p).stream().map(o -> o.id).toList();
        faux.mode = FauxServiceInference.Mode.SUSPENDU;
        long id = envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 202).get("id").asLong();
        JsonNode s = appel(post("/api/analyses/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("TERMINEE");
        assertThat(s.get("statutLot").asText()).isEqualTo("SUSPENDU");
        assertThat(s.get("decisionsExploitables").asBoolean()).isFalse();
        assertThat(s.get("nbAlertes").asInt()).isZero();
        JsonNode r = appel(get("/api/analyses/" + id + "/resultats"), 200);
        assertThat(r.get("decisionsExploitables").asBoolean()).isFalse();
        assertThat(r.get("parCategorie").get("suspendu").asInt()).isEqualTo(8);
        assertThat(r.get("parCategorie").get("alerte").asInt()).isZero();
        for (JsonNode t : r.get("arbres")) {
            assertThat(t.get("categorie").asText()).isEqualTo("suspendu");
            assertThat(t.get("decision").asText()).isEqualTo("lot_suspendu");
        }
    }

    @Test
    void erreursDuServiceInference() throws Exception {
        long p = parcelleAvecDonnees(3);
        long av = image(p, "e2019.tif", "2019-06-01"), ap = image(p, "e2021.tif", "2021-06-01");
        String corps = "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}";
        // échec côté inférence (données invalides)
        faux.mode = FauxServiceInference.Mode.ECHEC;
        long id = envoyer("/api/parcelles/" + p + "/analyses", corps, 202).get("id").asLong();
        JsonNode s = appel(post("/api/analyses/" + id + "/rafraichir"), 200);
        assertThat(s.get("statut").asText()).isEqualTo("ECHEC");
        assertThat(s.get("erreurType").asText()).isEqualTo("DONNEES_INVALIDES");
        assertThat(appel(get("/api/analyses/" + id + "/resultats"), 409).get("code").asText()).isEqualTo("RESULTATS_NON_DISPONIBLES");
        // requête rejetée (400) à la soumission
        faux.mode = FauxServiceInference.Mode.REJET_400;
        JsonNode r = envoyer("/api/parcelles/" + p + "/analyses", corps, 202);
        assertThat(r.get("statut").asText()).isEqualTo("ECHEC");
        assertThat(r.get("erreurType").asText()).isEqualTo("REQUETE_REJETEE");
        // relance après correction
        faux.mode = FauxServiceInference.Mode.ACCEPTE;
        faux.treeIds = oliviers.findByParcelleIdOrderById(p).stream().map(o -> o.id).toList();
        JsonNode rl = appel(post("/api/analyses/" + r.get("id").asLong() + "/relancer"), 202);
        assertThat(rl.get("statut").asText()).isEqualTo("SOUMISE");
        assertThat(appel(post("/api/analyses/" + rl.get("id").asLong() + "/rafraichir"), 200).get("statut").asText()).isEqualTo("TERMINEE");
        assertThat(appel(post("/api/analyses/" + rl.get("id").asLong() + "/relancer"), 409).get("code").asText()).isEqualTo("NON_RELANCABLE");
        // validations métier
        assertThat(envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + ap + ",\"imageApresId\":" + av + "}", 400)
                .get("code").asText()).isEqualTo("ORDRE_DES_DATES");
        assertThat(envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + av + "}", 400)
                .get("code").asText()).isEqualTo("IMAGES_IDENTIQUES");
        assertThat(envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + "}", 400).get("code").asText()).isEqualTo("REQUETE_INVALIDE");
    }

    @Test
    void serviceInjoignable() throws Exception {
        long p = parcelleAvecDonnees(2);
        long av = image(p, "i2019.tif", "2019-06-01"), ap = image(p, "i2021.tif", "2021-06-01");
        faux.arreter();
        try {
            JsonNode r = envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 202);
            assertThat(r.get("statut").asText()).isEqualTo("ECHEC");
            assertThat(r.get("erreurType").asText()).isEqualTo("SERVICE_INFERENCE_INJOIGNABLE");
            assertThat(appel(get("/api/inference/etat"), 200).get("joignable").asBoolean()).isFalse();
        } finally {
            faux = new FauxServiceInference();   // nouveau port : non utilisé par le contexte, les tests suivants n'en dépendent pas
        }
    }

    @Test
    void parcelleSansOliviersRefusee() throws Exception {
        long e = envoyer("/api/exploitations", "{\"nom\":\"Vide\"}", 201).get("id").asLong();
        long p = envoyer("/api/exploitations/" + e + "/parcelles", "{\"nom\":\"P\"}", 201).get("id").asLong();
        long av = image(p, "v2019.tif", "2019-06-01"), ap = image(p, "v2021.tif", "2021-06-01");
        assertThat(envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 400)
                .get("code").asText()).isEqualTo("AUCUN_OLIVIER");
        assertThat(List.of(appel(get("/api/analyses"), 200).size())).isNotEmpty();
    }

    // ------------------------------------------------------------------ contrôle d'entrée multi-source (phase 1)
    @Test
    void imageProfileeALImportEtTypeDeclareVerifie() throws Exception {
        long p = parcelleAvecDonnees(1);
        Path f = racineRef.resolve("profil2019.tif");
        Files.write(f, new byte[]{1, 2, 3});
        String chemin = f.toString().replace("\\", "\\\\");
        JsonNode im = envoyer("/api/parcelles/" + p + "/images/reference", "{\"chemin\":\"" + chemin
                + "\",\"dateAcquisition\":\"2019-06-01\",\"capteur\":\"WV2\",\"typeDeclare\":\"satellite_rgb\"}", 201);
        assertThat(im.get("typeDeclare").asText()).isEqualTo("satellite_rgb");
        assertThat(im.get("typeRetenu").asText()).isEqualTo("satellite_rgb");
        assertThat(im.get("routeIndicative").asText()).isEqualTo("IN_DOMAIN");
        JsonNode req = json.readTree(faux.requetesProfil.get(0));
        assertThat(req.get("type_declare").asText()).isEqualTo("satellite_rgb");
        assertThat(req.get("capteur").asText()).isEqualTo("WV2");
        assertThat(req.get("date").asText()).isEqualTo("2019-06-01");
        JsonNode prof = appel(get("/api/parcelles/" + p + "/images/" + im.get("id").asLong() + "/profil"), 200);
        assertThat(prof.at("/profil/profil/roles_bandes/0").asText()).isEqualTo("R");
        // type inconnu refusé par Spring avant tout appel
        assertThat(envoyer("/api/parcelles/" + p + "/images/reference", "{\"chemin\":\"" + chemin
                + "\",\"typeDeclare\":\"hyperspectral_magique\"}", 400).get("code").asText()).isEqualTo("TYPE_IMAGE_INCONNU");
    }

    @Test
    void profilIndisponibleNeBloquePasLImport() throws Exception {
        long p = parcelleAvecDonnees(1);
        faux.profilIndisponible = true;
        long id = image(p, "sansprofil.tif", "2019-06-01");
        JsonNode im = appel(get("/api/parcelles/" + p + "/images"), 200).get(0);
        assertThat(im.get("id").asLong()).isEqualTo(id);
        assertThat(im.get("typeRetenu").isNull()).isTrue();          // rien d'inventé
        assertThat(appel(get("/api/parcelles/" + p + "/images/" + id + "/profil"), 503).get("code").asText()).isEqualTo("PROFIL_INDISPONIBLE");
        faux.profilIndisponible = false;                              // recalcul à la demande dès que le service répond
        assertThat(appel(get("/api/parcelles/" + p + "/images/" + id + "/profil"), 200).get("routeIndicative").asText()).isEqualTo("IN_DOMAIN");
    }

    @Test
    void capteurEtDatesTransmisALAnalyse() throws Exception {
        long p = parcelleAvecDonnees(2);
        long av = image(p, "c2019.tif", "2019-06-01"), ap = image(p, "c2021.tif", "2021-06-01");
        envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 202);
        JsonNode req = json.readTree(faux.requetesPost.get(0));
        assertThat(req.get("capteur_avant").asText()).isEqualTo("WV2");
        assertThat(req.get("capteur_apres").asText()).isEqualTo("WV2");
        assertThat(req.get("date_avant").asText()).isEqualTo("2019-06-01");
        assertThat(req.get("date_apres").asText()).isEqualTo("2021-06-01");
        assertThat(req.has("autoriser_exploratoire")).isFalse();     // Spring ne demande jamais le mode exploratoire
    }

    @Test
    void refusDuControleDEntreeSansAucunScore() throws Exception {
        long p = parcelleAvecDonnees(3);
        long av = image(p, "r2019.tif", "2019-06-01"), ap = image(p, "r2021.tif", "2021-06-01");
        faux.mode = FauxServiceInference.Mode.REJET_422;
        JsonNode a = envoyer("/api/parcelles/" + p + "/analyses", "{\"imageAvantId\":" + av + ",\"imageApresId\":" + ap + "}", 202);
        assertThat(a.get("statut").asText()).isEqualTo("ECHEC");
        assertThat(a.get("erreurType").asText()).isEqualTo("EXPLORATOIRE_DESACTIVE");
        assertThat(a.get("route").asText()).isEqualTo("EXPLORATORY");
        assertThat(a.get("decisionsExploitables").asBoolean()).isFalse();
        assertThat(a.get("inferenceId").isNull()).isTrue();
        assertThat(appel(get("/api/analyses/" + a.get("id").asLong() + "/resultats"), 409).get("code").asText())
                .isEqualTo("RESULTATS_NON_DISPONIBLES");
    }
}
