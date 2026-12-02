package com.olivesmart.service;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.olivesmart.domain.Olivier;
import com.olivesmart.domain.Parcelle;
import com.olivesmart.repository.OlivierRepository;
import com.olivesmart.web.ApiException;

/**
 * Import des oliviers d'une parcelle en WGS84 :
 *  - GeoJSON (FeatureCollection de points, ou de polygones → centre des sommets) ; identifiant = propriété tree_id,
 *    id ou identifiant, sinon numéro d'ordre ;
 *  - CSV avec colonnes (id|identifiant|tree_id), (lon|longitude), (lat|latitude), séparateur « , » ou « ; ».
 */
@Service
public class ImportOliviersService {

    public record Point(String identifiant, double lon, double lat) {}
    public record Bilan(int lus, int importes, int doublonsIgnores, long totalParcelle) {}

    private final OlivierRepository oliviers;
    private final ObjectMapper json;

    public ImportOliviersService(OlivierRepository oliviers, ObjectMapper json) {
        this.oliviers = oliviers;
        this.json = json;
    }

    @Transactional
    public Bilan importer(Parcelle parcelle, String nomFichier, InputStream contenu) {
        String nom = nomFichier == null ? "" : nomFichier.toLowerCase(Locale.ROOT);
        List<Point> points;
        try {
            if (nom.endsWith(".geojson") || nom.endsWith(".json")) points = lireGeoJson(contenu);
            else if (nom.endsWith(".csv")) points = lireCsv(contenu);
            else throw ApiException.invalide("FORMAT_NON_SUPPORTE", "Format d'arbres accepté : .geojson ou .csv (WGS84).");
        } catch (IOException e) {
            throw ApiException.invalide("FICHIER_ILLISIBLE", "Lecture impossible : " + e.getMessage());
        }
        if (points.isEmpty()) throw ApiException.invalide("AUCUN_ARBRE", "Aucun arbre trouvé dans le fichier.");
        Set<String> existants = new HashSet<>(oliviers.identifiantsDeParcelle(parcelle.id));
        List<Olivier> nouveaux = new ArrayList<>();
        int doublons = 0;
        for (Point p : points) {
            if (p.lon < -180 || p.lon > 180 || p.lat < -90 || p.lat > 90) {
                throw ApiException.invalide("COORDONNEES_INVALIDES", "Coordonnées hors WGS84 pour l'arbre " + p.identifiant
                        + " (" + p.lon + ", " + p.lat + ") : le fichier doit être en longitude/latitude.");
            }
            if (!existants.add(p.identifiant)) { doublons++; continue; }
            Olivier o = new Olivier();
            o.parcelle = parcelle; o.identifiantExterne = p.identifiant; o.longitude = p.lon; o.latitude = p.lat;
            nouveaux.add(o);
        }
        oliviers.saveAll(nouveaux);
        return new Bilan(points.size(), nouveaux.size(), doublons, oliviers.countByParcelleId(parcelle.id));
    }

    List<Point> lireGeoJson(InputStream in) throws IOException {
        JsonNode racine = json.readTree(in);
        JsonNode crs = racine.path("crs").path("properties").path("name");
        if (!crs.isMissingNode() && !crs.asText().matches("(?i).*(CRS84|4326).*")) {
            throw ApiException.invalide("CRS_NON_SUPPORTE", "Le GeoJSON doit être en WGS84 (reçu : " + crs.asText() + ").");
        }
        JsonNode features = racine.path("features");
        if (!features.isArray()) throw ApiException.invalide("GEOJSON_INVALIDE", "FeatureCollection attendue.");
        List<Point> out = new ArrayList<>();
        int i = 0;
        for (JsonNode f : features) {
            i++;
            JsonNode g = f.path("geometry");
            double[] c = centre(g);
            if (c == null) continue;
            JsonNode pr = f.path("properties");
            String id = premier(pr, "tree_id", "id", "identifiant");
            if (id == null && f.hasNonNull("id")) id = f.get("id").asText();
            out.add(new Point(id == null ? String.valueOf(i) : normaliser(id), c[0], c[1]));
        }
        return out;
    }

    private static double[] centre(JsonNode g) {
        String type = g.path("type").asText();
        JsonNode c = g.path("coordinates");
        if ("Point".equals(type)) return new double[]{c.get(0).asDouble(), c.get(1).asDouble()};
        if ("Polygon".equals(type) || "MultiPoint".equals(type)) {
            JsonNode pts = "Polygon".equals(type) ? c.get(0) : c;
            double sx = 0, sy = 0; int n = 0;
            for (JsonNode p : pts) { sx += p.get(0).asDouble(); sy += p.get(1).asDouble(); n++; }
            return n == 0 ? null : new double[]{sx / n, sy / n};
        }
        return null;
    }

    private static String premier(JsonNode n, String... cles) {
        for (String k : cles) if (n.hasNonNull(k)) return n.get(k).asText();
        return null;
    }

    /** « 43536.0 » → « 43536 » (identifiants numériques écrits en flottant par certains outils). */
    private static String normaliser(String id) {
        return id.matches("-?\\d+\\.0+") ? id.substring(0, id.indexOf('.')) : id.trim();
    }

    List<Point> lireCsv(InputStream in) throws IOException {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String entete = r.readLine();
            if (entete == null) return List.of();
            String sep = entete.contains(";") ? ";" : ",";
            List<String> cols = Arrays.stream(entete.replace("﻿", "").split(sep)).map(s -> s.trim().toLowerCase(Locale.ROOT)).toList();
            int iId = index(cols, "id", "identifiant", "tree_id"), iLon = index(cols, "lon", "longitude"), iLat = index(cols, "lat", "latitude");
            if (iLon < 0 || iLat < 0) {
                throw ApiException.invalide("CSV_INVALIDE", "Colonnes lon/longitude et lat/latitude obligatoires (WGS84). Colonnes lues : " + cols);
            }
            List<Point> out = new ArrayList<>();
            String l; int n = 0;
            while ((l = r.readLine()) != null) {
                if (l.isBlank()) continue;
                n++;
                String[] v = l.split(sep, -1);
                try {
                    out.add(new Point(iId >= 0 ? normaliser(v[iId]) : String.valueOf(n),
                            Double.parseDouble(v[iLon].trim()), Double.parseDouble(v[iLat].trim())));
                } catch (RuntimeException e) {
                    throw ApiException.invalide("CSV_INVALIDE", "Ligne " + (n + 1) + " illisible : " + l);
                }
            }
            return out;
        }
    }

    private static int index(List<String> cols, String... noms) {
        for (String n : noms) { int i = cols.indexOf(n); if (i >= 0) return i; }
        return -1;
    }
}
