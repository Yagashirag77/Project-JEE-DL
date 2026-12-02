package com.olivesmart.service;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.UUID;

import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import com.olivesmart.config.OliveSmartProperties;
import com.olivesmart.web.ApiException;

/**
 * Stockage partagé avec FastAPI. Les fichiers importés sont copiés sous storage/uploads ; les fichiers « référencés »
 * restent à leur place (lecture seule) et doivent se trouver dans une racine autorisée.
 */
@Service
public class StockageService {
    private final Path racine;
    private final List<Path> racinesReference;

    public StockageService(OliveSmartProperties props) throws IOException {
        this.racine = props.storagePath();
        this.racinesReference = props.referenceRootPaths();
        Files.createDirectories(racine.resolve("uploads"));
        Files.createDirectories(racine.resolve("spring"));
    }

    public Path racine() {
        return racine;
    }

    /** Copie un fichier importé et renvoie son chemin relatif au stockage (format transmis à FastAPI). */
    public String enregistrer(MultipartFile fichier, String sousDossier, List<String> extensions) {
        String nom = nettoyer(fichier.getOriginalFilename());
        String ext = nom.contains(".") ? nom.substring(nom.lastIndexOf('.') + 1).toLowerCase() : "";
        if (!extensions.contains(ext)) {
            throw ApiException.invalide("FORMAT_NON_SUPPORTE", "Extension ." + ext + " non acceptée (attendu : " + String.join(", ", extensions) + ").");
        }
        if (fichier.isEmpty()) {
            throw ApiException.invalide("FICHIER_VIDE", "Le fichier " + nom + " est vide.");
        }
        Path dossier = racine.resolve("uploads").resolve(sousDossier);
        Path cible = dossier.resolve(UUID.randomUUID().toString().substring(0, 8) + "_" + nom);
        try (InputStream in = fichier.getInputStream()) {
            Files.createDirectories(dossier);
            Files.copy(in, cible, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new ApiException(org.springframework.http.HttpStatus.INTERNAL_SERVER_ERROR, "STOCKAGE", "Écriture impossible : " + e.getMessage());
        }
        return relatif(cible);
    }

    /** Valide la référence à un fichier serveur existant (aucune copie). Renvoie le chemin absolu normalisé. */
    public Path verifierReference(String chemin) {
        Path p = Path.of(chemin).toAbsolutePath().normalize();
        boolean autorise = p.startsWith(racine) || racinesReference.stream().anyMatch(p::startsWith);
        if (!autorise) {
            throw ApiException.invalide("CHEMIN_NON_AUTORISE", "Le fichier doit se trouver dans le stockage ou une racine autorisée : " + racinesReference);
        }
        if (!Files.isRegularFile(p)) {
            throw ApiException.invalide("FICHIER_INTROUVABLE", "Fichier introuvable sur le serveur : " + chemin);
        }
        return p;
    }

    /** Écrit un fichier généré (ex. GeoJSON des arbres d'une analyse) et renvoie son chemin relatif. */
    public String ecrire(String cheminRelatif, byte[] contenu) {
        Path cible = racine.resolve(cheminRelatif).normalize();
        try {
            Files.createDirectories(cible.getParent());
            Files.write(cible, contenu);
        } catch (IOException e) {
            throw new ApiException(org.springframework.http.HttpStatus.INTERNAL_SERVER_ERROR, "STOCKAGE", "Écriture impossible : " + e.getMessage());
        }
        return relatif(cible);
    }

    public String relatif(Path p) {
        return racine.relativize(p.toAbsolutePath().normalize()).toString().replace('\\', '/');
    }

    private static String nettoyer(String nom) {
        String n = nom == null ? "fichier" : Path.of(nom).getFileName().toString();
        return n.replaceAll("[^A-Za-z0-9._-]", "_");
    }
}
