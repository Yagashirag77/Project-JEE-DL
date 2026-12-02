package com.olivesmart.domain;

import java.time.Instant;
import java.time.LocalDate;

import jakarta.persistence.*;

/** Image RGB (GeoTIFF) d'une parcelle à une date. Le fichier reste sur disque ; seule sa référence est en base. */
@Entity
@Table(name = "image_parcelle")
public class ImageParcelle {
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false)
    @JoinColumn(name = "parcelle_id")
    public Parcelle parcelle;

    public LocalDate dateAcquisition;

    @Column(length = 100)
    public String capteur;

    /** Chemin transmis au service d'inférence : relatif au stockage partagé, ou absolu dans une racine autorisée. */
    @Column(nullable = false, length = 1000)
    public String chemin;

    @Column(length = 300)
    public String nomOriginal;

    public Long tailleOctets;

    /** IMPORTE (copié dans le stockage) ou REFERENCE (fichier serveur existant, jamais copié ni modifié). */
    @Column(nullable = false, length = 20)
    public String origine;

    @Column(nullable = false)
    public Instant creeLe = Instant.now();

    // ---- contrôle d'entrée multi-source (phase 1) : colonnes facultatives, remplies au mieux à l'import
    /** Type déclaré par l'utilisateur (satellite_rgb, drone_orthomosaique_rgb, photo_sol_arbre…), confronté aux métadonnées. */
    @Column(length = 40)
    public String typeDeclare;

    /** Type retenu par le service d'inférence (détecté, ou déclaré quand les métadonnées ne peuvent pas trancher). */
    @Column(length = 40)
    public String typeRetenu;

    /** Route qu'obtiendrait cette image dans une paire homogène : IN_DOMAIN, EXPLORATORY, SPECIALIZED_MODEL_REQUIRED, REJECTED. */
    @Column(length = 40)
    public String routeIndicative;

    /** Profil complet renvoyé par POST /images/profil (bandes, résolution native, CRS, nodata, date, capteur…). */
    @Lob @Column(columnDefinition = "TEXT")
    public String profilJson;
}
