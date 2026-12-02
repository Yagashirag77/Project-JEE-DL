package com.olivesmart.domain;

import java.time.Instant;

import jakarta.persistence.*;

/**
 * Détection de couronnes d'olivier sur une image drone (YOLO11n via FastAPI). Parcours DISTINCT de l'analyse temporelle :
 * aucune décision de santé ni de disparition. Le fichier image reste sur disque ; seule sa référence est en base.
 */
@Entity
@Table(name = "detection_couronnes")
public class DetectionCouronnes {

    public enum Statut { SOUMISE, EN_COURS, TERMINEE, ECHEC }

    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    /** Rattachement facultatif à une parcelle (organisation) ; la détection n'utilise pas les oliviers importés. */
    @ManyToOne
    @JoinColumn(name = "parcelle_id")
    public Parcelle parcelle;

    @Column(length = 200)
    public String libelle;

    /** Chemin transmis à FastAPI : relatif au stockage partagé, ou absolu dans une racine autorisée. */
    @Column(nullable = false, length = 1000)
    public String chemin;

    @Column(length = 300)
    public String nomOriginal;

    public Long tailleOctets;

    /** IMPORTE (copié dans le stockage) ou REFERENCE (fichier serveur existant, jamais copié ni modifié). */
    @Column(nullable = false, length = 20)
    public String origine;

    /** Résolution au sol déclarée par l'utilisateur (cm/px) ; confrontée aux métadonnées par FastAPI. */
    public Double gsdCmDeclaree;

    public Integer chevauchementPx;

    @Enumerated(EnumType.STRING) @Column(nullable = false, length = 20)
    public Statut statut;

    @Column(length = 200)
    public String etape;

    @Column(length = 64)
    public String inferenceId;

    /** DOMAINE_VALIDE | HORS_DOMAINE_VALIDE | ECHELLE_NON_VERIFIEE (décidé par FastAPI). */
    @Column(length = 40)
    public String statutCompatibilite;

    @Column(length = 2000)
    public String avertissements;

    @Column(length = 1000)
    public String message;

    public Integer nbCouronnes;
    public Double seuil;
    public Double confianceMoyenne;
    public Double confianceMin;
    public Double confianceMax;
    public Integer largeurPx;
    public Integer hauteurPx;
    public Double gsdCm;
    public Boolean georeference;

    @Column(length = 200)
    public String crs;

    public Integer nbTuiles;
    public Double apercuFacteur;
    public Double dureeS;

    @Column(length = 64)
    public String modeleSha256;

    @Column(length = 40)
    public String erreurType;

    @Column(length = 2000)
    public String erreurMessage;

    @Column(nullable = false)
    public Instant creeLe = Instant.now();

    public Instant termineeLe;
}
