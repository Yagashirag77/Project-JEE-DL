package com.olivesmart.domain;

import java.time.Instant;

import jakarta.persistence.*;

/** Analyse temporelle d'une parcelle entre deux images. */
@Entity
@Table(name = "analyse")
public class Analyse {

    public enum Statut { SOUMISE, EN_COURS, TERMINEE, ECHEC }

    /** Décision des garde-fous au niveau du lot (G4). SUSPENDU : aucune décision automatique n'est valable. */
    public enum StatutLot { ACCEPTE, SUSPENDU }

    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false)
    @JoinColumn(name = "parcelle_id")
    public Parcelle parcelle;

    @ManyToOne(optional = false)
    @JoinColumn(name = "image_avant_id")
    public ImageParcelle imageAvant;

    @ManyToOne(optional = false)
    @JoinColumn(name = "image_apres_id")
    public ImageParcelle imageApres;

    public boolean corrigerRecalage;

    @Enumerated(EnumType.STRING) @Column(nullable = false, length = 20)
    public Statut statut;

    @Column(length = 200)
    public String etape;

    /** Identifiant de l'analyse dans le service FastAPI. */
    @Column(length = 64)
    public String inferenceId;

    /** Route du contrôle d'entrée multi-source décidée par FastAPI (IN_DOMAIN, EXPLORATORY, SPECIALIZED_MODEL_REQUIRED, REJECTED). */
    @Column(length = 40)
    public String route;

    @Enumerated(EnumType.STRING) @Column(length = 20)
    public StatutLot statutLot;

    @Column(length = 1000)
    public String messageLot;

    public Integer nbArbresEnvoyes;
    public Integer nbArbresAnalyses;
    public Integer nbAlertes;
    public Integer nbAlertesFortes;
    public Integer nbNonEvaluables;
    public Double tauxAlerteLot;
    public Double seuil;

    @Column(length = 64)
    public String modeleSha256;

    @Lob @Column(columnDefinition = "TEXT")
    public String resumeJson;

    @Column(length = 40)
    public String erreurType;

    @Column(length = 2000)
    public String erreurMessage;

    @Column(nullable = false)
    public Instant creeLe = Instant.now();

    public Instant termineeLe;

    /** Vrai seulement si l'analyse est terminée ET que le lot n'est pas suspendu. Même alors, une alerte reste à vérifier. */
    public boolean decisionsExploitables() {
        return statut == Statut.TERMINEE && statutLot == StatutLot.ACCEPTE;
    }
}
