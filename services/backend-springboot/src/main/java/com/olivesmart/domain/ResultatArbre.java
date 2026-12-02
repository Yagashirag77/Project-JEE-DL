package com.olivesmart.domain;

import jakarta.persistence.*;

/** Résultat d'une analyse pour un olivier (score, décision, garde-fous). */
@Entity
@Table(name = "resultat_arbre", indexes = {@Index(columnList = "analyse_id"), @Index(columnList = "analyse_id,categorie")})
public class ResultatArbre {

    /** alerte | non_alerte | non_evaluable | suspendu (lot suspendu par G4). */
    public enum Categorie { alerte, non_alerte, non_evaluable, suspendu }

    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false, fetch = FetchType.LAZY)
    @JoinColumn(name = "analyse_id")
    public Analyse analyse;

    @ManyToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "olivier_id")
    public Olivier olivier;

    /** Lecture de la clé étrangère sans initialiser le proxy (champs publics : pas d'interception par Hibernate). */
    @Column(name = "olivier_id", insertable = false, updatable = false)
    public Long olivierId;

    @Column(length = 100)
    public String identifiantExterne;

    public double longitude;
    public double latitude;
    public double score;

    @Column(length = 40, nullable = false)
    public String decision;

    @Column(length = 40)
    public String decisionHorsG4;

    @Enumerated(EnumType.STRING) @Column(length = 20, nullable = false)
    public Categorie categorie;

    public boolean g1;
    public boolean g2;
    public boolean g5;
    public boolean recalageVerifiable;
    public double decalagePx;
    public double dlum;
    public double noirMax;

    @Column(length = 40)
    public String bloc;
}
