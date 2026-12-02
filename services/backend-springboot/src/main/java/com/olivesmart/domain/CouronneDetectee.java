package com.olivesmart.domain;

import jakarta.persistence.*;

/** Couronne détectée (boîte en pixels de l'image d'origine, score ≥ seuil validé, position WGS84 si l'image est géoréférencée). */
@Entity
@Table(name = "couronne_detectee", indexes = @Index(columnList = "detection_id"))
public class CouronneDetectee {
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false, fetch = FetchType.LAZY)
    @JoinColumn(name = "detection_id")
    public DetectionCouronnes detection;

    public int numero;
    public double x1;
    public double y1;
    public double x2;
    public double y2;
    public double score;

    /** Vrai si la boîte touche un bord intérieur de tuile (couronne possiblement partielle). */
    public boolean coupeeBordTuile;

    public Double diametreM;
    public Double longitude;
    public Double latitude;
    public Double xCrs;
    public Double yCrs;

    /** Contour WGS84 [[lon, lat], …] (JSON), si l'image est géoréférencée. */
    @Column(length = 1200)
    public String contourWgs84;
}
