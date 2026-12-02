package com.olivesmart.domain;

import java.time.Instant;

import jakarta.persistence.*;

/** Un olivier géolocalisé (WGS84). Son identifiant interne sert de tree_id auprès du service d'inférence. */
@Entity
@Table(name = "olivier", uniqueConstraints = @UniqueConstraint(columnNames = {"parcelle_id", "identifiant_externe"}),
       indexes = @Index(columnList = "parcelle_id"))
public class Olivier {
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false)
    @JoinColumn(name = "parcelle_id")
    public Parcelle parcelle;

    /** Identifiant fourni dans le fichier importé (ex. identifiant OQDS, numéro de plantation). */
    @Column(name = "identifiant_externe", nullable = false, length = 100)
    public String identifiantExterne;

    @Column(nullable = false)
    public double longitude;

    @Column(nullable = false)
    public double latitude;

    @Column(nullable = false)
    public Instant creeLe = Instant.now();
}
