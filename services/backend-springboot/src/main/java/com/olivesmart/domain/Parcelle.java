package com.olivesmart.domain;

import java.time.Instant;

import jakarta.persistence.*;

@Entity
@Table(name = "parcelle")
public class Parcelle {
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    @ManyToOne(optional = false)
    @JoinColumn(name = "exploitation_id")
    public Exploitation exploitation;

    @Column(nullable = false, length = 200)
    public String nom;

    @Column(length = 200)
    public String variete;

    public Double surfaceHa;

    @Column(nullable = false)
    public Instant creeLe = Instant.now();
}
