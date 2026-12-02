package com.olivesmart.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.olivesmart.domain.Parcelle;

public interface ParcelleRepository extends JpaRepository<Parcelle, Long> {
    List<Parcelle> findByExploitationIdOrderByNom(Long exploitationId);
    long countByExploitationId(Long exploitationId);
}
