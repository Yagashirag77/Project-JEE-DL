package com.olivesmart.repository;

import java.util.Collection;
import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.olivesmart.domain.Analyse;

public interface AnalyseRepository extends JpaRepository<Analyse, Long> {
    List<Analyse> findByParcelleIdOrderByCreeLeDesc(Long parcelleId);
    List<Analyse> findAllByOrderByCreeLeDesc();
    List<Analyse> findByStatutIn(Collection<Analyse.Statut> statuts);
    long countByParcelleId(Long parcelleId);
    boolean existsByImageAvantIdOrImageApresId(Long avant, Long apres);
}
