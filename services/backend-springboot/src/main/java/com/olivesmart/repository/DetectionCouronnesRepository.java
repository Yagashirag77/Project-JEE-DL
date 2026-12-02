package com.olivesmart.repository;

import java.util.Collection;
import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.olivesmart.domain.DetectionCouronnes;

public interface DetectionCouronnesRepository extends JpaRepository<DetectionCouronnes, Long> {
    List<DetectionCouronnes> findAllByOrderByCreeLeDesc();
    List<DetectionCouronnes> findByParcelleIdOrderByCreeLeDesc(Long parcelleId);
    List<DetectionCouronnes> findByStatutIn(Collection<DetectionCouronnes.Statut> statuts);
}
