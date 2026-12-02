package com.olivesmart.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;

import com.olivesmart.domain.CouronneDetectee;

public interface CouronneDetecteeRepository extends JpaRepository<CouronneDetectee, Long> {
    List<CouronneDetectee> findByDetectionIdOrderByNumero(Long detectionId);
    long countByDetectionId(Long detectionId);

    @Modifying
    @Query("delete from CouronneDetectee c where c.detection.id = :id")
    int supprimerDeDetection(Long id);
}
