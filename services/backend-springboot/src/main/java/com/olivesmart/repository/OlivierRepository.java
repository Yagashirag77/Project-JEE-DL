package com.olivesmart.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;

import com.olivesmart.domain.Olivier;

public interface OlivierRepository extends JpaRepository<Olivier, Long> {
    List<Olivier> findByParcelleIdOrderById(Long parcelleId);
    long countByParcelleId(Long parcelleId);
    boolean existsByParcelleIdAndIdentifiantExterne(Long parcelleId, String identifiantExterne);

    @Query("select o.identifiantExterne from Olivier o where o.parcelle.id = ?1")
    List<String> identifiantsDeParcelle(Long parcelleId);

    @Modifying
    @Query("delete from Olivier o where o.parcelle.id = ?1")
    int supprimerDeParcelle(Long parcelleId);
}
