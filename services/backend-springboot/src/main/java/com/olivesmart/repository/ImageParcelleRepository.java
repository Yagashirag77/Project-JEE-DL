package com.olivesmart.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.olivesmart.domain.ImageParcelle;

public interface ImageParcelleRepository extends JpaRepository<ImageParcelle, Long> {
    List<ImageParcelle> findByParcelleIdOrderByDateAcquisition(Long parcelleId);
}
