package com.olivesmart.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;

import com.olivesmart.domain.ResultatArbre;

public interface ResultatArbreRepository extends JpaRepository<ResultatArbre, Long> {
    List<ResultatArbre> findByAnalyseIdOrderByScoreDesc(Long analyseId);
    List<ResultatArbre> findByAnalyseIdAndCategorieOrderByScoreDesc(Long analyseId, ResultatArbre.Categorie categorie);
    long countByAnalyseId(Long analyseId);

    @Modifying
    @Query("delete from ResultatArbre r where r.analyse.id = ?1")
    int supprimerDeAnalyse(Long analyseId);

    @Modifying
    @Query("update ResultatArbre r set r.olivier = null where r.olivier.parcelle.id = ?1")
    int detacherOliviersDeParcelle(Long parcelleId);
}
