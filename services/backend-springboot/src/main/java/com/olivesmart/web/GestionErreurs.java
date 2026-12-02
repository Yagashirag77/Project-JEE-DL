package com.olivesmart.web;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.MissingServletRequestParameterException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.method.annotation.MethodArgumentTypeMismatchException;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.support.MissingServletRequestPartException;

/** Toutes les erreurs sont renvoyées au format {code, message, horodatage}. */
@RestControllerAdvice
public class GestionErreurs {
    private static final Logger log = LoggerFactory.getLogger(GestionErreurs.class);

    private static ResponseEntity<Map<String, Object>> corps(HttpStatus s, String code, String message) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("code", code);
        m.put("message", message);
        m.put("statut", s.value());
        m.put("horodatage", Instant.now().toString());
        return ResponseEntity.status(s).body(m);
    }

    @ExceptionHandler(ApiException.class)
    ResponseEntity<Map<String, Object>> api(ApiException e) {
        return corps(e.status, e.code, e.getMessage());
    }

    @ExceptionHandler(MethodArgumentNotValidException.class)
    ResponseEntity<Map<String, Object>> validation(MethodArgumentNotValidException e) {
        String msg = e.getBindingResult().getFieldErrors().stream()
                .map(f -> f.getField() + " : " + f.getDefaultMessage()).reduce((a, b) -> a + " ; " + b).orElse("requête invalide");
        return corps(HttpStatus.BAD_REQUEST, "REQUETE_INVALIDE", msg);
    }

    @ExceptionHandler({HttpMessageNotReadableException.class, MissingServletRequestParameterException.class,
            MissingServletRequestPartException.class, MethodArgumentTypeMismatchException.class})
    ResponseEntity<Map<String, Object>> requete(Exception e) {
        return corps(HttpStatus.BAD_REQUEST, "REQUETE_INVALIDE", e.getMessage());
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    ResponseEntity<Map<String, Object>> taille(MaxUploadSizeExceededException e) {
        return corps(HttpStatus.PAYLOAD_TOO_LARGE, "FICHIER_TROP_GROS", "Fichier trop volumineux : référencer un fichier serveur à la place.");
    }

    @ExceptionHandler(Exception.class)
    ResponseEntity<Map<String, Object>> autre(Exception e) {
        log.error("Erreur interne", e);
        return corps(HttpStatus.INTERNAL_SERVER_ERROR, "ERREUR_INTERNE", e.getClass().getSimpleName() + " : " + e.getMessage());
    }
}
