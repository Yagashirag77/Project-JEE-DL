package com.olivesmart.web;

import org.springframework.http.HttpStatus;

/** Erreur métier renvoyée au client avec un code stable et un message lisible. */
public class ApiException extends RuntimeException {
    public final HttpStatus status;
    public final String code;

    public ApiException(HttpStatus status, String code, String message) {
        super(message);
        this.status = status;
        this.code = code;
    }

    public static ApiException introuvable(String quoi, Object id) {
        return new ApiException(HttpStatus.NOT_FOUND, "INTROUVABLE", quoi + " " + id + " introuvable.");
    }

    public static ApiException invalide(String code, String message) {
        return new ApiException(HttpStatus.BAD_REQUEST, code, message);
    }

    public static ApiException conflit(String code, String message) {
        return new ApiException(HttpStatus.CONFLICT, code, message);
    }
}
