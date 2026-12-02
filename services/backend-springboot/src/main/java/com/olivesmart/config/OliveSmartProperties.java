package com.olivesmart.config;

import java.nio.file.Path;
import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "olivesmart")
public record OliveSmartProperties(String storageDir, List<String> referenceRoots, Inference inference) {

    public record Inference(String url, int connectTimeoutMs, int readTimeoutMs, long pollIntervalMs) {}

    public Path storagePath() {
        return Path.of(storageDir).toAbsolutePath().normalize();
    }

    public List<Path> referenceRootPaths() {
        return referenceRoots == null ? List.of()
                : referenceRoots.stream().filter(s -> !s.isBlank()).map(s -> Path.of(s.trim()).toAbsolutePath().normalize()).toList();
    }
}
