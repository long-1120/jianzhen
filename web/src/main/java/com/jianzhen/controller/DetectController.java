package com.jianzhen.controller;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jianzhen.client.InferClient;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.HttpStatusCodeException;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 页面业务接口：检测代理与服务状态。
 */
@RestController
@RequestMapping("/api")
public class DetectController {

    /** 统一使用带 UTF-8 的 JSON 响应类型，保证中文不乱码 */
    private static final MediaType JSON_UTF8 =
            new MediaType(MediaType.APPLICATION_JSON, StandardCharsets.UTF_8);

    private final InferClient inferClient;
    private final ObjectMapper objectMapper;

    public DetectController(InferClient inferClient, ObjectMapper objectMapper) {
        this.inferClient = inferClient;
        this.objectMapper = objectMapper;
    }

    /**
     * 检测代理：把上传图片转发给推理服务，并原样透传其结果。
     */
    @PostMapping("/detect")
    public ResponseEntity<String> detect(
            @RequestParam(value = "file", required = false) MultipartFile file) {

        if (file == null || file.isEmpty()) {
            return json(HttpStatus.BAD_REQUEST, "{\"detail\":\"未接收到文件\"}");
        }

        try {
            String body = inferClient.detect(file);
            return ResponseEntity.ok()
                    .contentType(JSON_UTF8)
                    .body(body == null ? "{}" : body);
        } catch (ResourceAccessException ex) {
            // 连接被拒绝、超时等：推理服务未启动
            return json(HttpStatus.BAD_GATEWAY,
                    "{\"detail\":\"推理服务不可用，请确认 AI 服务已启动\"}");
        } catch (HttpStatusCodeException ex) {
            // 推理服务返回 4xx/5xx 时，把错误体（含 detail）透传给前端
            String body = ex.getResponseBodyAsString(StandardCharsets.UTF_8);
            if (body == null || body.isBlank()) {
                body = "{\"detail\":\"推理服务返回错误\"}";
            }
            return ResponseEntity.status(ex.getStatusCode())
                    .contentType(JSON_UTF8)
                    .body(body);
        } catch (IOException ex) {
            return json(HttpStatus.BAD_REQUEST, "{\"detail\":\"读取上传文件失败\"}");
        }
    }

    /**
     * 服务状态：Web 恒为 ok，AI 状态由其 /health 的 mode 字段推导。
     */
    @GetMapping("/health")
    public ResponseEntity<String> health() {
        String aiStatus = "down";
        String aiMode = null;

        String body = inferClient.health();
        if (body != null) {
            try {
                JsonNode root = objectMapper.readTree(body);
                JsonNode modeNode = root.get("mode");
                if (modeNode != null && !modeNode.isNull()) {
                    aiMode = modeNode.asText();
                }
                aiStatus = "ok";
            } catch (JsonProcessingException ex) {
                aiStatus = "down";
                aiMode = null;
            }
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("web", "ok");
        result.put("ai", aiStatus);
        result.put("ai_mode", aiMode);

        try {
            return ResponseEntity.ok()
                    .contentType(JSON_UTF8)
                    .body(objectMapper.writeValueAsString(result));
        } catch (JsonProcessingException ex) {
            // 兜底分支，正常情况下不会触发
            return ResponseEntity.ok()
                    .contentType(JSON_UTF8)
                    .body("{\"web\":\"ok\",\"ai\":\"down\",\"ai_mode\":null}");
        }
    }

    private ResponseEntity<String> json(HttpStatus status, String body) {
        return ResponseEntity.status(status).contentType(JSON_UTF8).body(body);
    }
}
